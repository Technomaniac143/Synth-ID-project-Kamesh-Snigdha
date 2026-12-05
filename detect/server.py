"""Local WebSocket server the browser extension streams to.

Run:  python -m detect.server          (binds 127.0.0.1:8765 by default)

Protocol on ws://127.0.0.1:8765/ws
  client -> server, binary:  1 byte type + payload
      0x01  audio: float32 little-endian mono PCM at audio.sample_rate
      0x02  frame: JPEG bytes (decoded in memory)
  client -> server, text:    {"type": "stop"}
  server -> client, text:    one JSON event per tick (see Session.tick)

Who may connect (see detect/guard.py): the Chrome extension, or a local non-browser client.
Web pages are refused at the handshake, so a site open in another tab cannot use the service.
Oversized or malformed messages are dropped. At most ``server.max_sessions`` calls at once.

No request logging, no files: media is decoded in RAM and dropped after scoring.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from .config import load_config
from .engine import Session, build_detectors

if TYPE_CHECKING:
    from .audio import AudioDetector
    from .video import VideoDetector
from .guard import AUDIO, FRAME, SECURITY_HEADERS, Message, is_stop, origin_allowed, parse_binary

__all__ = ["AUDIO", "FRAME", "create_app", "main"]

log = logging.getLogger(__name__)

POLICY_VIOLATION = 1008
"""WebSocket close code: the client is not allowed (wrong origin)."""
TRY_AGAIN_LATER = 1013
"""WebSocket close code: the session limit is reached."""


def decode_jpeg(buf: bytes) -> np.ndarray | None:
    """Decode JPEG bytes to a BGR array, or ``None`` if they are not a valid image."""
    import cv2

    return cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)


class _Call:
    """One connected call: the scoring session plus the lock and stop flag its tasks share."""

    def __init__(self, socket: WebSocket, session: Session, tick_s: float) -> None:
        self.socket = socket
        self.session = session
        self.tick_s = tick_s
        self.lock = asyncio.Lock()
        self.stopped = asyncio.Event()
        self.loop = asyncio.get_running_loop()

    async def ticker(self) -> None:
        """Send one verdict per tick until the call stops or the socket closes."""
        while not self.stopped.is_set():
            await asyncio.sleep(self.tick_s)
            async with self.lock:
                event = await self.loop.run_in_executor(None, self.session.tick)
            try:
                await self.socket.send_text(json.dumps(event))
            except (RuntimeError, WebSocketDisconnect):
                self.stopped.set()

    async def ingest(self, msg: Message) -> None:
        """Feed one validated message to the session."""
        if msg.kind == AUDIO:
            pcm = np.frombuffer(msg.payload, dtype="<f4")
            async with self.lock:
                self.session.push_audio(pcm)
        elif msg.kind == FRAME:
            frame = await self.loop.run_in_executor(None, decode_jpeg, msg.payload)
            if frame is not None:
                async with self.lock:
                    self.session.push_frame(frame)

    async def receive_until_stop(self, max_bytes: int) -> None:
        """Read messages until the client disconnects or sends ``stop``. Bad messages are dropped."""
        while not self.stopped.is_set():
            msg = await self.socket.receive()
            if msg.get("type") == "websocket.disconnect":
                return
            if msg.get("bytes"):
                parsed = parse_binary(msg["bytes"], max_bytes)
                if parsed is not None:
                    await self.ingest(parsed)
            elif msg.get("text") and is_stop(msg["text"]):
                return


def _server_limits(cfg: dict) -> tuple[tuple[str, ...], int, int]:
    """Read (allowed origins, max message bytes, max sessions) from the config."""
    srv = cfg["server"]
    return tuple(srv["allowed_origins"]), int(srv["max_message_bytes"]), int(srv["max_sessions"])


def create_app(cfg: dict | None = None, detectors: Any = None) -> FastAPI:
    """Build the FastAPI app. ``detectors`` (audio, video) may be injected for tests."""
    cfg = cfg or load_config()
    allowed, max_bytes, max_sessions = _server_limits(cfg)
    app = FastAPI(title="Synth-ID live detector", docs_url=None, redoc_url=None, openapi_url=None)
    state: dict = {"detectors": detectors, "sessions": 0}

    def get_detectors() -> tuple[AudioDetector, VideoDetector]:
        if state["detectors"] is None:
            state["detectors"] = build_detectors(cfg)
        return state["detectors"]

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/health")
    def health() -> dict[str, bool]:
        audio, video = get_detectors()
        return {"ok": True, "audio_model": audio.available, "video_model": video.available, "stores_media": False}

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        if not origin_allowed(socket.headers.get("origin"), allowed):
            log.warning("refused a WebSocket from a disallowed origin")
            await socket.close(code=POLICY_VIOLATION)
            return
        if state["sessions"] >= max_sessions:
            await socket.close(code=TRY_AGAIN_LATER)
            return
        await socket.accept()
        state["sessions"] += 1
        try:
            await _run_call(socket, cfg, get_detectors(), max_bytes)
        finally:
            state["sessions"] -= 1

    return app


async def _run_call(socket: WebSocket, cfg: dict, detectors: tuple, max_bytes: int) -> None:
    """Score one call until it ends, then wipe its buffers."""
    audio, video = detectors
    call = _Call(socket, Session(cfg, audio, video, background_heatmaps=True), float(cfg["server"]["tick_seconds"]))
    task = asyncio.create_task(call.ticker())
    try:
        await call.receive_until_stop(max_bytes)
    except WebSocketDisconnect:
        pass
    finally:
        call.stopped.set()
        task.cancel()
        call.session.close()  # wipe buffers and timeline
        if socket.client_state == WebSocketState.CONNECTED:
            await socket.close()


def main() -> None:
    """Command-line entry point: load the config and serve on localhost."""
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for name in ("uvicorn.access", "uvicorn.error"):
        logging.getLogger(name).setLevel(logging.WARNING)
    app = create_app(cfg)
    print(
        f"Synth-ID live detector on ws://{cfg['server']['host']}:{cfg['server']['port']}/ws "
        "(local only, nothing recorded)"
    )
    uvicorn.run(app, host=cfg["server"]["host"], port=int(cfg["server"]["port"]), access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
