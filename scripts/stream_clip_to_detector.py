"""Stream a video file to the live detector in real time, like the extension does.

Sends 250 ms of 16 kHz audio and 640px JPEG frames at 3 fps, paced to wall-clock time,
and prints each event as it arrives with how late it is.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import websockets

PATH, URL, FPS = sys.argv[1], "ws://127.0.0.1:8765/ws", 3


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        sys.exit("ffmpeg not found on PATH")
    return exe


def audio(path: str) -> np.ndarray:
    """Decode the clip's audio to mono 16 kHz float32."""
    out = subprocess.run([_ffmpeg(), "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, "<f4")


def jpeg_frames(path: str, fps: float) -> list[tuple[float, bytes]]:
    """(timestamp, 640px JPEG) at about ``fps`` frames per second, like the extension sends."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % round(src_fps / fps) == 0:
            h, w = f.shape[:2]
            f = cv2.resize(f, (640, int(h * 640 / w)))
            frames.append((i / src_fps, cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()))
        i += 1
    return frames


async def send_paced(ws: websockets.ClientConnection, pcm: np.ndarray, frames: list[tuple[float, bytes]],
                     t0: float) -> None:
    """Send 250 ms audio chunks and frames when wall-clock time reaches them, then ``stop``."""
    dur = len(pcm) / 16000
    a_pos, f_idx = 0, 0
    while time.monotonic() - t0 <= dur + 3:
        now = time.monotonic() - t0
        while a_pos / 16000 < min(now, dur):
            await ws.send(bytes([1]) + pcm[a_pos:a_pos + 4000].astype("<f4").tobytes())
            a_pos += 4000
        while f_idx < len(frames) and frames[f_idx][0] <= now:
            await ws.send(bytes([2]) + frames[f_idx][1])
            f_idx += 1
        await asyncio.sleep(0.05)
    await ws.send(json.dumps({"type": "stop"}))


async def receive(ws: websockets.ClientConnection, t0: float, dur: float, events: list[dict]) -> None:
    """Print each verdict as it arrives, with the wall-clock time."""
    try:
        async for msg in ws:
            e = json.loads(msg)
            wall = time.monotonic() - t0
            events.append(e)
            heat = any(f.get("heat") for f in e["faces"])
            print(f"wall {wall:5.1f}s  video_t {min(wall, dur):5.1f}  audio_p {e['audio_p']}  "
                  f"video_p {e['video_p']}  fused {e['fused']}  {e['level'].upper():5s}  "
                  f"faces {len(e['faces'])}{'  +heatmap' if heat else ''}", flush=True)
    except websockets.ConnectionClosed:
        pass


async def main() -> None:
    """Stream the clip in real time and print the final suspicious segments."""
    pcm, frames = audio(PATH), jpeg_frames(PATH, FPS)
    events: list[dict] = []
    async with websockets.connect(URL, max_size=None) as ws:
        t0 = time.monotonic()
        await asyncio.gather(send_paced(ws, pcm, frames, t0), receive(ws, t0, len(pcm) / 16000, events))
    print("segments:", events[-1]["segments"] if events else None)


asyncio.run(main())
