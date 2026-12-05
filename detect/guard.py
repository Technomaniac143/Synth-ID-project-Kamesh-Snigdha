"""Input checks for the live-detector WebSocket. Pure functions: no I/O, no server state.

The detector listens on localhost, but any web page open in the same browser can still try to
open ``ws://127.0.0.1:8765/ws``. These checks decide, before a byte reaches a model, who may
connect and which messages are well formed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

AUDIO, FRAME = 1, 2
"""Message type bytes: 0x01 = float32 PCM audio, 0x02 = JPEG frame."""

FLOAT32_BYTES = 4
DEFAULT_ALLOWED_ORIGINS = ("chrome-extension://",)
"""Browser origins that may connect. Web pages (``http://``, ``https://``) never may."""

DEFAULT_MAX_MESSAGE_BYTES = 4 << 20
"""4 MiB: a 1080p JPEG frame is ~0.3 MiB and one second of 16 kHz audio is 64 KiB."""


@dataclass(frozen=True)
class Message:
    """A validated binary message: its type byte and its payload."""

    kind: int
    payload: bytes


def origin_allowed(origin: str | None, allowed: Iterable[str] = DEFAULT_ALLOWED_ORIGINS) -> bool:
    """True if a WebSocket handshake with this ``Origin`` header may proceed.

    A missing Origin means a non-browser client on this machine (the repo's own scripts, tests),
    which a remote web page cannot produce. A present Origin must start with an allowed prefix.
    """
    if origin is None:
        return True
    return any(origin.startswith(prefix) for prefix in allowed)


def parse_binary(data: bytes, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> Message | None:
    """Return the message if it is well formed, else ``None`` (the caller drops it).

    Rejects empty or oversized messages, unknown type bytes, and audio whose length is not a
    whole number of float32 samples.
    """
    if not data or len(data) > max_bytes:
        return None
    kind, payload = data[0], bytes(data[1:])
    if kind == AUDIO:
        return Message(kind, payload) if payload and len(payload) % FLOAT32_BYTES == 0 else None
    if kind == FRAME:
        return Message(kind, payload) if payload else None
    return None


def is_stop(text: str) -> bool:
    """True if a text message is the client's ``{"type": "stop"}``. Malformed JSON is not a stop."""
    try:
        msg = json.loads(text)
    except ValueError:
        return False
    return isinstance(msg, dict) and msg.get("type") == "stop"


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
}
"""Sent on every HTTP response. The service serves JSON only, so nothing may be framed or run."""
