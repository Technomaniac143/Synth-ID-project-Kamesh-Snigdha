"""Live-detector input checks (detect/guard.py) and their use by the WebSocket server."""

import json
import random

import numpy as np
import pytest

from detect.guard import (
    AUDIO,
    FRAME,
    SECURITY_HEADERS,
    is_stop,
    origin_allowed,
    parse_binary,
)

# --- origin -------------------------------------------------------------------


@pytest.mark.parametrize("origin", [None, "chrome-extension://abcdefghijklmnop"])
def test_extension_and_local_clients_may_connect(origin):
    assert origin_allowed(origin)


@pytest.mark.parametrize(
    "origin",
    ["https://evil.example", "http://127.0.0.1:8000", "null", "", "moz-extension://x", "https://chrome-extension://"],
)
def test_web_pages_may_not_connect(origin):
    assert not origin_allowed(origin)


def test_allowed_origins_are_configurable():
    assert origin_allowed("http://localhost:5173", ["http://localhost:5173"])
    assert not origin_allowed("chrome-extension://x", ["http://localhost:5173"])


# --- messages -----------------------------------------------------------------


def test_valid_audio_and_frame_pass():
    pcm = np.zeros(160, "<f4").tobytes()
    assert parse_binary(bytes([AUDIO]) + pcm).payload == pcm
    assert parse_binary(bytes([FRAME]) + b"\xff\xd8jpeg").kind == FRAME


@pytest.mark.parametrize(
    "data",
    [
        b"",  # empty
        bytes([AUDIO]),  # type byte only
        bytes([FRAME]),
        bytes([AUDIO]) + b"\x00\x00\x00",  # not a whole float32
        bytes([7]) + b"payload",  # unknown type
    ],
)
def test_malformed_messages_are_dropped(data):
    assert parse_binary(data) is None


def test_oversized_messages_are_dropped():
    assert parse_binary(bytes([FRAME]) + b"x" * 100, max_bytes=100) is None
    assert parse_binary(bytes([FRAME]) + b"x" * 99, max_bytes=100) is not None


def test_arbitrary_bytes_never_raise():
    rng = random.Random(0)
    for _ in range(2000):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 40)))
        msg = parse_binary(data, max_bytes=32)
        assert msg is None or (msg.kind in (AUDIO, FRAME) and len(data) <= 32)


@pytest.mark.parametrize(
    ("text", "expected"),
    [('{"type": "stop"}', True), ('{"type": "go"}', False), ("not json", False), ("[1]", False), ('"stop"', False)],
)
def test_stop_message(text, expected):
    assert is_stop(text) is expected


# --- server -------------------------------------------------------------------


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from detect.config import load_config
    from detect.server import create_app

    class _Off:
        available = False

    cfg = load_config()
    cfg["server"]["tick_seconds"] = 0.05
    return TestClient(create_app(cfg, (_Off(), _Off())))


def test_health_sends_security_headers(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["stores_media"] is False
    for name, value in SECURITY_HEADERS.items():
        assert r.headers[name] == value


def test_api_docs_are_not_served(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_server_refuses_web_page_origin(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as exc, client.websocket_connect("/ws", headers={"origin": "https://evil.example"}):
        pass
    assert exc.value.code == 1008


def test_server_accepts_extension_origin_and_survives_bad_input(client):
    with client.websocket_connect("/ws", headers={"origin": "chrome-extension://abc"}) as ws:
        ws.send_bytes(b"")  # dropped
        ws.send_bytes(bytes([AUDIO]) + b"\x00")  # dropped: not a float32
        ws.send_bytes(bytes([FRAME]) + b"not a jpeg")  # dropped: does not decode
        ws.send_text("not json")  # ignored
        event = json.loads(ws.receive_text())
        ws.send_text(json.dumps({"type": "stop"}))
    assert event["type"] == "tick"
