"""Shared fixtures for the SignBridge live test suite.

The suite runs entirely offline: Groq is monkeypatched, Edge TTS synthesis is
faked with files, and websocket/video flows use blank camera frames, so no
sign model accuracy, API key or internet connection is required.
"""

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

LIVE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIVE_DIR))

STATIC = LIVE_DIR / "static"


@pytest.fixture(scope="session")
def blank_jpeg_frame():
    """A tiny black camera frame, base64-encoded as the browser sends it."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


@pytest.fixture()
def api(monkeypatch):
    """FastAPI test client with the heavy models lazily available.

    Groq and Edge network calls are disabled so endpoint tests stay offline:
    translation modules are patched per test where a foreign language is hit.
    """
    import server

    monkeypatch.setitem(server.STATE, "use_groq", False)

    from fastapi.testclient import TestClient

    with TestClient(server.app) as client:
        yield client


@pytest.fixture()
def tmp_mp3(tmp_path):
    path = tmp_path / "speech.mp3"
    path.write_bytes(b"ID3" + b"\x00" * 64)
    return path
