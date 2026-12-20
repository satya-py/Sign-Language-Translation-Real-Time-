"""Integration tests: the main user flow walked end to end, without a camera.

1. WebSocket flow (the live demo): connect, switch recognition mode, stream
   blank camera frames, finish a sentence, clear, and confirm the state
   messages the browser renders.
2. Uploaded-clip flow (the fallback demo): POST a generated video, run sign
   recognition over its frames and get the JSON the page shows.
"""

import json

import cv2
import numpy as np
import pytest

import server


@pytest.mark.integration
def test_websocket_full_session(api, blank_jpeg_frame):
    with api.websocket_connect("/ws") as ws:
        hello = json.loads(ws.receive_text())
        assert "vocab" in hello
        assert hello["mode"] == "signs"
        assert "idle" not in hello["vocab"]

        # switch to fingerspelling and back; each switch must be echoed
        ws.send_text(json.dumps({"cmd": "mode", "mode": "letters"}))
        letters = json.loads(ws.receive_text())
        assert letters["mode"] == "letters"
        assert letters["state"] == "fingerspelling"

        ws.send_text(json.dumps({"frame": blank_jpeg_frame}))
        blank_letters = json.loads(ws.receive_text())
        assert blank_letters["mode"] == "letters"
        assert blank_letters["spelling"] == ""

        ws.send_text(json.dumps({"cmd": "mode", "mode": "signs"}))
        signs = json.loads(ws.receive_text())
        assert signs["mode"] == "signs"

        # a real camera frame goes through MediaPipe and the spotter unharmed
        ws.send_text(json.dumps({"frame": blank_jpeg_frame}))
        streamed = json.loads(ws.receive_text())
        assert streamed["glosses"] == []
        assert streamed["sentence"] == ""
        assert streamed["translating"] is False

        # garbage payloads must not kill the session
        ws.send_text(json.dumps({"frame": "data:image/jpeg;base64,!!not-base64!!"}))
        ws.send_text(json.dumps({"cmd": "backspace"}))
        resilient = json.loads(ws.receive_text())
        assert resilient["mode"] == "signs"

        # finish with nothing collected: no translation job is started
        ws.send_text(json.dumps({"cmd": "finish"}))
        finished = json.loads(ws.receive_text())
        assert finished["sentence"] == ""
        assert finished["translating"] is False

        ws.send_text(json.dumps({"cmd": "clear"}))
        cleared = json.loads(ws.receive_text())
        assert cleared["glosses"] == []
        assert cleared["spelling"] == ""


@pytest.mark.integration
def test_unknown_mode_command_is_ignored(api, blank_jpeg_frame):
    with api.websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text(json.dumps({"cmd": "mode", "mode": "nonsense"}))
        reply = json.loads(ws.receive_text())
        assert reply["mode"] == "signs"


@pytest.mark.integration
def test_uploaded_clip_flow(api, tmp_path):
    clip = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(8):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    with open(clip, "rb") as handle:
        response = api.post(
            "/video", files={"file": ("blank.mp4", handle.read(), "video/mp4")}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["glosses"] == []
    assert body["sentence"] == ""
    assert body["source"] == "none"
    assert isinstance(body["segments"], list)
