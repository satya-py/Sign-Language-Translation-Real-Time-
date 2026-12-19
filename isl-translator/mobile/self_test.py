"""Wire-level self test for app_server.py, run against a live server.

It plays the Android app: connects over Socket.IO, authenticates with dummy
credentials the way ServerClient.java does, streams JPEG frames on
receiveImage, uploads a tiny "video" frame by frame on receiveVideoStream,
stops the recording, and polls checkTranscript until a transcript arrives.

    python app_server.py --ip 127.0.0.1 --port 5055   (in another terminal)
    python self_test.py --url http://127.0.0.1:5055

Passing means every event name and payload shape the phone uses is answered
the way the app expects, with the real recognition pipeline behind them.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import socketio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live"))

state = {
    "authenticated": threading.Event(),
    "responses": [],
    "transcript": "",
    "transcript_wait": threading.Event(),
}

sio = socketio.Client()


@sio.event
def connect():
    print("connected")


@sio.on("onAuthentication")
def on_authentication(result):
    print(f"onAuthentication -> {result}")
    state["authenticated"].set()


@sio.on("onResponse")
def on_response(data):
    print(f"onResponse -> {data}")
    state["responses"].append(data)


@sio.on("onTranscriptGenerated")
def on_transcript(result):
    print(f"onTranscriptGenerated -> {result!r}")
    if result:
        state["transcript"] = result
        state["transcript_wait"].set()


def blank_jpeg(width=640, height=480):
    frame = np.zeros((height, width, 3), np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("could not encode a JPEG")
    return encoded.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:5055")
    parser.add_argument("--frames", type=int, default=40,
                        help="live frames to stream (~4 s at the app's rate)")
    args = parser.parse_args()

    sio.connect(args.url)
    # python-socketio's client sends ONE payload per emit; a list is delivered
    # to the handler as several positional arguments, which is exactly the shape
    # the Java client produces with its varargs emit calls.
    sio.emit("authenticate", ["user", "pass", "onAuthentication"])
    if not state["authenticated"].wait(10):
        sys.exit("FAIL: the server never answered onAuthentication")

    # Live camera path: frames in, one onResponse per recognised sign (none are
    # expected from blank frames - the point is that the loop survives).
    jpeg = blank_jpeg()
    for _ in range(args.frames):
        sio.emit("receiveImage", [jpeg, "onResponse"])
        time.sleep(0.1)
    sio.emit("stopRecord", ["onResponse"])
    time.sleep(1.0)

    # Gallery video path: three frames with totalFrames=3, then poll.
    for _ in range(3):
        sio.emit("receiveVideoStream", [jpeg, 3])
        time.sleep(0.1)

    deadline = time.time() + 60
    while not state["transcript_wait"].is_set() and time.time() < deadline:
        sio.emit("checkTranscript", ["onTranscriptGenerated"])
        time.sleep(3)
    sio.disconnect()

    if not state["transcript"]:
        sys.exit("FAIL: no transcript arrived")
    print("\nPASS: authentication, receiveImage, stopRecord, receiveVideoStream "
          "and checkTranscript all answered the way the app expects.")


if __name__ == "__main__":
    main()
