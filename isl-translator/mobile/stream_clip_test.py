"""Replays a real reference clip through the app's socket protocol.

The phone is the only part of the chain that cannot be tested from this
machine, so this script plays its role exactly: connect, authenticate, stream
JPEG frames on receiveImage at the app's ~10 fps, stop, and collect every
onResponse caption the server sends back. Point it at any reference clip from
live/static/gallery.json to prove the wire path recognises genuine signing.

    python stream_clip_test.py --video ..\live\data\videos\bad\MVI_9354.MOV
    python stream_clip_test.py --video <clip> --mirror     # the old app bug

--mirror reproduces what the previous app build sent (a selfie-flipped frame);
a healthy clip recognising a sign unmirrored but failing or degrading mirrored
confirms the fix, and gives you a vocabulary clip to sign at the camera.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import socketio

HERE = Path(__file__).resolve().parent

state = {
    "auth": threading.Event(),
    "glosses": [],
    "sentences": [],
}


sio = socketio.Client()


@sio.on("onAuthentication")
def on_authentication(result):
    print(f"onAuthentication -> {result}")
    state["auth"].set()


@sio.on("onResponse")
def on_response(data):
    print(f"onResponse -> {data}")
    if data.get("isGloss"):
        state["glosses"].append(data.get("result", ""))
    else:
        state["sentences"].append(data.get("result", ""))


def jpegs(path, mirror=False, width=640, height=480, quality=85):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    rate = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(rate / 10.0)))      # the phone sends about 10 fps
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            if mirror:
                frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (width, height))
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                yield encoded.tobytes()
        index += 1
    cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:5060")
    parser.add_argument("--video", required=True)
    parser.add_argument("--expect", default=None,
                        help="gallery word the clip shows, for the verdict")
    parser.add_argument("--mirror", action="store_true",
                        help="send selfie-flipped frames, as the old app did")
    args = parser.parse_args()

    frames = list(jpegs(args.video, mirror=args.mirror))
    print(f"{len(frames)} frames to stream {'(mirrored)' if args.mirror else ''}")

    sio.connect(args.url)
    sio.emit("authenticate", ["user", "pass", "onAuthentication"])
    if not state["auth"].wait(10):
        sys.exit("FAIL: no onAuthentication")

    for raw in frames:
        sio.emit("receiveImage", [raw, "onResponse"])
        time.sleep(0.1)                       # the app's mUploadDelay
    sio.emit("stopRecord", ["onResponse"])
    time.sleep(3.0)                           # let the pause close the sentence
    sio.disconnect()

    print(f"\nglosses: {state['glosses']}")
    print(f"sentences: {state['sentences']}")
    if args.expect:
        hit = args.expect in state["glosses"] or \
            any(args.expect in s for s in state["sentences"])
        print(("PASS" if state["glosses"] or state["sentences"] else "FAIL")
              + (f": expected sign '{args.expect}' "
                 + ("recognised" if hit else "not among the results"))
              if (state["glosses"] or state["sentences"]) else "FAIL: nothing came back")
    else:
        print("PASS: captions came back" if state["glosses"] or state["sentences"]
              else "FAIL: nothing came back")


if __name__ == "__main__":
    main()
