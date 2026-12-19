"""SignBridge mobile server: the Synaera Android app's protocol, our pipeline.

The Android app in ../..\\..\\Synaera-TeamSemaphore ("Synaera") streams camera
frames over Socket.IO to a translation server and shows whatever comes back as
captions. This file is a drop-in replacement for that server: it answers the
same events with the same payload shapes, but the translation itself is the
SignBridge pipeline (MediaPipe Holistic -> SignSpotter -> signs.pt -> sentence
builder) instead of Synaera's ASL models.

Event contract, copied from the app's ServerClient.java so the app needs no
protocol changes at all:

    client -> server                        server -> client (same socket)
    ------------------                      -------------------------------
    authenticate(u, p, "onAuthentication")  onAuthentication  -> boolean
    receiveImage(jpeg, "onResponse")        onResponse         -> {"result": str, "isGloss": bool}
    receiveVideoStream(jpeg, total)         onTranscriptGenerated -> str ("" while pending)
    stopRecord("onResponse")
    checkTranscript("onTranscriptGenerated")
    processVideo (unused by the current app; accepted and ignored)

"isGloss": true carries one recognised sign token (shown live while signing);
"isGloss": false carries a finished English sentence (spoken and added to chat).
Video uploads answer through onTranscriptGenerated; the app polls it with "" -
"" meaning "still working" - until a non-empty transcript arrives.

Run it like the backend:

    python app_server.py                     # 0.0.0.0:5000, the port the app defaults to
    python app_server.py --ip 127.0.0.1 --port 5055
    python app_server.py --no-llm

Python 3.10 or 3.11 is required (MediaPipe 0.10.14 has no 3.12+ wheel here,
and eventlet 0.33 - pinned because the app's socket.io-client 1.0.0 speaks the
engine.io v3 protocol, which only python-socketio 4.x serves - predates 3.12).
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # isl-translator/
ML_DIR = ROOT / "live"                   # the same pipeline modules the FastAPI app imports
sys.path.insert(0, str(ML_DIR))

import sentence as sentence_builder       # noqa: E402
from live_demo import Recogniser, SignSpotter   # noqa: E402
from record import landmarks_to_row      # noqa: E402
import signfeat                          # noqa: E402  (diagnostics: hands seen?)

REPEAT_WINDOW = 8.0                      # seconds before a sign may repeat in a sentence

CONFIG = {
    "model_path": ML_DIR / "models" / "signs.pt",
    "threshold": 0.35,
    "pause": 2.0,
    "use_llm": True,
}


def load_settings():
    """Read the web app's settings so both frontends recognise the same way."""
    path = ROOT / "backend" / "data" / "settings.json"
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        CONFIG["threshold"] = float(stored.get("threshold", CONFIG["threshold"]))
        CONFIG["pause"] = float(stored.get("pause", CONFIG["pause"]))
        CONFIG["use_llm"] = bool(stored.get("use_llm", CONFIG["use_llm"]))
    except (OSError, ValueError):
        pass


# --------------------------------------------------------------------- transport

# eventlet is preferred: it gives the server websocket transport, so frames do
# not have to ride HTTP long-polling. If it cannot be imported (or refuses to
# run), the server falls back to threading mode, where the client stays on
# polling - slower, but the app works.
try:
    import eventlet
    from engineio.payload import Payload
    Payload.max_decode_packets = 256     # matches the original server's tweak for video
    ASYNC_MODE = "eventlet"
except Exception:                        # pragma: no cover - fallback path
    ASYNC_MODE = "threading"

import socketio                          # noqa: E402  (pinned to 4.6.0, see requirements)

sio = socketio.Server(async_mode=ASYNC_MODE)
app = socketio.WSGIApp(sio)


# ---------------------------------------------------------------------- session

class Session:
    """Everything one connected phone needs: its own tracker and its words."""

    def __init__(self, sid, username):
        self.sid = sid
        self.username = username
        self.lock = threading.RLock()
        self.glosses = []
        self.gloss_times = {}
        self.alternatives = {}
        self.last_sign = 0.0
        self.spotter = SignSpotter()
        self.holistic = None             # built lazily on the thread that will use it
        self.video_frames = []           # raw JPEG bytes until processing starts
        self.transcript = None           # str once a video transcript is ready
        self.closed = False
        # Diagnostics for "the app streams but never captions": every one of
        # these numbers names one specific failure on the server console.
        self.frames = 0                  # frames decoded and fed to the tracker
        self.hands_frames = 0            # frames in which MediaPipe saw a hand
        self.segments = 0                # sign segments the spotter cut
        self.last_top = None             # most recent classifier guess, with prob
        self.report_mark = time.time()

    def tracker(self):
        """MediaPipe Holistic, created on first frame and reused after that."""
        if self.holistic is None:
            import mediapipe as mp
            self.holistic = mp.solutions.holistic.Holistic(
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        return self.holistic

    def close(self):
        with self.lock:
            self.closed = True
            self.video_frames = []
            if self.holistic is not None:
                try:
                    self.holistic.close()
                except Exception:
                    pass
                self.holistic = None


SESSIONS = {}
SESSIONS_LOCK = threading.Lock()

RECOGNISER = None


def recogniser():
    global RECOGNISER
    if RECOGNISER is None:
        blob = torch_load_check()
        RECOGNISER = Recogniser(str(CONFIG["model_path"]))
    return RECOGNISER


def torch_load_check():
    import torch                           # noqa: F401  (fail early, with a clear message)
    return None


def decode_jpeg(image_bytes):
    """Socket.IO hands us bytes/bytearray; OpenCV wants a buffer."""
    raw = bytes(image_bytes) if not isinstance(image_bytes, bytes) else image_bytes
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def accept(session, top):
    """Record a recognised sign once, with the same filters the web app uses."""
    label, prob = top[0]
    if label == "idle" or prob < CONFIG["threshold"]:
        return None
    now = time.time()
    recent = now - session.gloss_times.get(label, 0) < REPEAT_WINDOW
    if session.glosses and (session.glosses[-1] == label
                            or (label in session.glosses and recent)):
        return None
    session.alternatives[len(session.glosses)] = [l for l, _ in top[1:]]
    session.glosses.append(label)
    session.gloss_times[label] = now
    session.last_sign = now
    return label


def finish_sentence(session):
    """Close the sentence in progress and return it ('' when nothing was signed)."""
    text = ""
    if session.glosses:
        text, _ = sentence_builder.build(session.glosses,
                                         use_llm=CONFIG["use_llm"],
                                         alternatives=session.alternatives)
        session.glosses, session.gloss_times = [], {}
        session.alternatives = {}
    return text


# ---------------------------------------------------------------------- events

@sio.event
def connect(sid, environ):
    print(f"connect {sid}", flush=True)


@sio.event
def disconnect(sid):
    with SESSIONS_LOCK:
        session = SESSIONS.pop(sid, None)
    if session is not None:
        session.close()
    print(f"disconnect {sid}", flush=True)


@sio.event
def authenticate(sid, *args):
    """The app sends dummy credentials; the web backend keeps accounts, so any
    live session is accepted here and the username is kept for the log."""
    flat = payload(args)
    username = str(flat[0]) if len(flat) > 0 else "user"
    callback = flat[-1] if flat else "onAuthentication"
    with SESSIONS_LOCK:
        SESSIONS.setdefault(sid, Session(sid, username))
    sio.emit(callback, True, room=sid)
    print(f"authenticated {username}", flush=True)


def session_for(sid):
    with SESSIONS_LOCK:
        return SESSIONS.get(sid)


def payload(args):
    """Normalise handler arguments. The Java client emits varargs
    (imageBytes, "onResponse"), which python-socketio delivers as several
    positional parameters; a python test client can only emit one payload,
    which arrives as a single nested list. Both land here as a flat tuple."""
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return tuple(args[0])
    return args


@sio.event
def receiveImage(sid, *args):
    """One live camera frame. Decoding is plain OpenCV; the tracker, the spotter
    and the classifier are the same objects every later frame of this session
    uses, and eventlet serves all of them from one OS thread."""
    flat = payload(args)
    imageBytes = flat[0] if flat else None
    clientCallBackEvent = flat[1] if len(flat) > 1 else "onResponse"
    if imageBytes is None:
        return
    session = session_for(sid)
    if session is None or session.closed:
        return
    frame = decode_jpeg(imageBytes)
    if frame is None:
        return
    rec = recogniser()

    try:
        with session.lock:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            row = landmarks_to_row(session.tracker().process(rgb))

            session.frames += 1
            if bool(signfeat.hands_present(np.array([row]))[0]):
                session.hands_frames += 1

            segment = session.spotter.update(row, now=time.time())
            if segment is not None:
                session.segments += 1
                top = rec.predict(segment, top_k=3)
                session.last_top = [(l, round(p, 3)) for l, p in top]
                label = accept(session, top)
                if label is not None:
                    print(f"[{sid[:6]}] sign accepted: {label} "
                          f"(p={top[0][1]:.2f})", flush=True)
                    sio.emit(clientCallBackEvent,
                             {"result": label, "isGloss": True}, room=sid)
                else:
                    # The spotter cut a segment but nothing was sent to the app:
                    # say why, instead of leaving "no prediction" unexplained.
                    reasons = []
                    if top[0][0] == "idle":
                        reasons.append("read as idle")
                    if top[0][1] < CONFIG["threshold"]:
                        reasons.append(f"p={top[0][1]:.2f} below "
                                       f"threshold {CONFIG['threshold']}")
                    if not reasons:
                        reasons.append("duplicate/repeat-window filter")
                    print(f"[{sid[:6]}] segment dropped: top={top[0][0]} "
                          f"({', '.join(reasons)})", flush=True)

            if session.frames % 25 == 0 or time.time() - session.report_mark > 10:
                session.report_mark = time.time()
                hands_share = (session.hands_frames / session.frames
                               if session.frames else 0.0)
                top_txt = session.last_top or "-"
                print(f"[{sid[:6]}] live: {session.frames} frames, "
                      f"hands in {hands_share:.0%}, state "
                      f"{session.spotter.state}, segments {session.segments}, "
                      f"last guess {top_txt}, glosses "
                      f"{session.glosses}", flush=True)
                if session.frames >= 25 and hands_share < 0.5:
                    print(f"[{sid[:6]}] hands are hardly ever visible - sit "
                          "closer, keep both hands inside the frame, improve "
                          "the light", flush=True)

            # A sign still in the hands when the pause runs out belongs to this
            # sentence; flush it the same way the web app's /ws does.
            if session.glosses and session.spotter.active \
                    and time.time() - session.last_sign > CONFIG["pause"]:
                leftover = session.spotter.flush()
                if leftover is not None:
                    accept(session, rec.predict(leftover, top_k=1))

            if session.glosses and time.time() - session.last_sign > CONFIG["pause"] \
                    and session.spotter.state == "waiting":
                text = finish_sentence(session)
                if text:
                    print(f"[{sid[:6]}] sentence sent: {text}", flush=True)
                    sio.emit(clientCallBackEvent,
                             {"result": text, "isGloss": False}, room=sid)
    except Exception as error:                      # a bad frame must not kill the session
        print(f"receiveImage failed: {type(error).__name__}: {error}", flush=True)


@sio.event
def stopRecord(sid, *args):
    """The user stopped the camera: flush the sign in progress and close the
    sentence now."""
    flat = payload(args)
    clientCallBackEvent = flat[-1] if flat else "onResponse"
    session = session_for(sid)
    if session is None:
        return
    rec = recogniser()
    try:
        with session.lock:
            leftover = session.spotter.flush() if session.spotter.active else None
            if leftover is not None:
                accept(session, rec.predict(leftover, top_k=1))
            text = finish_sentence(session)
            if text:
                print(f"[{sid[:6]}] sentence sent (stop): {text}", flush=True)
                sio.emit(clientCallBackEvent,
                         {"result": text, "isGloss": False}, room=sid)
    except Exception as error:
        print(f"stopRecord failed: {type(error).__name__}: {error}", flush=True)


@sio.event
def processVideo(sid):
    """The app's older builds emitted this; the current server self-triggers on
    the frame count, so nothing is needed here."""
    print("processVideo requested (handled automatically)", flush=True)


@sio.event
def receiveVideoStream(sid, *args):
    """Frames of a gallery video. The last frame carries the total count, and
    that is what starts translation - exactly like the original server."""
    flat = payload(args)
    if not flat:
        return
    imageBytes = flat[0]
    totalFrames = flat[1] if len(flat) > 1 else len(flat)
    session = session_for(sid)
    if session is None:
        return
    frame = decode_jpeg(imageBytes)
    with session.lock:
        if frame is not None:
            session.video_frames.append(bytes(imageBytes))
        count = len(session.video_frames)
        start = count >= int(totalFrames) and session.transcript is None
    if start:
        threading.Thread(target=process_video, args=(sid,), daemon=True).start()


def process_video(sid):
    """Runs on its own thread with its own MediaPipe graph: MediaPipe trackers
    are bound to the thread that built them, and this thread is not the one the
    live frames use."""
    session = session_for(sid)
    if session is None:
        return
    with session.lock:
        frames = session.video_frames
        session.video_frames = []

    glosses, segments = [], []
    try:
        rec = recogniser()
        import mediapipe as mp
        with mp.solutions.holistic.Holistic(min_detection_confidence=0.5,
                                             min_tracking_confidence=0.5) as holistic:
            spotter = SignSpotter()
            for raw in frames:
                frame = decode_jpeg(raw)
                if frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                segment = spotter.update(landmarks_to_row(holistic.process(rgb)))
                if segment is not None:
                    top = rec.predict(segment, top_k=3)
                    label, prob = top[0]
                    segments.append({"label": label, "prob": round(prob, 3)})
                    if label != "idle" and prob >= CONFIG["threshold"] \
                            and (not glosses or glosses[-1] != label):
                        glosses.append(label)
        text = ""
        if glosses:
            text, _ = sentence_builder.build(glosses, use_llm=CONFIG["use_llm"])
        transcript = text or "No signs detected in the video."
    except Exception as error:
        print(f"video processing failed: {type(error).__name__}: {error}", flush=True)
        transcript = "Translation failed on this video."

    with session.lock:
        session.transcript = transcript
    print(f"transcript ready for {sid}: {transcript}", flush=True)


@sio.event
def checkTranscript(sid, *args):
    """The app polls this; an empty string means 'still working'."""
    flat = payload(args)
    clientCallBackEvent = flat[-1] if flat else "onTranscriptGenerated"
    session = session_for(sid)
    transcript = ""
    if session is not None:
        with session.lock:
            if session.transcript:
                transcript = session.transcript
                session.transcript = None
    sio.emit(clientCallBackEvent, transcript, room=sid)


# ------------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--model", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--pause", type=float, default=None)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    load_settings()
    if args.model:
        CONFIG["model_path"] = Path(args.model)
    if args.threshold is not None:
        CONFIG["threshold"] = args.threshold
    if args.pause is not None:
        CONFIG["pause"] = args.pause
    if args.no_llm:
        CONFIG["use_llm"] = False

    if not CONFIG["model_path"].exists():
        sys.exit(f"model not found: {CONFIG['model_path']}\n"
                 "Train one first (live/train.py) or point --model at signs.pt.")

    rec = recogniser()                    # load before the first frame, not during it
    print(f"model loaded: {len(rec.labels) - 1} signs "
          f"(validation {rec.val_accuracy})", flush=True)
    print(f"threshold {CONFIG['threshold']}, pause {CONFIG['pause']}s, "
          f"llm {CONFIG['use_llm']}, transport {ASYNC_MODE}", flush=True)
    print(f"SignBridge mobile server on http://{args.ip}:{args.port}", flush=True)

    if ASYNC_MODE == "eventlet":
        eventlet.wsgi.server(eventlet.listen((args.ip, args.port)), app)
    else:                                 # pragma: no cover - fallback transport
        from werkzeug.serving import run_simple
        run_simple(args.ip, args.port, app, threaded=True)


if __name__ == "__main__":
    main()
