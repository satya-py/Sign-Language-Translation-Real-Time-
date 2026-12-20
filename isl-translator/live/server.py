"""
SignBridge AI browser server.

Sign mode: signs.pt + MediaPipe Holistic.
Fingerspelling mode: fingerspell/action.h5 + MediaPipe Hands.
Groq is called only when the user presses Finish Sentence.
"""

import argparse
import asyncio
import base64
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import groq_sentence
import sentence as sentence_builder
import translation
import tts
from fingerspell_runtime import ActionFingerSpeller
from live_demo import Recogniser, SignSpotter
from record import landmarks_to_row


app = FastAPI(title="SignBridge AI - ISL Translator")

VIDEO_DIR = HERE / "data" / "videos"
STATIC = HERE / "static"
SIGN_MODEL_DEFAULT = HERE / "models" / "signs.pt"
LETTER_MODEL_DEFAULT = PROJECT_ROOT / "fingerspell" / "action.h5"

STATE = {
    "sign_model": None,
    "sign_model_path": str(SIGN_MODEL_DEFAULT),
    "letter_model_path": str(LETTER_MODEL_DEFAULT),
    "threshold": 0.50,
    "pause": 2.0,
    "use_groq": True,
    "letter_threshold": 0.60,
}


def get_sign_model():
    if STATE["sign_model"] is None:
        STATE["sign_model"] = Recogniser(STATE["sign_model_path"])
    return STATE["sign_model"]


def new_holistic():
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1
    )


def offline_sentence(words):
    """Build a basic English sentence without making an API request."""
    words = [str(w) for w in words if w and str(w).lower() != "idle"]
    if not words:
        return ""

    def is_name(word):
        return word.startswith("{") and word.endswith("}") and len(word) > 2

    plain = [w for w in words if not is_name(w)]
    names = [w[1:-1].title() for w in words if is_name(w)]
    text = sentence_builder.build(plain, use_llm=False)[0] if plain else ""

    for name in names:
        who = "My friend's name is" if any(w.lower() == "friend" for w in plain) else "My name is"
        text = f"{text} {who} {name}.".strip()

    return text


def make_sentence(words):
    """Groq first; existing offline sentence rules if Groq fails."""
    words = [str(w) for w in words if w and str(w).lower() != "idle"]
    if not words:
        return "", "none"

    print(f"[SENTENCE INPUT] {words}", flush=True)

    if STATE["use_groq"]:
        try:
            return groq_sentence.sentence_from_words(words), "groq"
        except groq_sentence.GroqError as exc:
            print(f"[GROQ FAILED] {exc}", flush=True)

    return offline_sentence(words), "rules"


def make_sentence_for_language(words, target_language):
    """Construct English and its selected-language version in one Groq call."""
    words = [str(w) for w in words if w and str(w).lower() != "idle"]
    if not words:
        return "", "", "none"

    print(f"[SENTENCE INPUT] {words}", flush=True)
    if STATE["use_groq"]:
        try:
            result = groq_sentence.sentence_and_translation_from_words(
                words, target_language
            )
            return result["english"], result["translated"], "groq"
        except groq_sentence.GroqError as exc:
            print(f"[GROQ FAILED] {exc}", flush=True)

    # Graceful offline fallback: keep the English sentence visible.
    english = offline_sentence(words)
    return english, english, "rules"


def close_spelling_word(spelling, glosses):
    """Append a completed fingerspelled word to the shared sentence buffer."""
    if not spelling:
        return

    word = "".join(spelling).upper()
    spelling.clear()

    # Numeric strings stay numeric; alphabetic strings are marked as names.
    token = word if word.isdigit() else "{" + word + "}"
    glosses.append(token)
    print(f"[FINGERSPELLED WORD] {token}", flush=True)


@app.get("/")
def index():
    return FileResponse(STATIC / "app.html", media_type="text/html")


@app.get("/learn")
def learn():
    return FileResponse(STATIC / "learn.html", media_type="text/html")


@app.get("/static/{name}")
def static_file(name: str):
    path = STATIC / Path(name).name
    if not path.exists():
        raise HTTPException(404, "not found")
    types = {
        ".css": "text/css", ".js": "text/javascript",
        ".json": "application/json", ".svg": "image/svg+xml",
        ".png": "image/png", ".jpg": "image/jpeg"
    }
    return FileResponse(path, media_type=types.get(path.suffix, "application/octet-stream"))


UI_LANGUAGES = ("english", "hindi", "tamil", "telugu")
BATCH_ITEM_LIMIT = 300
BATCH_TEXT_LIMIT = 1000


@app.post("/translate")
async def translate_text(payload: dict):
    """Translate a completed English sentence into the selected display language."""
    english_sentence = str(payload.get("sentence", "")).strip()
    target_language = str(payload.get("language", "english")).lower().strip()

    if not english_sentence:
        raise HTTPException(status_code=400, detail="Sentence is empty")

    if target_language not in UI_LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported language")

    try:
        result = await asyncio.to_thread(
            translation.translate_sentence,
            english_sentence,
            target_language
        )
        return JSONResponse({
            "sentence": result,
            "language": target_language
        })
    except Exception as exc:
        print(f"[LANGUAGE TRANSLATION ERROR] {exc}", flush=True)
        raise HTTPException(status_code=502, detail="Translation failed")


@app.post("/translate-batch")
async def translate_batch(payload: dict):
    """Translate many short English texts (gloss words, vocab, phrases) at once."""
    target_language = str(payload.get("language", "english")).lower().strip()
    items = payload.get("items")

    if target_language not in UI_LANGUAGES:
        raise HTTPException(status_code=400, detail="Unsupported language")
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=400, detail="items must be a non-empty list")
    if len(items) > BATCH_ITEM_LIMIT:
        raise HTTPException(
            status_code=400,
            detail=f"Too many items (max {BATCH_ITEM_LIMIT})"
        )

    texts = [str(item)[:BATCH_TEXT_LIMIT] for item in items]

    try:
        translations = await asyncio.to_thread(
            translation.translate_batch, texts, target_language
        )
        return JSONResponse({
            "language": target_language,
            "translations": translations
        })
    except Exception as exc:
        print(f"[BATCH TRANSLATION ERROR] {exc}", flush=True)
        raise HTTPException(status_code=502, detail="Translation failed")


TTS_TEXT_LIMIT = 2000


@app.post("/tts")
async def tts_speech(payload: dict):
    """Speak a text with an Edge neural voice for the selected display language."""
    text = str(payload.get("text", "")).strip()[:TTS_TEXT_LIMIT]
    language = str(payload.get("language", "english")).lower().strip()

    if not text:
        raise HTTPException(status_code=400, detail="text is empty")
    if language not in UI_LANGUAGES:
        language = "english"

    try:
        path = await tts.synthesize(text, language)
    except Exception as exc:
        print(f"[TTS ERROR] {exc}", flush=True)
        raise HTTPException(status_code=502, detail="speech synthesis failed")

    return FileResponse(path, media_type="audio/mpeg")


@app.get("/gallery")
def gallery():
    path = STATIC / "gallery.json"
    if not path.exists():
        raise HTTPException(404, "run make_gallery.py first")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/poster/{word}")
def poster(word: str):
    path = STATIC / "posters" / f"{Path(word).name}.jpg"
    if not path.exists():
        raise HTTPException(404, "no poster")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/clip/{word}")
def clip(word: str):
    gallery_path = STATIC / "gallery.json"
    if not gallery_path.exists():
        raise HTTPException(404, "gallery.json not found")
    entries = json.loads(gallery_path.read_text(encoding="utf-8"))
    entry = next((e for e in entries if e["word"] == word), None)
    if entry is None:
        raise HTTPException(404, "unknown sign")
    path = VIDEO_DIR / word / entry["file"]
    if not path.exists():
        raise HTTPException(404, "video missing")
    return FileResponse(path, media_type="video/mp4")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()

    rec = get_sign_model()
    holistic = new_holistic()
    spotter = SignSpotter()

    letter_speller = None
    try:
        letter_speller = ActionFingerSpeller(
            STATE["letter_model_path"],
            threshold=STATE["letter_threshold"],
            window=8,
            agree=6,
            gap_frames=6
        )
    except Exception as exc:
        holistic.close()
        await ws.send_text(json.dumps({
            "error": f"Could not load fingerspelling model: {exc}"
        }))
        await ws.close(code=1011)
        return

    mode = "signs"
    glosses = []
    spelling = []
    sentence_text = ""  # English sentence
    display_sentence_text = ""  # Sentence in the language selected at Finish
    sentence_language = "english"
    sentence_source = ""
    last_pred = None

    translation_task = None
    generation_id = 0
    pending_finish = False
    pending_finish_language = "english"
    speech_version = 0
    sent_speech_version = 0

    fps_mark = time.time()
    fps_count = 0
    fps = 0.0

    async def translate_in_background(words, task_id, target_language):
        nonlocal sentence_text, display_sentence_text, sentence_language
        nonlocal sentence_source, speech_version
        try:
            english, translated, source = await asyncio.to_thread(
                make_sentence_for_language, words, target_language
            )
            if task_id == generation_id:
                sentence_text = english
                display_sentence_text = translated
                sentence_language = target_language
                sentence_source = source
                speech_version += 1
            print(
                f"[TRANSLATION] {english} | {target_language}: {translated} [{source}]",
                flush=True
            )
        except Exception as exc:
            print(f"[TRANSLATION ERROR] {exc}", flush=True)

    def start_translation(target_language="english"):
        nonlocal translation_task, sentence_text, display_sentence_text
        nonlocal sentence_language, sentence_source
        nonlocal generation_id, pending_finish, pending_finish_language

        close_spelling_word(spelling, glosses)

        if not glosses:
            pending_finish = False
            return

        if translation_task is not None and not translation_task.done():
            pending_finish = True
            pending_finish_language = target_language
            return

        words = list(glosses)
        glosses.clear()
        sentence_text = ""
        display_sentence_text = ""
        sentence_language = target_language
        sentence_source = ""
        generation_id += 1
        task_id = generation_id
        pending_finish = False

        translation_task = asyncio.create_task(
            translate_in_background(words, task_id, target_language)
        )
        print(f"[TRANSLATION STARTED] {words}", flush=True)

    await ws.send_text(json.dumps({
        "vocab": [label for label in rec.labels if label != "idle"],
        "mode": mode
    }))

    try:
        while True:
            msg = json.loads(await ws.receive_text())
            cmd = msg.get("cmd")

            if cmd == "clear":
                glosses.clear()
                spelling.clear()
                sentence_text = ""
                display_sentence_text = ""
                sentence_language = "english"
                sentence_source = ""
                last_pred = None
                pending_finish = False
                generation_id += 1
                spotter = SignSpotter()
                letter_speller.reset()

            elif cmd == "backspace":
                if mode == "letters" and spelling:
                    spelling.pop()
                elif glosses:
                    glosses.pop()

            elif cmd == "mode":
                requested = msg.get("mode")
                if requested not in ("signs", "letters"):
                    requested = mode

                if requested != mode:
                    # Switching away from letter mode closes the current word.
                    if mode == "letters":
                        close_spelling_word(spelling, glosses)

                    mode = requested
                    spotter = SignSpotter()
                    letter_speller.reset()
                    last_pred = None
                    print(f"[MODE] {mode}", flush=True)

            elif cmd == "finish":
                requested_language = str(msg.get("language", "english")).lower().strip()
                if requested_language not in UI_LANGUAGES:
                    requested_language = "english"
                start_translation(requested_language)

            elif msg.get("frame"):
                try:
                    raw = base64.b64decode(msg["frame"].split(",", 1)[1])
                    frame = cv2.imdecode(
                        np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR
                    )
                except Exception:
                    frame = None

                if frame is not None:
                    if mode == "signs":
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        rgb.flags.writeable = False
                        row = landmarks_to_row(holistic.process(rgb))
                        segment = spotter.update(row)

                        if segment is not None:
                            label, prob = rec.predict(segment)[0]
                            last_pred = {"label": label, "prob": float(prob), "kind": "sign"}

                            if label != "idle" and prob >= STATE["threshold"]:
                                if not glosses or glosses[-1] != label:
                                    glosses.append(label)
                                    print(f"[SIGN] {label} {prob * 100:.1f}%", flush=True)

                    else:
                        committed, current, prob = letter_speller.update(frame)
                        if current is not None:
                            last_pred = {
                                "label": current,
                                "prob": float(prob),
                                "kind": "letter"
                            }
                        else:
                            last_pred = None

                        if committed is not None:
                            spelling.append(committed)
                            print(
                                f"[LETTER] {committed} ({prob * 100:.1f}%) "
                                f"-> {''.join(spelling)}",
                                flush=True
                            )

                    fps_count += 1
                    elapsed = time.time() - fps_mark
                    if elapsed >= 1.0:
                        fps = fps_count / elapsed
                        fps_count = 0
                        fps_mark = time.time()

            if pending_finish and (
                translation_task is None or translation_task.done()
            ):
                next_language = pending_finish_language
                pending_finish = False
                start_translation(next_language)

            current_speech_version = speech_version
            spoke = current_speech_version > sent_speech_version

            await ws.send_text(json.dumps({
                "mode": mode,
                "glosses": glosses,
                "spelling": "".join(spelling),
                "sentence": sentence_text,
                "display_sentence": display_sentence_text,
                "language": sentence_language,
                "source": sentence_source,
                "state": spotter.state if mode == "signs" else "fingerspelling",
                "last": last_pred,
                "fps": fps,
                "spoke": spoke,
                "translating": (
                    translation_task is not None
                    and not translation_task.done()
                )
            }))

            sent_speech_version = current_speech_version

    except WebSocketDisconnect:
        print("[WEBSOCKET] Browser disconnected", flush=True)

    finally:
        generation_id += 1
        if translation_task is not None and not translation_task.done():
            translation_task.cancel()
        holistic.close()
        letter_speller.close()


@app.post("/video")
async def video(file: UploadFile = File(...)):
    """Uploaded-video route uses sign recognition and the same Groq builder."""
    rec = get_sign_model()
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    tmp_dir = Path(tempfile.mkdtemp())
    tmp = tmp_dir / f"upload{suffix}"
    tmp.write_bytes(await file.read())

    holistic = new_holistic()
    spotter = SignSpotter()
    glosses, detail = [], []
    cap = cv2.VideoCapture(str(tmp))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            segment = spotter.update(landmarks_to_row(holistic.process(rgb)))
            if segment is not None:
                label, prob = rec.predict(segment)[0]
                detail.append({"label": label, "prob": round(float(prob), 3)})
                if label != "idle" and prob >= STATE["threshold"]:
                    if not glosses or glosses[-1] != label:
                        glosses.append(label)

        text, source = await asyncio.to_thread(make_sentence, glosses)
        return JSONResponse({
            "glosses": glosses,
            "sentence": text,
            "source": source,
            "segments": detail
        })
    finally:
        cap.release()
        holistic.close()
        try:
            tmp.unlink(missing_ok=True)
            tmp_dir.rmdir()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(SIGN_MODEL_DEFAULT))
    parser.add_argument("--letter-model", default=str(LETTER_MODEL_DEFAULT))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--letter-threshold", type=float, default=0.60)
    parser.add_argument("--pause", type=float, default=2.0,
                        help="kept for compatibility; live translation is manual only")
    parser.add_argument("--no-groq", action="store_true")
    args = parser.parse_args()

    if not Path(args.model).exists():
        sys.exit(f"Sign model not found: {args.model}")
    if not Path(args.letter_model).exists():
        sys.exit(
            f"Fingerspelling model not found: {args.letter_model}\n"
            "Expected action.h5 in the project-root fingerspell folder."
        )

    STATE.update({
        "sign_model_path": args.model,
        "letter_model_path": args.letter_model,
        "threshold": args.threshold,
        "letter_threshold": args.letter_threshold,
        "pause": args.pause,
        "use_groq": not args.no_groq
    })

    get_sign_model()

    # Validate and warm-load the action.h5 model before starting the web server.
    warmup = ActionFingerSpeller(
        STATE["letter_model_path"],
        threshold=STATE["letter_threshold"]
    )
    warmup.close()

    import uvicorn
    print()
    print("======================================")
    print("       SignBridge AI Started")
    print("======================================")
    print(f"Browser: http://{args.host}:{args.port}")
    print(f"Sign model: {args.model}")
    print(f"Fingerspelling model: {args.letter_model}")
    print(f"Groq enabled: {STATE['use_groq']}")
    print("Speech: Edge TTS voices for English/Hindi/Tamil/Telugu")
    print("Sentence generation: manual Finish Sentence button")
    print("======================================")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
