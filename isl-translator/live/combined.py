"""combined.py - ISL live demo with BOTH models, switched by hand.

Put this file in  isl-translator/live/  (next to live_demo.py) and run:

    python combined.py

Two modes. Each one runs the SAME inference code you already have, unchanged:

  SIGNS mode   (press S)  = live_demo.py
      camera frame -> MediaPipe Holistic -> landmarks_to_row() -> SignSpotter
      -> Recogniser (models/signs_best87.pt) -> word

  LETTERS mode (press L)  = the "11. Test in Real Time" cell of Action Detection Refined.ipynb
      camera frame -> cv2.flip -> MediaPipe Hands -> extract_hand_keypoints() (126 numbers)
      -> models/action.h5 -> letter / digit

Only the active mode's tracker runs, so the two models never see each other's input.
You decide which one is active, so there is no guessing and no wrong-model output.

Keys
    S          signs mode
    L          letters mode
    C          make the sentence from the words collected so far
    Backspace  undo the last letter / word
    X          clear everything without making a sentence
    Q          quit

Sentences are made ONLY when you press C. Collect all your words first (signs with S,
spelled words with L), then press C once. Nothing is sent to the sentence builder before that.

How letters become words
    The model's probabilities are AVERAGED over the last few frames (default 8). A letter
    is accepted only when the averaged answer is at least 60% sure, so the half-formed
    hand shapes you pass through on the way to a letter are outvoted and never shown.
    Only accepted letters appear on screen; the raw per-frame guesses are not displayed.
    The same letter is not accepted twice in a row while you hold the hand there.
    For a double letter (LL, EE), take your hand out of view for a moment between them.
    A spelled word stays open while you spell. It is closed when you press S (back to signs)
    or C (make the sentence). Wrong letter? Press Backspace to delete it.
"""

import argparse
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import sentence as sentence_builder  # noqa: E402
import groq_sentence  # noqa: E402
from live_demo import Recogniser, SignSpotter, draw  # noqa: E402  (this imports torch first)
from record import landmarks_to_row  # noqa: E402

import mediapipe as mp  # noqa: E402

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Same order as `actions` in Action Detection Refined.ipynb (and therefore as action.h5's outputs).
LETTERS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
           'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']


# =====================================================================================
# Fingerspelling helpers: copied unchanged from Action Detection Refined.ipynb
# =====================================================================================
def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def extract_hand_keypoints(results):
    """126 numbers: [left hand x,y,z * 21 | right hand x,y,z * 21], zeros for a missing hand."""
    left = np.zeros(21 * 3)
    right = np.zeros(21 * 3)
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            if handedness.classification[0].label == 'Left':
                left = coords
            else:
                right = coords
    return np.concatenate([left, right])


def draw_styled_landmarks(image, results):
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            if handedness.classification[0].label == 'Left':
                landmark_spec = mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4)
                connection_spec = mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2)
            else:
                landmark_spec = mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4)
                connection_spec = mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                      landmark_spec, connection_spec)


def load_letter_model(path):
    from tensorflow import keras  # imported after torch (via live_demo), as in the earlier runs
    model = keras.models.load_model(path)
    if tuple(model.input_shape[1:]) != (126,) or model.output_shape[-1] != len(LETTERS):
        sys.exit(f"{path}: expected input (126,) and {len(LETTERS)} classes, "
                 f"got {model.input_shape} -> {model.output_shape}")
    return model


class LetterReader:
    """Turns noisy per-frame predictions into accepted letters.

    The fingerspelling model answers on every frame, including the frames where your hand is
    still moving into shape or MediaPipe is tracking badly. So instead of trusting one frame,
    we AVERAGE the model's 36 probabilities over the last `window` frames and only accept a
    letter when that average is confident. Passing frames of a different letter pull the
    average down below the threshold, so they are never accepted.

    A letter that was just accepted is not accepted again until the hand leaves the view
    (otherwise holding 'A' would type AAAAAA).
    """

    def __init__(self, window=8, threshold=0.6, absent_frames=8):
        self.window = deque(maxlen=window)           # the last N probability vectors
        self.threshold = threshold
        self.absent_frames = absent_frames           # lost-hand frames before we reset
        self.absent = 0
        self.last = None                             # last accepted letter

    def reset(self):
        self.window.clear()
        self.absent = 0
        self.last = None

    def update(self, probs):
        """probs: the model's 36 probabilities for this frame, or None if no hand was seen.

        Returns (letter, averaged probability) when a new letter is accepted, otherwise None.
        """
        if probs is None:                            # no hand found in this frame
            self.absent += 1
            # MediaPipe sometimes drops the hand for a frame or two (bad light): ignore that.
            if self.absent >= self.absent_frames:    # the hand really left
                self.window.clear()
                self.last = None                     # the same letter is allowed again
            return None
        self.absent = 0
        self.window.append(np.asarray(probs, dtype=np.float64))
        if len(self.window) < self.window.maxlen:
            return None                              # not enough frames to average yet
        average = np.mean(self.window, axis=0)
        index = int(np.argmax(average))
        if average[index] < self.threshold:
            return None                              # not sure enough yet
        letter = LETTERS[index]
        if letter == self.last:
            return None                              # still holding the one we already took
        self.last = letter
        return letter, float(average[index])


# =====================================================================================
# Main loop
# =====================================================================================
def make_sentence(words, use_llm):
    """Words -> (sentence, source). Groq first; the offline rules only if Groq fails."""
    print(f"words sent for the sentence: {words}", flush=True)
    if use_llm:
        try:
            return groq_sentence.sentence_from_words(words), "groq"
        except groq_sentence.GroqError as error:
            print(f"GROQ FAILED: {error}\n-> using the offline rules instead", flush=True)

    # Offline rules know nothing about names: set {NAME} words aside, add them back after.
    is_name = lambda w: w.startswith("{") and w.endswith("}") and len(w) > 2
    plain = [w for w in words if not is_name(w)]
    names = [w[1:-1].title() for w in words if is_name(w)]
    text = sentence_builder.build(plain, use_llm=False)[0] if plain else ""
    for name in names:
        who = "My friend's name is" if "friend" in plain else "My name is"
        text = f"{text} {who} {name}.".strip()
    return text, "rules"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(HERE / "models" / "signs_best87.pt"),
                   help="sign model checkpoint")
    p.add_argument("--letter-model", default=str(HERE / "models" / "action.h5"),
                   help="fingerspelling model")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.35,
                   help="min confidence for a sign (was 0.50; lower accepts more signs)")
    p.add_argument("--letter-conf", type=float, default=0.60,
                   help="min averaged confidence for a letter")
    p.add_argument("--letter-window", type=int, default=8,
                   help="frames averaged before a letter is accepted (smaller = faster, "
                        "less smoothing)")
    p.add_argument("--no-llm", action="store_true", help="always use the rule-based sentences")
    args = p.parse_args()

    for path in (args.model, args.letter_model):
        if not Path(path).exists():
            sys.exit(f"file not found: {path}")

    # ---- load everything once, up front, so switching modes during the demo is instant
    rec = Recogniser(args.model)
    print(f"sign model:   {len(rec.labels)} classes  ({args.model})")
    letter_model = load_letter_model(args.letter_model)
    print(f"letter model: {len(LETTERS)} classes  ({args.letter_model})")

    holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.5,
                                              min_tracking_confidence=0.5, model_complexity=1)
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5,
                           min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        sys.exit("could not open the camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # ---- state
    mode = "signs"                          # "signs" or "letters"
    spotter = SignSpotter()                 # cuts the moving part of a sign (signs mode)
    reader = LetterReader(args.letter_window, args.letter_conf)
    glosses = []                            # words of the sentence being built
    spelling = []                           # letters of the word being spelled
    gloss_times = {}                        # when each sign entered the sentence (for repeats)
    sentence_text, source = "", ""
    last_pred = None
    last_sign_time = last_letter_time = time.time()
    fps, fps_mark, fps_count = 0.0, time.time(), 0
    lock = threading.Lock()

    def close_spelling():
        """Turn the letters typed so far into one word of the sentence."""
        if spelling:
            word = "".join(spelling)
            if word.isdigit():
                token = word                 # digits ("25") are numbers
            elif word == "I":
                # A name is never one letter. The sign for "I" (pointing at yourself) looks
                # like the letter I, so a lone "I" is the pronoun, not a spelled name.
                token = "i"
            else:
                # anything else was fingerspelled, usually a name; {CURLY BRACES} tell the
                # sentence builder that it is a spelled word
                token = "{" + word + "}"
            with lock:
                glosses.append(token)
                spelling.clear()

    def finish_sentence():
        nonlocal sentence_text, source
        close_spelling()
        with lock:
            words = list(glosses)
        if not words:
            return
        text, src = make_sentence(words, use_llm=not args.no_llm)
        with lock:
            sentence_text, source = text, src
            glosses.clear()
            gloss_times.clear()
        print(f"SENTENCE: {text}   [{src}]", flush=True)

    def set_mode(new_mode):
        nonlocal mode, spotter, last_pred
        if new_mode == mode:
            return
        close_spelling()
        mode = new_mode
        spotter = SignSpotter()             # start each mode with a clean slate
        reader.reset()
        last_pred = None
        print(f"mode: {mode.upper()}", flush=True)

    window = "ISL live translator (S = signs, L = letters)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 720)
    print("Started in SIGNS mode.  S = signs   L = letters   C = make sentence   X = clear   Q = quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.time()

            # ------------------------------------------------------------------ SIGNS
            if mode == "signs":
                # exactly live_demo.py: the frame is NOT flipped for the model
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                row = landmarks_to_row(holistic.process(rgb))

                segment = spotter.update(row)
                if segment is not None:
                    top = rec.predict(segment)
                    label, prob = top[0]
                    last_pred = (label, prob)
                    if label != "idle" and prob >= args.threshold:
                        with lock:
                            # same repeat rule as live_demo.py
                            repeat = (glosses and (glosses[-1] == label or
                                      (label in glosses and now - gloss_times.get(label, 0) < 8.0)))
                            if not repeat:
                                glosses.append(label)
                                gloss_times[label] = now
                        last_sign_time = now
                        print(f"sign: {label} {prob*100:.0f}%  "
                              f"(next: {top[1][0]} {top[1][1]*100:.0f}%)", flush=True)

                shown = cv2.flip(frame, 1)          # mirror only for display
                status, shown_threshold = spotter.state, args.threshold

            # ---------------------------------------------------------------- LETTERS
            else:
                # exactly the notebook's real-time cell: flip FIRST, then MediaPipe Hands
                flipped = cv2.flip(frame, 1)
                image, results = mediapipe_detection(flipped, hands)
                draw_styled_landmarks(image, results)

                if results.multi_hand_landmarks:
                    keypoints = extract_hand_keypoints(results)
                    probs = letter_model.predict(np.expand_dims(keypoints, axis=0), verbose=0)[0]
                else:
                    probs = None                    # the notebook never trained on "no hand"

                got = reader.update(probs)
                if got:
                    letter, prob = got
                    last_pred = (letter, prob)      # the only letter prediction shown on screen
                    spelling.append(letter)
                    last_letter_time = last_sign_time = now
                    print(f"letter: {letter} {prob*100:.0f}%", flush=True)

                shown = image
                status, shown_threshold = "letters", args.letter_conf


            fps_count += 1
            if now - fps_mark >= 0.5:
                fps, fps_mark, fps_count = fps_count / (now - fps_mark), now, 0

            # ------------------------------------------------------------------- screen
            with lock:
                tokens = glosses + (["".join(spelling) + "_"] if spelling else [])
                shown = draw(shown.copy(), tokens, sentence_text, source, status,
                             last_pred, fps, shown_threshold)
            w = shown.shape[1]
            cv2.rectangle(shown, (w - 345, 90), (w, 112), (0, 0, 0), -1)   # cover draw()'s old key hint
            cv2.putText(shown, f"{fps:.0f} fps | S signs  L letters  C sentence",
                        (w - 340, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1)
            cv2.putText(shown, f"MODE: {mode.upper()}", (14, 135),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(window, shown)

            # --------------------------------------------------------------------- keys
            key = cv2.waitKey(1) & 0xFF
            ch = chr(key).lower() if 0 < key < 128 else ""
            if ch == "q" or key == 27:
                break
            elif ch == "s":
                set_mode("signs")
            elif ch == "l":
                set_mode("letters")
            elif ch == "c":                         # make the sentence now
                close_spelling()                    # include a word still being spelled
                # runs in a thread so the video does not freeze while an LLM answers
                threading.Thread(target=finish_sentence, daemon=True).start()
            elif ch == "x":                         # throw everything away
                with lock:
                    glosses.clear()
                    spelling.clear()
                    gloss_times.clear()
                    sentence_text = ""
            elif key in (8, 127):                   # Backspace
                with lock:
                    if spelling:
                        spelling.pop()
                    elif glosses:
                        glosses.pop()
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        holistic.close()
        hands.close()
        cv2.destroyAllWindows()
        print("final sentence:", sentence_text or "(none)")


if __name__ == "__main__":
    main()