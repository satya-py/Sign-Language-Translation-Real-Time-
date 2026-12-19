"""
fingerspell_runtime.py
Runtime adapter for the TensorFlow/Keras action.h5 fingerspelling model.

Expected model input: 126 values:
[left hand x,y,z * 21] + [right hand x,y,z * 21]
Expected output order: digits 0-9, then letters A-Z.
"""

from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model


ACTIONS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"
]


def extract_hand_keypoints(results):
    """Return the exact 126-feature layout used by action_live.py."""
    left = np.zeros(21 * 3, dtype=np.float32)
    right = np.zeros(21 * 3, dtype=np.float32)

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            coords = np.asarray(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32
            ).flatten()

            if handedness.classification[0].label == "Left":
                left = coords
            else:
                right = coords

    return np.concatenate([left, right]).astype(np.float32)


class ActionFingerSpeller:
    """
    Frame-by-frame static-letter classifier with stable voting.

    A letter is committed after enough recent frames agree. Holding a letter
    cannot repeatedly append it. A real hand-absence gap permits a repeated
    letter, e.g. the two N characters in ANNA.
    """

    def __init__(
        self,
        model_path,
        threshold=0.60,
        window=8,
        agree=6,
        gap_frames=6
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Fingerspelling model not found: {model_path}"
            )

        self.model = load_model(str(model_path), compile=False)

        input_shape = self.model.input_shape
        output_shape = self.model.output_shape

        if len(input_shape) != 2 or input_shape[-1] != 126:
            raise ValueError(
                f"action.h5 must accept 126 features; got {input_shape}"
            )

        if len(output_shape) != 2 or output_shape[-1] != len(ACTIONS):
            raise ValueError(
                f"action.h5 must output 36 classes; got {output_shape}"
            )

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.threshold = float(threshold)
        self.window_size = int(window)
        self.agree = int(agree)
        self.gap_frames = int(gap_frames)

        self.reset()

    def reset(self):
        self.recent = deque(maxlen=self.window_size)
        self.last_committed = None
        self.gap_count = 0
        self.current_label = None
        self.current_prob = 0.0

    def update(self, frame):
        """
        Process one BGR camera frame.
        Returns (committed_letter_or_None, current_label_or_None, confidence).
        """
        # Match action_live.py: mirror frame BEFORE MediaPipe Hands.
        mirrored = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)

        has_hand = bool(results.multi_hand_landmarks)

        if not has_hand:
            self.gap_count += 1
            self.current_label = None
            self.current_prob = 0.0

            if self.gap_count >= self.gap_frames:
                self.last_committed = None
                self.recent.clear()

            return None, None, 0.0

        features = extract_hand_keypoints(results)

        probabilities = self.model.predict(
            np.expand_dims(features, axis=0),
            verbose=0
        )[0]

        best_index = int(np.argmax(probabilities))
        label = ACTIONS[best_index]
        confidence = float(probabilities[best_index])

        self.current_label = label
        self.current_prob = confidence

        if confidence < self.threshold:
            self.gap_count += 1
            if self.gap_count >= self.gap_frames:
                self.last_committed = None
                self.recent.clear()
            return None, label, confidence

        self.gap_count = 0
        self.recent.append(label)

        counts = Counter(self.recent)
        steady, votes = counts.most_common(1)[0]

        if votes >= self.agree and steady != self.last_committed:
            self.last_committed = steady
            self.recent.clear()
            return steady, label, confidence

        return None, label, confidence

    def close(self):
        try:
            self.hands.close()
        except Exception:
            pass
