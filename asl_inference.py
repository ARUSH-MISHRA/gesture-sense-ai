"""Shared inference helpers for the ASL fingerspelling project.

Everything that turns a webcam frame into a letter lives here, so that
``app.py`` (Flask/web UI), ``fingerspell_predict.py`` (OpenCV window) and the
notebooks all use exactly one implementation.

Pipeline
--------
    frame (BGR)
      -> MediaPipe Hands landmarks
      -> square bounding box around the hand (+ padding)
      -> rotate so the wrist -> middle-finger-MCP axis points up
      -> resize to IMG_SIZE x IMG_SIZE, scale to [0, 1]
      -> CNN -> 5-frame moving average -> LetterSmoother -> text
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

# Must match the resolution the model was trained on (64x64x3).
IMG_SIZE = 64

# Extra margin (in pixels) added around the hand bounding box before cropping.
CROP_PADDING = 100

# How many frames to skip between predictions (predicting every frame is slow
# and adds nothing, because the smoother averages consecutive predictions).
PREDICT_EVERY_N = 4

# Number of predictions averaged together before/while smoothing.
PREDICTION_BUFFER = 5

# Minimum averaged confidence required for a letter to count at all.
# Override without editing code, e.g. set ASL_MIN_CONFIDENCE=0.6 for a looser
# (noisier) feel or 0.85 for a stricter one.
MIN_CONFIDENCE = float(os.environ.get("ASL_MIN_CONFIDENCE", "0.75"))

# Consecutive confident predictions needed before a letter is typed.
# Override with ASL_HOLD_FRAMES.
HOLD_FRAMES_TO_COMMIT = int(os.environ.get("ASL_HOLD_FRAMES", "10"))

# Consecutive frames without a hand that are treated as "word finished".
NO_HAND_FRAMES_FOR_SPACE = 15

# Model input channel order. The model was trained on cv2 BGR images, so the
# live path must stay BGR too (do NOT convert the crop to RGB downstream).
MODEL_CHANNEL_ORDER = "BGR"

# Files that hold the trained model and its class order.
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "asl_realphoto_cnn.h5"
LABELS_PATH = HERE / "realphoto_labels.json"


# --------------------------------------------------------------------------
# Model / label loading
# --------------------------------------------------------------------------

def load_model_and_labels(model_path=None, labels_path=None):
    """Load the trained Keras model and the ordered class labels.

    Imported lazily so that modules which do not need TensorFlow (for example
    the landmark collector) do not pay for importing it.
    """
    from tensorflow.keras.models import load_model

    model_path = Path(model_path or MODEL_PATH)
    labels_path = Path(labels_path or LABELS_PATH)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Train it first with CNN_test.ipynb (Run All)."
        )
    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Labels not found: {labels_path}\n"
            "Train the model first with CNN_test.ipynb (Run All)."
        )

    model = load_model(model_path)

    with open(labels_path, "r", encoding="utf-8") as fh:
        labels = json.load(fh)

    outputs = int(model.output_shape[-1])
    if len(labels) != outputs:
        raise ValueError(
            f"Label count ({len(labels)}) does not match model output size "
            f"({outputs}). Re-run the training notebook so both are written "
            "from the same class list."
        )

    return model, list(labels)


def load_labels(labels_path=None):
    """Load just the class labels (used by the landmark collector)."""
    labels_path = Path(labels_path or LABELS_PATH)
    with open(labels_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------

def rotate_image(image, angle):
    """Rotate about the centre, creating an output large enough to avoid
    corner clipping, then centre-crop back to the original size."""
    h, w = image.shape[:2]
    if abs(angle) < 1e-6:
        return image.copy()  # avoid needless interpolation blur

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    rotated = cv2.warpAffine(
        image, matrix, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE
    )
    return cv2.getRectSubPix(rotated, (w, h), (new_w / 2.0, new_h / 2.0))


def hand_angle(hand_landmarks, width, height):
    """Angle (degrees) that rotates the wrist -> middle-finger-MCP axis to
    vertical, so the hand appears upright to the CNN."""
    wrist = hand_landmarks.landmark[0]
    middle_base = hand_landmarks.landmark[9]
    dx = (middle_base.x - wrist.x) * width
    dy = (middle_base.y - wrist.y) * height
    if dx == 0 and dy == 0:
        return 0.0
    return math.degrees(math.atan2(dx, -dy))


def square_crop_box(hand_landmarks, width, height, padding=CROP_PADDING):
    """Square box around the hand, clamped to the frame.

    Returns ``(x_min, y_min, x_max, y_max)``. It is guaranteed that
    ``x_max > x_min`` and ``y_max > y_min`` whenever the frame is non-empty.
    """
    xs = [lm.x * width for lm in hand_landmarks.landmark]
    ys = [lm.y * height for lm in hand_landmarks.landmark]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    size = max(x_max - x_min, y_max - y_min, 1.0) + 2 * padding
    cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0

    x0 = int(max(0, min(width - 1, cx - size / 2.0)))
    y0 = int(max(0, min(height - 1, cy - size / 2.0)))
    x1 = int(max(0, min(width, cx + size / 2.0)))
    y1 = int(max(0, min(height, cy + size / 2.0)))

    # A tiny or degenerate crop (hand partly off-screen) is unusable.
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    return x0, y0, x1, y1


def preprocess(frame, box, angle):
    """Crop / rotate / resize one hand region into model input."""
    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None, None

    rotated = rotate_image(crop, angle) if angle else crop
    if rotated.size == 0:
        return None, None

    resized = cv2.resize(rotated, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype(np.float32) / 255.0
    return normalized.reshape(1, IMG_SIZE, IMG_SIZE, 3), normalized


def predict_letter(model, labels, frame, hand_landmarks, box, angle):
    """Single-frame prediction for one hand.

    Returns ``(probs, index, letter, confidence)``.
    """
    batch, _ = preprocess(frame, box, angle)
    if batch is None:
        return None, None, "", 0.0

    probs = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probs))
    if index >= len(labels):
        return probs, index, "", float(np.max(probs))
    return probs, index, labels[index], float(np.max(probs))


# --------------------------------------------------------------------------
# Text assembly
# --------------------------------------------------------------------------

class LetterSmoother:
    """Turn a stream of per-frame predictions into typed text.

    A letter must be predicted with at least ``min_confidence`` for
    ``hold_frames`` consecutive predictions before it is appended, so a shaky
    hand does not spray random letters. ``None`` input (no hand) resets the
    streak and inserts a single space once the hand has been gone long enough.
    """

    def __init__(
        self,
        hold_frames=HOLD_FRAMES_TO_COMMIT,
        min_confidence=MIN_CONFIDENCE,
        space_after=NO_HAND_FRAMES_FOR_SPACE,
        buffer_size=PREDICTION_BUFFER,
    ):
        self.hold_frames = hold_frames
        self.min_confidence = min_confidence
        self.space_after = space_after
        self.buffer = deque(maxlen=buffer_size)
        self.buffer_letter = None
        self.text = ""
        self.streak_letter = ""
        self.streak = 0
        self.no_hand_frames = 0
        self.current_letter = ""
        self.current_confidence = 0.0
        self.hand_detected = False
        self.letters = []

    # -- prediction stream -------------------------------------------------

    def reset_buffer(self):
        """Forget the averaging window (called when the hand disappears)."""
        self.buffer.clear()
        self.buffer_letter = None

    def update(self, prediction):
        """Feed one frame.

        ``prediction`` is:

        * a probability vector -- a hand was found and classified
        * ``False`` -- a hand was found but could not be used (a degenerate
          crop). The hold streak is preserved: a single unusable frame must not
          read as "the hand left the frame", or the streak could never build.
        * ``None`` -- no hand is visible at all
        """
        if prediction is None or prediction is False:
            self.hand_detected = False
            self.reset_buffer()
            self.streak_letter = ""
            self.streak = 0
            self.current_letter = ""
            self.current_confidence = 0.0

            if prediction is False:
                # Hand present but unusable: do not count toward a word break.
                self.no_hand_frames = 0
                return self.current_letter

            self.no_hand_frames += 1
            if self.no_hand_frames == self.space_after:
                self.add_space()
            elif self.no_hand_frames > self.space_after:
                self.no_hand_frames = self.space_after + 1
            return self.current_letter

        self.hand_detected = True
        self.no_hand_frames = 0

        index = int(np.argmax(prediction))
        letter = self.letters[index] if self.letters else str(index)

        # The buffer is a *per-letter* average: mixing the previous letter's
        # predictions into the new one drags its average confidence down, which
        # would make a newly shown letter take many extra frames to commit.
        if letter != self.buffer_letter:
            self.buffer.clear()
            self.buffer_letter = letter

        self.buffer.append(prediction)
        averaged = np.mean(self.buffer, axis=0)
        index = int(np.argmax(averaged))
        self.current_confidence = float(averaged[index])
        self.current_letter = self.letters[index] if self.letters else str(index)

        if self.current_confidence < self.min_confidence:
            self.streak_letter = ""
            self.streak = 0
            return self.current_letter

        if self.current_letter == self.streak_letter:
            self.streak += 1
        else:
            self.streak_letter = self.current_letter
            self.streak = 1

        # Append exactly once per held letter; the streak keeps counting so the
        # next *different* letter is still detected immediately.
        if self.streak == self.hold_frames:
            self.text += self.current_letter

        return self.current_letter

    # -- labels ------------------------------------------------------------

    def attach_labels(self, letters):
        self.letters = list(letters)
        return self

    # -- editing -----------------------------------------------------------

    def add_space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def backspace(self):
        """Delete the last typed word-character, including trailing spaces."""
        self.text = self.text.rstrip(" ")
        if self.text:
            self.text = self.text[:-1]

    def clear(self):
        self.text = ""
        self.reset_buffer()
        self.streak_letter = ""
        self.streak = 0
        self.no_hand_frames = 0


# --------------------------------------------------------------------------
# Per-frame hand reader
# --------------------------------------------------------------------------

class HandReader:
    """MediaPipe Hands + model + smoother, wrapped into one per-frame call."""

    def __init__(
        self,
        model,
        labels,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        model_complexity=0,
        static_image_mode=False,
    ):
        import mediapipe as mp

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        self.model = model
        self.labels = list(labels)
        self.smoother = LetterSmoother().attach_labels(self.labels)

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
        )
        self.frame_count = 0
        self.last_prediction = None

    # -- properties mirroring the smoother --------------------------------

    @property
    def letter(self):
        return self.smoother.current_letter

    @property
    def confidence(self):
        return self.smoother.current_confidence

    @property
    def text(self):
        return self.smoother.text

    @property
    def hand_detected(self):
        return self.smoother.hand_detected

    # -- main entry point --------------------------------------------------

    def process(self, frame_bgr, draw=True, predict_every_n=PREDICT_EVERY_N,
                hand_override=None):
        """Analyse one BGR frame.

        ``hand_override`` supplies a hand result directly (a test double for the
        replay path, which feeds dataset photos through the same code). Real
        MediaPipe detection is skipped in that case.

        Returns a dict with the box, current letter/confidence, the text typed
        so far, and whether a hand was found. The frame is annotated in place
        when ``draw`` is True.
        """
        self.frame_count += 1
        height, width = frame_bgr.shape[:2]

        if hand_override is not None:
            multi_hand_landmarks = [hand_override]
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = self.hands.process(rgb)
            multi_hand_landmarks = results.multi_hand_landmarks

        info = {
            "box": None,
            "letter": "",
            "confidence": 0.0,
            "hand_detected": False,
            "text": self.smoother.text,
        }

        if not multi_hand_landmarks:
            self.smoother.update(None)
            info["letter"] = self.smoother.current_letter
            info["confidence"] = self.smoother.current_confidence
            info["text"] = self.smoother.text
            if draw:
                cv2.putText(
                    frame_bgr, "No hand detected", (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 235), 2,
                )
            return info

        hand_landmarks = multi_hand_landmarks[0]
        if draw:
            self.mp_drawing.draw_landmarks(
                frame_bgr, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
            )

        box = square_crop_box(hand_landmarks, width, height)
        if box is None:
            # Hand present but the crop is unusable. Pass False (not None) so
            # the smoother does not treat this as the hand leaving the frame.
            self.smoother.update(False)
            info["hand_detected"] = True
            info["text"] = self.smoother.text
            return info

        should_predict = self.frame_count % max(1, predict_every_n) == 0

        # Between predictions the previous result is reused, NOT None: None
        # means "no hand in frame", so sending it here would clear the hold
        # streak on every skipped frame and no letter could ever be committed.
        prediction = self.last_prediction

        if should_predict:
            angle = hand_angle(hand_landmarks, width, height)
            try:
                prediction, _, _, _ = predict_letter(
                    self.model, self.labels, frame_bgr, hand_landmarks, box, angle
                )
                self.last_prediction = prediction
            except Exception as exc:  # keep the stream alive on bad frames
                print("Prediction error:", exc)
                prediction = self.last_prediction

        # The smoother is updated on every frame the hand is visible: with a
        # fresh prediction when due, otherwise with the previous one. That keeps
        # the "hand has left the frame" counter honest, which matters because a
        # brief absence must not be mistaken for a word break.
        if prediction is not None:
            self.smoother.update(prediction)

        info.update(
            box=box,
            letter=self.smoother.current_letter,
            confidence=self.smoother.current_confidence,
            hand_detected=True,
            text=self.smoother.text,
        )

        if draw:
            x0, y0, x1, y1 = box
            confident = info["confidence"] >= self.smoother.min_confidence
            color = (212, 217, 143) if confident else (61, 162, 232)
            cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), color, 2)
            if info["letter"] and confident:
                cv2.putText(
                    frame_bgr,
                    f'{info["letter"]} {info["confidence"] * 100:.0f}%',
                    (x0, max(22, y0 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2,
                )

        return info

    def close(self):
        try:
            self.hands.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Video capture
# --------------------------------------------------------------------------

def _backend_candidates():
    """Capture backends to try, in order.

    On Windows, DirectShow and Media Foundation behave differently for the same
    device, and which one works can depend on the driver, so both are tried
    before falling back to OpenCV's automatic choice.
    """
    if os.name == "nt":
        order = ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"]
        return [getattr(cv2, name) for name in order if hasattr(cv2, name)]
    return [cv2.CAP_ANY]


def open_camera(index=0, width=640, height=480, attempts=4, delay=0.6):
    """Open a webcam and verify that a frame can actually be read.

    Two Windows realities are handled here:

    * ``VideoCapture`` reports success while never delivering a frame, so a
      frame read is part of the contract.
    * The first open attempt commonly fails outright for a second or two while
      the driver wakes up -- especially on the built-in camera of a laptop that
      has just booted. Giving up immediately produces a spurious "cannot open
      device" error for a camera that is perfectly fine, so each backend is
      retried with a short pause.

    Returns ``(capture, None)`` on success or ``(None, message)`` on failure.
    """
    errors = []
    for backend in _backend_candidates():
        backend_name = next(
            (n for n in dir(cv2) if n.startswith("CAP_") and getattr(cv2, n) == backend),
            str(backend),
        )
        for attempt in range(1, attempts + 1):
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # The driver may need a moment before the first frame arrives.
                for _ in range(10):
                    ok, frame = capture.read()
                    if ok and frame is not None and frame.size:
                        return capture, None
                    time.sleep(0.1)

                errors.append(f"{backend_name}: opened but delivered no frames")
                capture.release()
                break  # this backend works for opening; retrying will not help

            capture.release()
            if attempt < attempts:
                time.sleep(delay)

        errors.append(f"{backend_name}: could not open device {index}")

    message = (
        f"Could not read from camera {index}. "
        + "; ".join(errors)
        + ". Check that the camera is not disabled in Windows Settings > Privacy "
        "& security > Camera, close other apps using it (Zoom/Teams/Camera), and "
        "if you have more than one camera try setting ASL_CAMERA_INDEX=1."
    )
    return None, message
