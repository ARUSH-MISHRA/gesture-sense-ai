"""SignSpeak - live ASL fingerspelling recognition with a web UI.

Run from anywhere:

    python app.py                    # use the webcam
    python app.py --images           # no camera? replay dataset photos instead

then open http://127.0.0.1:5000

The camera runs on a background thread which keeps the *latest* annotated JPEG
and the current prediction state. Flask only ever reads that state, so a slow
browser can never stall the camera.
"""

from __future__ import annotations

import argparse
import os
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

# Replay mode advances one image at a time, so the usual hold rule (10
# confident predictions, evaluated every 4th frame) would never be reached and
# the caption would stay empty. Lower it before asl_inference is imported,
# since it reads these at import time. Only the default is affected: an
# explicit value in the environment always wins.
if "--images" in __import__("sys").argv:
    os.environ.setdefault("ASL_HOLD_FRAMES", "3")
    os.environ.setdefault("ASL_MIN_CONFIDENCE", "0.5")

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

from asl_inference import HandReader, load_model_and_labels, open_camera

HOST = "127.0.0.1"
PORT = 5000
CAMERA_INDEX = int(os.environ.get("ASL_CAMERA_INDEX", "0"))

JPEG_QUALITY = 80
STREAM_FPS = 30

# Replay mode: how long each dataset image stays on screen.
SIMULATED_FRAME_SECONDS = 1.2

# Sent while the camera is not delivering frames yet. Without this the
# multipart response would block on the first read until the browser gives up.
PLACEHOLDER_JPEG = None


def placeholder_frame():
    """A dark 'waiting for camera' frame, generated once and cached."""
    global PLACEHOLDER_JPEG
    if PLACEHOLDER_JPEG is None:
        frame = np.full((360, 640, 3), 14, dtype=np.uint8)  # matches --bg
        text = "Waiting for camera..."
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        origin = ((640 - size[0]) // 2, (360 + size[1]) // 2)
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (110, 120, 124), 2, cv2.LINE_AA)
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        PLACEHOLDER_JPEG = buffer.tobytes() if ok else b""
    return PLACEHOLDER_JPEG


app = Flask(__name__)


class CameraState:
    """Thread-safe holder for everything the web UI needs."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frame_jpeg = None
        self.letter = ""
        self.confidence = 0.0
        self.hand_detected = False
        self.caption = ""
        self.error = None
        self.running = False

    def snapshot(self):
        with self.lock:
            return {
                "letter": self.letter,
                "confidence": round(self.confidence, 3),
                "hand_detected": self.hand_detected,
                "caption": self.caption,
                "running": self.running,
                "error": self.error,
            }


state = CameraState()
_camera_thread = None
_active_reader_ref = {"reader": None}


def _set_active_reader(reader):
    _active_reader_ref["reader"] = reader


def _active_reader():
    """The HandReader/Smoother owned by the camera thread (or None)."""
    return _active_reader_ref.get("reader")


def camera_running():
    return _camera_thread is not None and _camera_thread.is_alive()


# --------------------------------------------------------------------------
# Replay mode -- for machines where the camera cannot be opened
# --------------------------------------------------------------------------

SIM_WIDTH, SIM_HEIGHT = 960, 540


class _FakeLandmark:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


class _FakeHand:
    """Duck-types a MediaPipe hand result for the replay path."""

    def __init__(self, landmarks):
        self.landmark = landmarks


def default_dataset_dir():
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "American Hand Signs Dataset", "American Hand Signs Dataset", "Data",
    )


def collect_dataset_images(data_dir, letters=None):
    """Every readable image under Data/<LETTER>/, as (path, letter) pairs."""
    if not os.path.isdir(data_dir):
        return []

    wanted = [l.upper() for l in letters] if letters else None
    found = []
    for entry in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, entry)
        if not os.path.isdir(folder):
            continue
        if wanted and entry.upper() not in wanted:
            continue
        names = sorted(os.listdir(folder))
        for name in names:
            if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                found.append((os.path.join(folder, name), entry.upper()))
    return found


def _prepare_simulated_frame(image, label):
    """Place a dataset photo on a canvas so the app's own crop logic runs.

    The dataset images are already tightly cropped around the hand, so they are
    pasted into the middle of a larger frame and the crop is deliberately made
    too large for the photo. That leaves background margin, which is what makes
    the classifier's top-1 result meaningful here.
    """
    canvas = np.full((SIM_HEIGHT, SIM_WIDTH, 3), 26, dtype=np.uint8)

    art = image
    if art.ndim == 2:
        art = cv2.cvtColor(art, cv2.COLOR_GRAY2BGR)
    elif art.shape[2] == 4:
        art = cv2.cvtColor(art, cv2.COLOR_BGRA2BGR)

    max_side = int(min(SIM_WIDTH, SIM_HEIGHT) * 0.62)
    scale = max_side / max(art.shape[0], art.shape[1])
    art = cv2.resize(art, (max(1, int(art.shape[1] * scale)),
                           max(1, int(art.shape[0] * scale))))

    top = (SIM_HEIGHT - art.shape[0]) // 2
    left = (SIM_WIDTH - art.shape[1]) // 2
    canvas[top:top + art.shape[0], left:left + art.shape[1]] = art

    # The hand occupies a smaller box than the pasted photo, so `padding`
    # pushes the model's crop outward into the surrounding background.
    half = max(art.shape[0], art.shape[1]) * 0.5
    cx, cy = SIM_WIDTH / 2, SIM_HEIGHT / 2
    xs = [cx - half, cx + half, cx + half, cx - half]
    ys = [cy - half, cy + half, cy + half, cy - half]
    landmarks = [_FakeLandmark(0.5, 0.5)]
    landmarks += [_FakeLandmark(x / SIM_WIDTH, y / SIM_HEIGHT) for x, y in zip(xs, ys)]
    landmarks += [_FakeLandmark(cx / SIM_WIDTH, cy / SIM_HEIGHT) for _ in range(16)]

    cv2.putText(canvas, f"sample: {label}", (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (212, 217, 143), 2, cv2.LINE_AA)
    return canvas, _FakeHand(landmarks)


def simulated_loop(reader: HandReader, data_dir, letters, interval):
    """Replay dataset images through the real recognition pipeline."""
    images = collect_dataset_images(data_dir, letters)
    if not images:
        with state.lock:
            state.error = (
                f"No dataset images found under {data_dir}. Replay mode needs the "
                "extracted 'American Hand Signs Dataset' folder."
            )
            state.running = False
        return

    print(f"Replay mode: {len(images)} images from {data_dir}")
    print("No camera is used. Feeding dataset photos through the recogniser.")

    with state.lock:
        state.error = None
        state.running = True

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    index = 0

    try:
        while True:
            path, label = images[index % len(images)]
            index += 1

            image = cv2.imread(path)
            if image is None:
                continue

            frame, fake_hand = _prepare_simulated_frame(image, label)
            # draw=False: the overlay is already painted above, and MediaPipe's
            # drawing helper needs real protobuf landmarks, not the test double.
            info = reader.process(frame, draw=False, hand_override=fake_hand)

            ok, buffer = cv2.imencode(".jpg", frame, encode_params)
            if ok:
                with state.lock:
                    state.frame_jpeg = buffer.tobytes()
                    state.letter = info["letter"]
                    state.confidence = info["confidence"]
                    state.hand_detected = info["hand_detected"]
                    state.caption = reader.text

            time.sleep(max(0.05, interval))
    except Exception as exc:
        with state.lock:
            state.error = f"Replay loop stopped: {exc}"
        print("Replay loop stopped:", exc)
    finally:
        reader.close()
        with state.lock:
            state.running = False


# --------------------------------------------------------------------------
# Camera thread
# --------------------------------------------------------------------------

def camera_loop(reader: HandReader, camera_index=CAMERA_INDEX):
    """Own the camera: read frames, publish them, and recover from failures.

    A camera can fail at any point -- unplugged, taken over by another app, or
    never opened in the first place. Rather than exiting (which would leave the
    UI frozen on the last frame with no explanation), the loop keeps retrying
    and reports its state.
    """
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    frame_interval = 1.0 / STREAM_FPS
    capture = None
    consecutive_failures = 0

    try:
        while True:
            if capture is None:
                with state.lock:
                    state.running = False
                candidate, error = open_camera(camera_index)
                if candidate is None:
                    with state.lock:
                        state.error = error
                    print("Camera unavailable, retrying in 5s:", error)
                    time.sleep(5)
                    continue

                capture = candidate
                consecutive_failures = 0
                with state.lock:
                    state.error = None
                    state.running = True
                print("Camera ready.")

            started = time.perf_counter()
            ok, frame = capture.read()

            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    # ~1s without a frame: the device has gone away.
                    capture.release()
                    capture = None
                    with state.lock:
                        state.error = (
                            "Lost the camera feed. Reconnecting... check that the "
                            "camera is still connected and not in use by another app."
                        )
                    print("Camera lost, reconnecting...")
                time.sleep(0.03)
                continue

            consecutive_failures = 0
            if state.error and state.running:
                with state.lock:
                    state.error = None

            frame = cv2.flip(frame, 1)  # mirror, so it feels like a mirror
            info = reader.process(frame)

            ok, buffer = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                continue

            with state.lock:
                state.frame_jpeg = buffer.tobytes()
                state.letter = info["letter"]
                state.confidence = info["confidence"]
                state.hand_detected = info["hand_detected"]
                state.caption = reader.text

            # Do not spin faster than the target frame rate.
            elapsed = time.perf_counter() - started
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
    except Exception as exc:  # never leave the UI without an explanation
        with state.lock:
            state.error = f"Camera loop stopped: {exc}"
        print("Camera loop stopped:", exc)
    finally:
        if capture is not None:
            capture.release()
        reader.close()
        with state.lock:
            state.running = False


def start_camera_thread(camera_index=CAMERA_INDEX):
    """Start the camera thread once; safe to call repeatedly."""
    global _camera_thread
    if camera_running():
        return _active_reader()

    model, labels = load_model_and_labels()
    print(f"Model loaded ({len(labels)} classes: {', '.join(labels)}).")

    reader = HandReader(model, labels)
    _set_active_reader(reader)
    _camera_thread = threading.Thread(
        target=camera_loop, args=(reader, camera_index),
        daemon=True, name="asl-camera",
    )
    _camera_thread.start()
    return reader


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with state.lock:
                frame_bytes = state.frame_jpeg
            if frame_bytes is None:
                # Keep the stream alive so the <img> element resolves and can
                # show its own "unavailable" state instead of hanging.
                frame_bytes = placeholder_frame()
                time.sleep(0.5)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n\r\n"
                + frame_bytes + b"\r\n"
            )
            time.sleep(0.01)

    return Response(
        generate(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/status")
def status():
    return jsonify(state.snapshot())


def _edit_caption(action):
    """Apply a caption edit on the smoother owned by the camera thread.

    The smoother itself is left unlocked on purpose: it only holds plain Python
    attributes, and taking ``state.lock`` around the edit is enough to keep the
    reported caption consistent.
    """
    reader = _active_reader()
    if reader is None or not camera_running():
        return jsonify({"status": "error", "message": "camera not running"}), 503
    with state.lock:
        action(reader.smoother)
        state.caption = reader.text
        caption = state.caption
    return jsonify({"status": "ok", "caption": caption})


@app.route("/clear", methods=["POST"])
def clear_caption():
    return _edit_caption(lambda smoother: smoother.clear())


@app.route("/backspace", methods=["POST"])
def backspace_caption():
    return _edit_caption(lambda smoother: smoother.backspace())


@app.route("/space", methods=["POST"])
def add_space():
    return _edit_caption(lambda smoother: smoother.add_space())


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="SignSpeak - ASL fingerspelling recognition web app.",
        epilog="With --images no camera is used: dataset photos are replayed "
               "through the recogniser so the app can be demonstrated on a "
               "machine whose webcam is unavailable.",
    )
    parser.add_argument(
        "--images", action="store_true",
        help="replay dataset images instead of using the camera",
    )
    parser.add_argument(
        "--letters", default=None,
        help="with --images, only replay these letters (e.g. ABC)",
    )
    parser.add_argument(
        "--interval", type=float, default=SIMULATED_FRAME_SECONDS,
        help=f"seconds per replayed image (default {SIMULATED_FRAME_SECONDS})",
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="dataset folder to replay from (default: the bundled dataset)",
    )
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help=f"camera index (default {CAMERA_INDEX})",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    print("Loading model...")
    try:
        model, labels = load_model_and_labels()
    except (FileNotFoundError, ValueError) as exc:
        print(f"FATAL: {exc}")
        raise SystemExit(1)
    print(f"Model loaded ({len(labels)} classes: {', '.join(labels)}).")

    reader = HandReader(model, labels)
    _set_active_reader(reader)

    global _camera_thread
    if args.images:
        data_dir = args.data_dir or default_dataset_dir()
        letters = list(args.letters) if args.letters else None
        _camera_thread = threading.Thread(
            target=simulated_loop,
            args=(reader, data_dir, letters, args.interval),
            daemon=True, name="asl-replay",
        )
    else:
        _camera_thread = threading.Thread(
            target=camera_loop, args=(reader, args.camera),
            daemon=True, name="asl-camera",
        )
    _camera_thread.start()

    print(f"Starting server on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        app.run(host=HOST, port=PORT, debug=False, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        if _camera_thread is not None:
            _camera_thread.join(timeout=2)


if __name__ == "__main__":
    main()
