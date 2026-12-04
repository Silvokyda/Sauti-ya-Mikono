"""
app.py - the demo web app. Runs fully offline on your laptop.

    python app.py      then open http://127.0.0.1:5000

Needs sign_model.keras and labels.json (from the Colab notebook) in this folder.
Choose "Start camera" for a live signer, or "Play a video" for a pre-recorded demo.
Recognised words appear on screen and are spoken by the browser.
"""
import collections
import json
import os
import threading
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from features import (CLIP_SECONDS, FEATURE_VERSION, IDLE_LABEL, SEQ_LEN, HandTracker, draw_hands,
                      frame_features, resample_sequence)

HERE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(HERE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
DEMO_DIR = os.path.join(HERE, "data", "demo_clips")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}

# ------------------------------------------------------------------ tuning
CONFIDENCE = 0.80     # model must be at least this sure
MIN_MARGIN = 0.15     # top class must beat the runner-up by this much
STABLE_HITS = 3       # ...this many predictions in a row before a word is accepted
PREDICT_EVERY = 0.15  # seconds between predictions
CAMERA_INDEX = 0
STREAM_WIDTH = 640  # Tracking and preview use a smaller frame to keep playback responsive.


class SignPredictor:
    """Keeps the last ~2 s of hand features and turns them into words."""

    def __init__(self, model, labels, temperature=1.0):
        self.model = model
        self.labels = labels
        self.temperature = max(float(temperature), 0.05)
        self.reset()

    def reset(self):
        self.buf = collections.deque()
        self.history = collections.deque(maxlen=STABLE_HITS)
        self.last_pred_t = -1e9
        self.blocked = None          # word just spoken; must change before it can repeat
        self.top = None
        self.low_confidence_since = None

    def update(self, t, feat, has_hand):
        """Add one frame (t in seconds). Returns a new word or None."""
        self.buf.append((t, feat, has_hand))
        while self.buf and t - self.buf[0][0] > CLIP_SECONDS + 0.5:
            self.buf.popleft()
        if t - self.last_pred_t < PREDICT_EVERY:
            return None
        self.last_pred_t = t
        if t - self.buf[0][0] < CLIP_SECONDS * 0.9:
            return None                                   # not enough history yet

        if not any(h for (tt, _, h) in self.buf if t - tt < 0.5):
            self.history.clear()
            self.blocked = None
            self.top = None
            self.low_confidence_since = None
            return None

        times = [b[0] for b in self.buf]
        feats = np.stack([b[1] for b in self.buf])
        seq = resample_sequence(times, feats, t, CLIP_SECONDS, SEQ_LEN)
        started = time.perf_counter()
        probs = np.asarray(self.model(seq[None, ...], training=False))[0]
        latency_ms = (time.perf_counter() - started) * 1000.0
        if probs.ndim != 1 or len(probs) != len(self.labels) or not np.all(np.isfinite(probs)):
            self.history.clear()
            self.top = {"label": None, "conf": 0.0, "margin": 0.0,
                        "latency_ms": latency_ms, "hands": sum(bool(x[2]) for x in self.buf),
                        "accepted": False, "reason": "invalid model output"}
            return None
        # Temperature scaling learned on validation data can soften overconfident
        # probabilities without changing the model's class ordering.
        probs = np.clip(probs.astype(np.float64), 1e-7, 1.0)
        probs = np.power(probs, 1.0 / self.temperature)
        probs /= probs.sum()
        order = np.argsort(probs)
        i = int(order[-1])
        label, conf = self.labels[i], float(probs[i])
        margin = conf - (float(probs[order[-2]]) if len(order) > 1 else 0.0)
        confident = conf >= CONFIDENCE and margin >= MIN_MARGIN
        self.top = {"label": label, "conf": conf, "margin": margin,
                    "latency_ms": latency_ms, "hands": sum(bool(x[2]) for x in self.buf),
                    "accepted": False,
                    "reason": "" if confident else "low confidence or unclear class margin"}

        # A trained reject class is useful evidence that this is not one of the
        # words the app can speak. Treat it like a clear transition, never a word.
        if confident and label.startswith("_"):
            self.history.clear()
            self.blocked = None
            self.low_confidence_since = None
            self.top["reason"] = "no sign or unsupported sign"
            return None

        if confident and self.blocked is not None and label != self.blocked:
            self.blocked = None      # a different confident sign (or idle): last word is finished
        if confident:
            self.low_confidence_since = None
        else:
            self.history.append(None)
            if self.blocked is not None:
                if self.low_confidence_since is None:
                    self.low_confidence_since = t
                elif t - self.low_confidence_since >= 0.6:
                    # A sustained uncertain transition can separate two repetitions
                    # of the same sign, while a held, confident sign stays blocked.
                    self.blocked = None
                    self.history.clear()
            return None
        self.history.append(label)
        if (len(self.history) == STABLE_HITS and all(h == label for h in self.history)
                and label != IDLE_LABEL and label != self.blocked):
            self.blocked = label
            self.top["accepted"] = True
            return label
        return None


def placeholder_jpeg(text):
    img = np.full((540, 960, 3), (40, 38, 31), np.uint8)
    cv2.putText(img, text, (60, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 210, 205), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


class Engine:
    """Background thread: reads frames, tracks hands, predicts, encodes the video stream."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.lock = threading.Lock()
        self.pending = None
        self.mode = "idle"
        self.message = ""
        self.jpeg = placeholder_jpeg("Start the camera or play a video")
        self.frame_no = 0
        self.words = []
        self.next_id = 1
        threading.Thread(target=self._run, daemon=True).start()

    # called from Flask
    def request(self, source):
        with self.lock:
            self.pending = source

    def clear_words(self):
        with self.lock:
            self.words = []

    def state(self, since):
        with self.lock:
            return {
                "mode": self.mode,
                "message": self.message,
                "words": [w for w in self.words if w["id"] > since],
                "top": self.predictor.top,
            }

    # background loop
    def _open(self, source, tracker):
        self.predictor.reset()
        tracker.reset()
        kind = source[0]
        if kind == "camera":
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = cv2.VideoCapture(CAMERA_INDEX, backend)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not cap.isOpened():
                return None, "idle", "Camera not found. Close other apps using it, or set CAMERA_INDEX = 1 in app.py."
            return cap, "camera", "Camera on"
        if kind == "file":
            cap = cv2.VideoCapture(source[1])
            if not cap.isOpened():
                return None, "idle", "That video could not be opened. Try an .mp4 file."
            return cap, "file", "Playing " + os.path.basename(source[1])
        return None, "idle", ""

    def _run(self):
        try:
            tracker = HandTracker()
        except Exception as exc:
            with self.lock:
                self.mode = "idle"
                self.message = f"Could not start MediaPipe hand tracking. Run once while online to download its model. Details: {exc}"
            return
        cap, fps, frame_i, t0 = None, 30.0, 0, 0.0
        while True:
            with self.lock:
                source, self.pending = self.pending, None
            if source is not None:
                if cap is not None:
                    cap.release()
                cap, mode, msg = self._open(source, tracker)
                if cap is not None and mode == "file":
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    fps = fps if 1 <= fps <= 240 else 30.0
                    frame_i, t0 = 0, time.monotonic()
                with self.lock:
                    self.mode, self.message = mode, msg
                    if cap is None:
                        self.jpeg = placeholder_jpeg("Start the camera or play a video")
                        self.frame_no += 1

            if cap is None:
                time.sleep(0.05)
                continue

            ok, frame = cap.read()
            if not ok:
                if self.mode == "file":
                    cap.release()
                    cap = None
                    with self.lock:
                        self.mode, self.message = "idle", "Video finished"
                        self.predictor.reset()
                else:
                    time.sleep(0.01)
                continue

            if self.mode == "camera":
                t, ts_ms = time.monotonic(), None
            else:
                t = frame_i / fps
                ts_ms = int(t * 1000)
                frame_i += 1

            # Hand landmarks are reported in image-relative coordinates, so
            # resizing without changing the aspect ratio keeps the feature
            # layout the same while giving MediaPipe and JPEG encoding fewer
            # pixels to process. This helps older or integrated-graphics laptops.
            h, w = frame.shape[:2]
            if w > STREAM_WIDTH:
                frame = cv2.resize(
                    frame,
                    (STREAM_WIDTH, max(1, int(h * STREAM_WIDTH / w))),
                    interpolation=cv2.INTER_AREA,
                )

            hands = tracker.process(frame, ts_ms)
            word = self.predictor.update(t, frame_features(hands), bool(hands))

            draw_hands(frame, hands)
            if self.mode == "camera":
                frame = cv2.flip(frame, 1)           # mirror like a selfie, display only
            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()

            with self.lock:
                self.jpeg = jpeg
                self.frame_no += 1
                if word:
                    self.words.append({"id": self.next_id, "text": word, "t": time.time()})
                    self.next_id += 1

            if self.mode == "file":   # play at normal speed (slower if the laptop can't keep up)
                delay = t0 + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)


# ------------------------------------------------------------------ web app
def load_model():
    model_path = os.path.join(HERE, "sign_model.keras")
    labels_path = os.path.join(HERE, "labels.json")
    metadata_path = os.path.join(HERE, "model_metadata.json")
    if not (os.path.exists(model_path) and os.path.exists(labels_path)):
        raise RuntimeError("Model files are missing. Train in train_colab.ipynb and put sign_model.keras and labels.json next to app.py.")
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        with open(labels_path, encoding="utf-8") as f:
            labels = json.load(f)
    except Exception as exc:
        raise RuntimeError(f"Could not load the model. Check the TensorFlow version used in Colab and install that version on this laptop. Details: {exc}") from exc
    if not isinstance(labels, list) or len(labels) < 2 or any(not isinstance(label, str) for label in labels):
        raise RuntimeError("labels.json must be a JSON list of at least two sign names in model output order.")
    if len(set(labels)) != len(labels):
        raise RuntimeError("labels.json contains duplicate sign names.")
    if tuple(model.input_shape[1:]) != (SEQ_LEN, 132) or model.output_shape[-1] != len(labels):
        raise RuntimeError(f"Incompatible model: expected input (batch, {SEQ_LEN}, 132) and {len(labels)} outputs; got {model.input_shape} and {model.output_shape}.")
    model(np.zeros((1, SEQ_LEN, 132), np.float32), training=False)  # warm-up
    metadata = {}
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"model_metadata.json is not valid JSON: {exc}") from exc
        if metadata.get("sequence_length", SEQ_LEN) != SEQ_LEN or metadata.get("features_per_frame", 132) != 132:
            raise RuntimeError("model_metadata.json describes incompatible preprocessing; retrain with the current 30×132 feature pipeline.")
        if metadata.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION:
            raise RuntimeError("model_metadata.json uses a different feature version; re-extract videos and retrain before running the app.")
        if metadata.get("vocabulary", labels) != labels:
            raise RuntimeError("model_metadata.json vocabulary does not match labels.json model output order.")
    return model, labels, metadata.get("temperature", 1.0)


app = Flask(__name__)
MODEL, LABELS, ENGINE, TEMPERATURE = None, [], None, 1.0


@app.route("/")
def index():
    signs = [l for l in LABELS if not l.startswith("_")]
    return render_template("index.html", signs=signs)


def available_demos():
    """List licensed, local video clips whose glosses are model outputs."""
    if not os.path.isdir(DEMO_DIR):
        return []
    demos = []
    for name in sorted(os.listdir(DEMO_DIR)):
        path = os.path.join(DEMO_DIR, name)
        sign = os.path.splitext(name)[0]
        if (os.path.isfile(path) and os.path.splitext(name)[1].lower() in VIDEO_EXTENSIONS
                and sign in LABELS and not sign.startswith("_")):
            demos.append({"filename": name, "sign": sign})
    return demos


@app.route("/stream")
def stream():
    def frames():
        last = -1
        while True:
            with ENGINE.lock:
                no, jpeg = ENGINE.frame_no, ENGINE.jpeg
            if no != last:
                last = no
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.02)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/camera")
def start_camera():
    ENGINE.request(("camera",))
    return jsonify(ok=True)


@app.post("/api/video")
def play_video():
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(ok=False, error="Choose a video file first."), 400
    path = os.path.join(UPLOAD_DIR, secure_filename(f.filename) or "demo.mp4")
    f.save(path)
    ENGINE.request(("file", path))
    return jsonify(ok=True)


@app.get("/api/demos")
def list_demos():
    return jsonify(demos=available_demos())


@app.post("/api/demo")
def play_demo():
    payload = request.get_json(silent=True) or {}
    filename = payload.get("filename", "")
    if not isinstance(filename, str) or not filename:
        return jsonify(ok=False, error="That demonstration clip is not available."), 404
    path = os.path.realpath(os.path.join(DEMO_DIR, filename))
    demo_root = os.path.realpath(DEMO_DIR) + os.sep
    if (os.path.basename(filename) != filename or not path.startswith(demo_root) or not os.path.isfile(path)
            or filename not in {item["filename"] for item in available_demos()}):
        return jsonify(ok=False, error="That demonstration clip is not available."), 404
    ENGINE.request(("file", path))
    return jsonify(ok=True)


@app.get("/api/demo-video/<path:filename>")
def demo_video(filename):
    """Serve an approved demo clip so the browser can play its audio track."""
    path = os.path.realpath(os.path.join(DEMO_DIR, filename))
    demo_root = os.path.realpath(DEMO_DIR) + os.sep
    if (os.path.basename(filename) != filename or not path.startswith(demo_root) or not os.path.isfile(path)
            or filename not in {item["filename"] for item in available_demos()}):
        return jsonify(ok=False, error="That demonstration clip is not available."), 404
    return send_file(path, conditional=True)


@app.post("/api/stop")
def stop():
    ENGINE.request(("stop",))
    return jsonify(ok=True)


@app.post("/api/clear")
def clear():
    ENGINE.clear_words()
    return jsonify(ok=True)


@app.get("/api/state")
def state():
    return jsonify(ENGINE.state(int(request.args.get("since", 0))))


if __name__ == "__main__":
    try:
        MODEL, LABELS, TEMPERATURE = load_model()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    ENGINE = Engine(SignPredictor(MODEL, LABELS, TEMPERATURE))
    print("Open http://127.0.0.1:5000 in Chrome or Edge")
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)
