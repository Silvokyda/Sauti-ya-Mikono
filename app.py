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
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

from features import (CLIP_SECONDS, IDLE_LABEL, SEQ_LEN, HandTracker, draw_hands,
                      frame_features, resample_sequence)

HERE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(HERE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ------------------------------------------------------------------ tuning
CONFIDENCE = 0.80     # model must be at least this sure
STABLE_HITS = 3       # ...this many predictions in a row before a word is accepted
PREDICT_EVERY = 0.15  # seconds between predictions
CAMERA_INDEX = 0
STREAM_WIDTH = 960


class SignPredictor:
    """Keeps the last ~2 s of hand features and turns them into words."""

    def __init__(self, model, labels):
        self.model = model
        self.labels = labels
        self.reset()

    def reset(self):
        self.buf = collections.deque()
        self.history = collections.deque(maxlen=STABLE_HITS)
        self.last_pred_t = -1e9
        self.blocked = None          # word just spoken; must change before it can repeat
        self.top = (None, 0.0)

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
            self.top = (None, 0.0)
            return None

        times = [b[0] for b in self.buf]
        feats = np.stack([b[1] for b in self.buf])
        seq = resample_sequence(times, feats, t, CLIP_SECONDS, SEQ_LEN)
        probs = np.asarray(self.model(seq[None, ...], training=False))[0]
        i = int(np.argmax(probs))
        label, conf = self.labels[i], float(probs[i])
        self.top = (label, conf)

        confident = conf >= CONFIDENCE
        if confident and self.blocked is not None and label != self.blocked:
            self.blocked = None      # a different confident sign (or idle): last word is finished
        self.history.append(label if confident else None)
        if (len(self.history) == STABLE_HITS and all(h == label for h in self.history)
                and label != IDLE_LABEL and label != self.blocked):
            self.blocked = label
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
            label, conf = self.predictor.top
            return {
                "mode": self.mode,
                "message": self.message,
                "words": [w for w in self.words if w["id"] > since],
                "top": {"label": label, "conf": conf} if label else None,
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
        tracker = HandTracker()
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

            hands = tracker.process(frame, ts_ms)
            word = self.predictor.update(t, frame_features(hands), bool(hands))

            draw_hands(frame, hands)
            if self.mode == "camera":
                frame = cv2.flip(frame, 1)           # mirror like a selfie, display only
            h, w = frame.shape[:2]
            if w > STREAM_WIDTH:
                frame = cv2.resize(frame, (STREAM_WIDTH, int(h * STREAM_WIDTH / w)))
            jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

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
    if not (os.path.exists(model_path) and os.path.exists(labels_path)):
        raise SystemExit("Put sign_model.keras and labels.json (from Colab) next to app.py first.")
    import tensorflow as tf
    model = tf.keras.models.load_model(model_path)
    with open(labels_path) as f:
        labels = json.load(f)
    model(np.zeros((1, SEQ_LEN, model.input_shape[-1]), np.float32), training=False)  # warm-up
    return model, labels


app = Flask(__name__)
MODEL, LABELS = load_model()
ENGINE = Engine(SignPredictor(MODEL, LABELS))


@app.route("/")
def index():
    signs = [l for l in LABELS if l != IDLE_LABEL]
    return render_template("index.html", signs=signs)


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
    print("Open http://127.0.0.1:5000 in Chrome or Edge")
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)
