"""
features.py - shared hand-landmark code.

Every other script (collect, extract, app) imports from here, so the features
the model is TRAINED on are computed exactly the same way as the features it
SEES live. If you change anything here, re-run extract.py and retrain.

Uses the MediaPipe Tasks API (HandLandmarker). Note: newer MediaPipe versions
no longer include the old `mp.solutions.hands` API that many YouTube tutorials
use, so code from those tutorials will fail with "no attribute 'solutions'".
"""
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------- settings
SEQ_LEN = 30            # frames per sample the model sees
CLIP_SECONDS = 2.0      # length of one sign recording (and of the live window)
FEATS_PER_HAND = 66     # 21 points x 3 (shape) + wrist x,y (position) + 1 (hand present)
NUM_FEATURES = FEATS_PER_HAND * 2
FEATURE_VERSION = "hands-132-v2"  # bump when feature order or normalisation changes
IDLE_LABEL = "_idle"    # folder name for "no sign / resting hands" clips

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]


def ensure_model():
    """Download the MediaPipe hand model once (about 8 MB)."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe hand model ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


class HandTracker:
    """Wraps MediaPipe HandLandmarker in VIDEO mode (uses tracking between frames)."""

    def __init__(self, num_hands=2, min_conf=0.5):
        self.num_hands = num_hands
        self.min_conf = min_conf
        self._lm = None
        self.reset()

    def reset(self):
        """Start fresh - call this between separate videos."""
        if self._lm is not None:
            self._lm.close()
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_conf,
            min_hand_presence_confidence=self.min_conf,
            min_tracking_confidence=self.min_conf,
        )
        self._lm = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr, ts_ms=None):
        """Return a list of (handedness_label, points[21,3]) for one BGR frame.

        ts_ms: frame time in milliseconds (use the video's time for files).
        Leave as None for a live camera. Timestamps must always increase.
        """
        if ts_ms is None:
            ts_ms = int(time.monotonic() * 1000)
        ts_ms = max(int(ts_ms), self._last_ts + 1)
        self._last_ts = ts_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._lm.detect_for_video(image, ts_ms)

        hands = []
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
            hands.append((handedness[0].category_name, pts))
        return hands

    def close(self):
        if self._lm is not None:
            self._lm.close()
            self._lm = None


def hand_vector(pts):
    """66 numbers for one hand: normalised shape + where the wrist is + a 'present' flag.

    Shape is made relative to the wrist and scaled by hand size, so it does not
    matter how far you stand from the camera. The wrist x,y is kept so the model
    still knows roughly WHERE the hand is (many KSL signs depend on location).
    """
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return np.zeros(FEATS_PER_HAND, dtype=np.float32)
    wrist = pts[0].copy()
    rel = pts - wrist
    scale = float(np.max(np.linalg.norm(rel[:, :2], axis=1)))
    if scale < 1e-6:
        scale = 1e-6
    rel = rel / scale
    return np.concatenate([rel.flatten(), wrist[:2], [1.0]]).astype(np.float32)


def frame_features(hands):
    """Turn the hands found in one frame into a fixed-length vector (NUM_FEATURES).

    Slot 0 = hand labelled 'Left', slot 1 = 'Right'. MediaPipe's labels assume a
    mirrored selfie image; we never mirror frames before processing, so labels
    may look swapped - that's fine because training and live use agree.
    A missing hand is all zeros.
    """
    feat = np.zeros(NUM_FEATURES, dtype=np.float32)
    used = [False, False]
    for label, pts in hands:
        slot = 0 if label == "Left" else 1
        if used[slot]:
            slot = 1 - slot
        if used[slot]:
            continue
        used[slot] = True
        feat[slot * FEATS_PER_HAND:(slot + 1) * FEATS_PER_HAND] = hand_vector(pts)
    return feat


def resample_sequence(times, feats, t_end, window, seq_len=SEQ_LEN):
    """Pick seq_len evenly spaced frames covering [t_end - window, t_end].

    This makes the model independent of frame rate: a 15 fps laptop camera and
    a 30 fps phone video both become exactly seq_len frames per sign.
    """
    times = np.asarray(times, dtype=np.float64)
    feats = np.asarray(feats, dtype=np.float32)
    if len(times) == 0 or len(feats) == 0:
        raise ValueError("Cannot resample an empty sequence")
    if len(times) != len(feats):
        raise ValueError("Frame timestamps and features must have the same length")
    if window <= 0 or seq_len < 1:
        raise ValueError("window and seq_len must be positive")
    targets = np.linspace(t_end - window, t_end, seq_len)
    idx = np.searchsorted(times, targets)
    idx = np.clip(idx, 0, len(times) - 1)
    prev = np.clip(idx - 1, 0, len(times) - 1)
    use_prev = np.abs(times[prev] - targets) < np.abs(times[idx] - targets)
    idx = np.where(use_prev, prev, idx)
    return feats[idx]


def resample_video_sequence(times, feats, seq_len=SEQ_LEN):
    """Resample one whole isolated video evenly, regardless of its FPS or length.

    External datasets often have clips that are shorter or longer than the
    project's two-second live window. Mapping the clip's full media-time span
    to the same 30 steps preserves the complete sign movement and makes frame
    rate/resolution irrelevant. Frame-level features still come from
    ``frame_features`` above, the same function used by live inference.
    """
    times = np.asarray(times, dtype=np.float64)
    feats = np.asarray(feats, dtype=np.float32)
    if len(times) == 0 or len(feats) == 0:
        raise ValueError("Cannot resample an empty video")
    if len(times) != len(feats):
        raise ValueError("Frame timestamps and features must have the same length")
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    start, end = float(times[0]), float(times[-1])
    return resample_sequence(times, feats, end, max(end - start, 1e-9), seq_len)


def draw_hands(frame, hands, color=(108, 123, 15), joint=(61, 179, 242)):
    """Draw the tracked skeleton on a BGR frame (in place)."""
    h, w = frame.shape[:2]
    thickness = max(2, w // 320)
    for _, pts in hands:
        xy = [(int(p[0] * w), int(p[1] * h)) for p in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, xy[a], xy[b], color, thickness, cv2.LINE_AA)
        for p in xy:
            cv2.circle(frame, p, thickness + 2, joint, -1, cv2.LINE_AA)
    return frame
