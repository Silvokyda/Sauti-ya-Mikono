# AGENTS.md: guide for coding agents working on this repo

## What this is

"Sauti ya Mikono" is a high-school project for the **Kenya Science Congress**: it recognises
**Kenyan Sign Language (KSL)** signs from a webcam or a pre-recorded video, then shows the word
on a web page and speaks it aloud. The student is comfortable with Python. Code must stay
**readable and well commented**, because the student has to explain every part to judges.

## Pipeline

```
collect.py  -> data/videos/<sign>/<signer>_<stamp>_<n>.mp4   (2-second clips, laptop webcam)
extract.py  -> dataset.npz  (X: [N, 30, 132], y, signers, files, labels)
train_colab.ipynb (Google Colab) -> sign_model.keras + labels.json
app.py + templates/index.html -> Flask app at http://127.0.0.1:5000 (live camera or uploaded video)
```

| File | Role |
|---|---|
| `features.py` | Single source of truth for hand tracking and features. Imported by everything else. |
| `collect.py` | OpenCV webcam recorder. Saves unmirrored frames; fps = frames / CLIP_SECONDS so durations are exact. |
| `extract.py` | Runs MediaPipe over every clip, resamples each to 30 frames, writes `dataset.npz`. |
| `train_colab.ipynb` | Keras LSTM training, augmentation, evaluation charts, two experiments (data size; LSTM vs Random Forest). |
| `app.py` | Flask server. Background `Engine` thread reads frames, tracks hands, runs `SignPredictor`, serves MJPEG at `/stream`. |
| `templates/index.html` | Single-page UI. Polls `/api/state` every 250 ms, speaks new words with the browser's `speechSynthesis`. |

API routes: `GET /`, `GET /stream`, `POST /api/camera`, `POST /api/video` (multipart field `video`),
`POST /api/stop`, `POST /api/clear`, `GET /api/state?since=<word id>`.

## Invariants: do not break these

1. **Training and inference must compute features identically.** All feature code lives in
   `features.py`. Any change to it (feature layout, normalisation, SEQ_LEN, CLIP_SECONDS) means
   re-running `extract.py` and retraining. Never duplicate feature logic elsewhere.
2. **Feature layout (132 per frame)** = 2 hand slots x 66: 63 wrist-relative, size-normalised
   x,y,z values + wrist x,y in image coordinates + 1 "hand present" flag. Slot 0 = MediaPipe label
   "Left", slot 1 = "Right". Missing hand = zeros.
3. **Never mirror frames before hand tracking.** Mirroring is for display only (after drawing).
   Handedness labels depend on this.
4. **Time-based resampling.** Samples are 30 frames evenly spaced over CLIP_SECONDS (2.0 s),
   chosen by timestamp, so frame rate doesn't matter. The live predictor uses the same
   `resample_sequence` over the last 2 s of its buffer. Video files use media time
   (frame_index / fps); the camera uses `time.monotonic()`.
5. **Use the MediaPipe Tasks API** (`mediapipe.tasks.python.vision.HandLandmarker`, VIDEO mode).
   `mp.solutions` was removed in current MediaPipe (0.10.33); do not reintroduce it.
   `detect_for_video` timestamps must strictly increase; `HandTracker.process` enforces this, and
   `reset()` must be called between separate videos.
6. **`_idle` is a reserved label** for "no sign". It is never displayed or spoken.
7. **`labels.json` order = model output order.** It comes from the notebook; don't re-sort it in the app.
8. **Offline at the venue.** No CDNs, web fonts or cloud APIs in the app. System fonts only
   (Bahnschrift / Segoe UI). Speech uses browser voices.
9. **Windows laptop, Python 3.11.** The camera opens with `cv2.CAP_DSHOW` on Windows. TensorFlow on
   the laptop must match the version Colab trained with (the notebook prints it).

## Word-emission logic (`SignPredictor` in app.py)

Predict every 0.15 s once 1.8 s of history exists. A word is emitted when the same non-idle label
is predicted with confidence >= 0.80 three times in a row. After emitting, that word is "blocked"
until a different confident label appears or hands leave the frame for 0.5 s, so holding a sign
speaks it once. Tunables are constants at the top of `app.py`.

## Status

Tested in a Linux sandbox:
- Notebook runs end to end on synthetic data (TF 2.22): training, charts, saving, both experiments.
- Flask app with a mocked hand tracker: page renders, video upload, MJPEG stream, state polling.
- `SignPredictor` emits each word once, and repeats it after a different sign.
- Feature helpers (shapes, slot assignment, resampling).

Not yet tested:
- Real MediaPipe tracking (the hand model couldn't be downloaded in the sandbox).
- Real webcam on Windows, the `collect.py` window, real recorded data, real accuracy.

## How to run

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow==<version printed by Colab>
python collect.py --sign hello --signer amina --count 40   # repeat per sign, include --sign _idle
python extract.py
# train in Colab, copy sign_model.keras + labels.json here
python app.py
```

The first run downloads `hand_landmarker.task` (~8 MB) next to `features.py`.

## Suggested next tasks (in priority order)

1. Smoke-test the real pipeline on Windows: record 5 clips each of 2 signs + `_idle`, extract, train, run the app. Fix whatever breaks.
2. Add a `tests/` folder with pytest tests for `features.py` and `SignPredictor` (mock the model and tracker; no webcam or network needed).
3. Add an optional live landmark overlay to `collect.py` so the signer can see tracking works while recording.
4. Add a test-mode script that logs predictions per attempt, for the live lighting/distance experiments in the report.
5. Optional Kiswahili output: a `translations.json` mapping labels to Kiswahili, with a UI toggle.
6. Optional: add face/pose landmarks (MediaPipe PoseLandmarker / FaceLandmarker). This changes the feature layout, so it needs re-extraction and retraining (see invariant 1).

## Conventions

- Keep the file structure flat and simple; no frameworks beyond Flask, OpenCV, MediaPipe, NumPy and TensorFlow.
- Comment the "why" in plain English a secondary-school student can follow.
- Don't commit `data/`, `uploads/`, `venv/`, `dataset.npz`, `hand_landmarker.task` or model files.
- UI copy: sentence case, plain verbs, no all-caps labels.
