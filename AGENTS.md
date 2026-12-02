# AGENTS.md: guide for coding agents working on this repo

## What this is

"Sauti ya Mikono" is a high-school project for the **Kenya Science Congress**: it recognises
**Kenyan Sign Language (KSL)** signs from a webcam or a pre-recorded video, then shows the word
on a web page and speaks it aloud. The student is comfortable with Python. Code must stay
**readable and well commented**, because the student has to explain every part to judges.

## Pipeline

```
collect.py  -> data/videos/<sign>/<signer>_<stamp>_<n>.mp4   (2-second clips, laptop webcam)
import_dataset.py -> data/imported/videos + manifest.csv + summary.json (copied external videos)
extract.py  -> dataset.npz  (X: [N, 30, 132], y, signers, files, splits, labels)
train_colab.ipynb (Colab or Kaggle) -> sign_model.keras + labels.json + model_metadata.json
train_kaggle.py -> imports/extracts a balanced subset in Kaggle's cloud storage and runs the notebook
app.py + templates/index.html -> Flask app at http://127.0.0.1:5000 (live camera or uploaded video)
```

| File | Role |
|---|---|
| `features.py` | Single source of truth for hand tracking and features. Imported by everything else. |
| `collect.py` | OpenCV webcam recorder. Saves unmirrored frames; fps = frames / CLIP_SECONDS so durations are exact. |
| `import_dataset.py` | Inspects a downloaded dataset, selects classes, checks decode failures and exact duplicates, stages copies, and records source/signer/split provenance. |
| `extract.py` | Runs MediaPipe over videos, reuses per-file cached 30-frame features, writes `dataset.npz` with labels, signers and split metadata. |
| `train_colab.ipynb` | Reproducible Keras LSTM training, signer/split leakage audit, class balance, augmentation, early stopping, metrics and Random Forest comparison. |
| `train_kaggle.py` | Kaggle notebook runner that uses the attached eKitabu dataset without downloading the full archive to the laptop. |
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
4. **Time-based resampling.** Live inference samples 30 frames over the most recent 2 seconds.
   Imported isolated clips are time-normalised over their full media-time duration to handle
   varied FPS and duration. Both use the same frame feature layout and shared resampling helpers.
   Video files prefer media timestamps (frame_index / fps fallback); the camera uses
   `time.monotonic()`.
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
is predicted at confidence >= 0.80 and a top-two probability margin >= 0.15 three times in a row.
After emitting, that word is blocked until another confident label, hands leave for 0.5 s, or an
uncertain transition lasts 0.6 s. This permits a deliberate repeat after a transition while a
held sign speaks once. Thresholds are demo defaults, not a substitute for local validation or
representative `_idle` examples. Diagnostics include candidate, confidence, margin, hands and
inference latency.

## Status

Automated tests use synthetic features and a mocked model for feature shape/normalisation,
resampling, importer provenance/duplicates, cache reuse, prediction confidence/repeats, and Flask
routes. They do not prove accuracy on real KSL videos.

The signed-in Kaggle page lists 2,237 videos, 30 glosses, official train/validation/test CSV splits and a 14.67 GB archive. Kaggle's page lists CC BY-NC 4.0 while the archive README says CC0-1.0; treat this as unresolved and follow the more restrictive Kaggle page terms. A real Kaggle extraction/training run is in progress; do not describe its metrics as established until the run completes and artifacts are checked locally.

Still requiring separate validation:
- Accuracy and rejection on a genuinely held-out signer cohort and held-out glosses, as reported by the finished Kaggle run.
- Physical Windows webcam under venue lighting; cloud video tests do not establish hardware behavior.
- Representative `_idle` clips: eKitabu has no idle class, so collect ordinary movements/resting hands locally before claiming idle rejection.

## How to run

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow==<version printed by Colab>
python collect.py --sign hello --signer amina --count 40   # repeat per sign, include --sign _idle
python import_dataset.py --source data/downloads --out data/imported --max-signs 10
python extract.py --data data/imported/videos --manifest data/imported/manifest.csv
# train in Colab, copy sign_model.keras + labels.json here
python app.py
```

Automated tests (including notebook split logic) use the optional test requirements:

```
pip install -r requirements-test.txt
python -m pytest -q
```

The first run downloads `hand_landmarker.task` (~8 MB) next to `features.py`.

## External dataset and research models

The primary external resource is the eKitabu KSL video dataset on Kaggle. It was inspected while
signed in: version 2 lists 2,237 clips, 30 gloss folders, `splits_info.csv` and a 14.67 GB archive.
The archive was attached directly to a private Kaggle notebook, avoiding a local full download.
The importer found counts that differ substantially by gloss; the current training runner selects
eight supported candidate glosses, maps three other genuine glosses to `_unknown`, and reserves
two glosses for open-set rejection checks. See README.md for the exact observed counts, final
training metrics, Kaggle steps and license conflict after the run completes. Zenodo record
14974973 has restricted files and remains optional.

The listed AfriSign checkpoint is a custom PyTorch Transformer for 64×225 landmarks and four
glosses; the multimodal repository contains large PyTorch RGB/pose models; neither is compatible
with the 30×132 Keras app baseline. The Ibrahim Shedoh repository documents a 30×1662 Holistic
LSTM using the older `mp.solutions` API. These are references only; no checkpoint is bundled or
represented as trained by this project.

## Suggested next tasks (in priority order)

1. Complete the active Kaggle extraction and training run; download and verify model artifacts and held-out clips.
2. Run the trained model on real held-out clips through Flask, then validate the physical webcam separately.
3. Record representative `_idle` videos from several signers and retrain before claiming idle rejection.
4. Add automated coverage for MediaPipe decode failures and imported-dataset official split edge cases.
5. Add an optional live landmark overlay to `collect.py` so the signer can see tracking works while recording.
6. Add a test-mode script that logs predictions per attempt, for the live lighting/distance experiments in the report.
7. Optional Kiswahili output: a `translations.json` mapping labels to Kiswahili, with a UI toggle.
8. Optional: add face/pose landmarks (MediaPipe PoseLandmarker / FaceLandmarker). This changes the feature layout, so it needs re-extraction and retraining (see invariant 1).

## Conventions

- Keep the file structure flat and simple; no frameworks beyond Flask, OpenCV, MediaPipe, NumPy and TensorFlow.
- Comment the "why" in plain English a secondary-school student can follow.
- Don't commit `data/`, `uploads/`, `venv/`, `dataset.npz`, `hand_landmarker.task`, Kaggle credentials or model files.
- UI copy: sentence case, plain verbs, no all-caps labels.
