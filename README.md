# Sauti ya Mikono: Kenyan Sign Language to speech

Sauti ya Mikono is research by **Silvanus Owino** on offline-first recognition of isolated Kenyan Sign Language (KSL) signs from a webcam or video. MediaPipe tracks the hands, a Keras LSTM classifies the movement, and the local web page displays and speaks a stable prediction.

See [FINDINGS.md](FINDINGS.md) for a concise report of the first real-data results and their limits.

```text
webcam / video → MediaPipe Hands → 30 × 132 features → Keras LSTM → word → screen + browser voice
```

## What runs where

| File | Purpose |
|---|---|
| `features.py` | Shared MediaPipe Tasks tracking, hand normalisation and resampling. Training and live inference use its frame features. |
| `collect.py` | Records local two-second clips, including `_idle` negative examples. |
| `import_dataset.py` | Inspects a downloaded dataset, selects signs, checks videos and exact duplicates, and copies a subset into a simple layout with a provenance manifest. |
| `extract.py` | Creates `dataset.npz` from local or imported videos; cached per-video sequences avoid repeat tracking. |
| `train_colab.ipynb` | Reproducible Keras LSTM training and Random Forest comparison, signer/split audits, class metrics and export. |
| `app.py`, `templates/index.html` | Local Flask app for live camera and uploaded video, transcription, confidence display and browser speech. |
| `tests/` | Offline automated checks with synthetic frames/video bytes and a mocked prediction model. |

The baseline frame has 132 numbers: 66 for each hand, with wrist-relative, hand-size-normalised x/y/z landmarks, wrist image x/y, and a presence flag. Left and right slots follow MediaPipe handedness labels. Missing hands are zero-filled. Whole imported clips are evenly sampled over their media-time duration into 30 frames, regardless of FPS; live inference samples the most recent two seconds into the same feature representation.

## 1. Install on Windows

Use 64-bit Python 3.11. In PowerShell in this folder:

```powershell
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The MediaPipe hand model is downloaded once beside `features.py` when the tracker first starts. Complete that first setup while internet is available. The first setup also needs a TensorFlow version that matches the version printed by the Colab notebook; install it after training, for example `pip install tensorflow==<notebook-version>`.

## 2. Download and import the eKitabu videos

The primary resource is the [eKitabu Kenyan Sign Language Videos dataset on Kaggle](https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos). Kaggle may require a signed-in account and API token. Install Kaggle's CLI and configure its credentials using Kaggle's instructions. The importer does not download files or substitute generated data.

```powershell
pip install kaggle
kaggle datasets download -d ekitabu/kenyan-sign-language-videos -p data/downloads --unzip
python import_dataset.py --source data/downloads --out data/imported --min-per-sign 20 --max-signs 10 `
  --dataset-name "eKitabu Kenyan Sign Language Videos" `
  --source-url "https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos" `
  --license-note "Kaggle page not anonymously readable; independent inventory reports CC0-1.0; verify current terms"
```

The importer examines the downloaded folders and CSV files, reads class/sign, signer, and split metadata when present, and prints the real count for each sign. By default it selects up to 10 signs with at least 20 videos, ranked by sample count. Review `data/imported/summary.json` and `manifest.csv` to see which actual signs qualified, the preserved signer and split values, duplicates, and any unreadable videos. To choose a vocabulary after reviewing the counts, use `--signs Agreement Hello ...` with the actual class names reported by the importer. Do not rename or edit the source download; imported videos are copies.

The signed-in Kaggle dataset page lists version 2, 2,237 videos in 30 gloss folders, official `splits_info.csv` partitions (1,487 train, 300 validation, 450 test), and a 14.67 GB download. The archive was processed in a private Kaggle notebook, so it did not need to fit on the Windows laptop. Kaggle lists CC BY-NC 4.0, while the bundled README says CC0-1.0; this conflict is unresolved. Follow the more restrictive Kaggle page terms, preserve attribution, and do not redistribute clips commercially. [Dataset page](https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos) · [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/).

If manual downloading is required, download and unzip the Kaggle archive into `data/downloads`, then run the same `import_dataset.py --source data/downloads` command. The importer retains official split, signer and source metadata in its manifest. The restricted [Zenodo KSL word-based pose dataset](https://zenodo.org/records/14974973) is optional and is not required by this workflow.

### Train in Kaggle without storing the archive locally

The repository includes `train_kaggle.py`, a small runner that assumes the eKitabu dataset is attached as a Kaggle notebook input. The notebook clones this repository, imports only the selected classes into Kaggle working storage, runs the same `extract.py` and `features.py`, then runs `train_colab.ipynb`. The source archive remains read-only under `/kaggle/input`; local laptop disk is used only for the final model, metadata and a few attributed demonstration clips.

1. Sign in to Kaggle, open the eKitabu dataset page and choose **New Notebook** so the dataset is attached as an input. Enable notebook Internet for cloning the project and downloading MediaPipe's hand task file.
2. Run these notebook cells (the second cell starts extraction and training):

   ```python
   !git clone https://github.com/Silvokyda/Sauti-ya-Mikono.git /kaggle/working/Sauti-ya-Mikono
   %run /kaggle/working/Sauti-ya-Mikono/train_kaggle.py
   ```

   If Kaggle's runtime is reset, repeat both cells; the script uses a temporary feature cache while the session remains alive.
3. In Kaggle's Output pane, download `ksl_model_bundle.zip`. Expand it in the project folder. It contains the model artifacts, attribution and demo clips. Do not download the full raw dataset to the laptop.

#### Genuine eKitabu run (2 December 2026)

The Kaggle run processed 366 selected clips with MediaPipe: Apple 25, Colour 30, Friend 30, Gift 25, Market 30, Monday 26, Teach 25, Ugali 60, training negatives from Picture 25 / Tomatoes 30 / Sweater 30, and class-held-out `No_9` 15 / `No_17` 15. There were 15 known signer IDs across the selected pool. The target signs were split by signer into 187 training, 87 validation and 62 test examples; the 30 held-out gloss clips were evaluated separately. Official partitions were not retained for the supervised split because three selected signs had no official training examples. No signer crossed the train/validation/test split.

All 366 videos decoded. Extracted features had shape `(366, 30, 132)`, zero non-finite values, zero invalid presence flags, zero wrist-origin errors and no all-missing-hand samples. Mean hand-present frame fraction was 0.724 (minimum 0.211). Per-sign means: Apple 0.601, Colour 0.710, Friend 0.729, Gift 0.641, Market 0.735, Monday 0.663, Teach 0.687, Ugali 0.870. These tracking checks show extractability, not sign recognition quality.

The Keras LSTM did **not** pass a useful-recognition bar: held-out accuracy 27.4%, macro F1 0.209 (9 labels including `_unknown`). Per-class F1: Apple 0.000, Colour 0.276, Friend 0.909, Gift 0.000, Market 0.000, Monday 0.000, Teach 0.421, Ugali 0.276, `_unknown` 0.000. Its confidence threshold coverage was 0% at 0.60 and above. The separate Random Forest benchmark scored 58.1% accuracy and 0.526 macro F1 on the same held-out split; that is still not strong enough to call reliable and was not exported as the app model. On the 30 class-held-out No_9/No_17 clips, the LSTM rejected 0% (false acceptance 100%). The external dataset contains no `_idle` recordings, so idle rejection is unmeasured.

The exported LSTM is 1,102,447 bytes (1.051 MiB). Warm model-only Kaggle CPU inference on one `(30,132)` sequence averaged 308.0 ms (median 305.1 ms, p95 332.2 ms); this excludes video decode, MediaPipe and Flask overhead and is too slow for the current 150 ms polling cadence. The downloaded bundle now supplies eight attributed held-out demo clips in `data/demo_clips/`. The local files decode as 1080p, 25 fps MOV videos.

The actual `app.py` model loader, `SignPredictor`, and Flask `POST /api/demo` route were smoke-tested in Kaggle with each of these eight genuine held-out clips. All eight requests completed with HTTP 200 in 7.3–12.4 seconds. The strongest per-clip diagnostics were correct for only 3/8 clips, confidence ranged from 0.320 to 0.422, and no word was emitted (the app's speech gate is 0.80). This is an end-to-end cloud smoke test, not a new accuracy estimate; it agrees with the poor held-out evaluation. On 4 December 2026, a local Windows run loaded an Apple demo clip and displayed hand landmarks; its candidate was Apple at 16% confidence with a 1% gap and was correctly marked uncertain. This single observation confirms that the model-backed app ran locally, but it is not an accuracy estimate or a physical-webcam/venue test.

| Held-out clip gloss | Strongest model candidate | Confidence |
|---|---|---:|
| Apple | Colour | 0.350 |
| Colour | Colour | 0.391 |
| Friend | Friend | 0.419 |
| Gift | Teach | 0.320 |
| Market | Ugali | 0.359 |
| Monday | Colour | 0.387 |
| Teach | Ugali | 0.403 |
| Ugali | Ugali | 0.422 |

These results are a failed baseline, not evidence of a reliable translator. Collect additional genuine examples across more signers, add representative idle and unsupported-sign clips, and improve the model before public demonstration. Do not lower the confidence threshold to force speech.

## 3. Extract features

```powershell
python extract.py --data data/imported/videos --manifest data/imported/manifest.csv --out dataset.npz
```

For rejection examples, also record local `_idle` clips of resting hands and ordinary movements. Three or more local signers let the extractor keep idle signers separate across train, validation and test; with fewer, it keeps their clips in training only:

```powershell
python collect.py --sign _idle --signer amina --count 20
# Repeat with at least two other consenting signers, then:
python extract.py --data data/imported/videos --manifest data/imported/manifest.csv --idle-data data/videos/_idle --out dataset.npz
```

The first pass tracks each video and writes compressed sequences to `data/.feature_cache`. Repeated extraction reuses them unless the video size, modification time or feature version changes. The extractor reports progress per video and sign, skips unreadable or near-empty tracking results, and prints per-sign totals. To extract your own recordings instead, use `python extract.py --data data/videos --out dataset.npz`.

The video decoder accepts MP4, AVI, MOV, MKV, WebM, MPEG and MPG, uses media timestamps where available and falls back to frame index/FPS. It preserves the original dimensions for MediaPipe. Clips of varied length are time-normalised across the whole isolated sign; check that each source file contains one labelled sign rather than a long lesson or sentence.

## 4. Train in Colab

Open `train_colab.ipynb` in Google Colab, upload `dataset.npz` if prompted, and run all cells. The notebook:

- uses clean official train/validation/test splits when supplied;
- otherwise creates signer-group splits when there are enough known signer IDs and asserts no known signer overlaps;
- reports and warns when it must fall back to a stratified clip split;
- balances classes, augments training samples only, uses early stopping and checkpoints;
- reports per-class precision, recall and F1, macro F1, confusion matrix, training curves, and confidence-threshold coverage;
- compares the temporal LSTM with a shape-only Random Forest.

The notebook saves `sign_model.keras`, `labels.json`, `model_metadata.json`, `training_curves.png`, and `confusion_matrix.png`. The model metadata includes the feature contract, ordered vocabulary, TensorFlow version, source dataset, URL/license note, sample counts, signer IDs and held-out test metrics. The genuine eKitabu results above are poor; this exported LSTM must not be presented as validated recognition. The model bundle and demo clips are present in this checkout. The model-backed Flask app has run locally on Windows, but the physical webcam and venue lighting still need separate validation.

## 5. Start the offline demo

With the model bundle expanded beside `app.py`, install the pinned runtime dependencies (including TensorFlow 2.21.0, the version used by this run), then:

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 app.py
```

Open http://127.0.0.1:5000 in Chrome or Edge. Start the webcam or upload an isolated sign video. The UI shows the recognised vocabulary, transcription, candidate confidence, confidence margin, hand-frame count and inference latency. Speech uses the browser's installed English voice. After setup and model download, camera/video recognition and speech run locally without network access.

The app keeps the existing routes: `GET /`, `GET /stream`, `POST /api/camera`, `POST /api/video` (`video` multipart field), `POST /api/stop`, `POST /api/clear`, and `GET /api/state?since=<word id>`.

## 6. Tests

Install test dependencies and run:

```powershell
pip install -r requirements-test.txt
python -m pytest -q
```

The automated tests use synthetic feature arrays and a mocked classifier. The Kaggle run is a real archive/MediaPipe extraction and signer-held-out model evaluation. The eight bundled MOV files were opened and their first frames decoded with local OpenCV. The actual Flask model path was smoke-tested on Kaggle with all eight clips, and a local Windows Apple clip run confirmed that the model-backed app loads. Physical Windows webcam/venue validation remains unperformed.

## Pretrained model review

| Resource | What the published files describe | Decision |
|---|---|---|
| [AfriSign KSL baseline](https://huggingface.co/luciayen/afrisign-exp1-ksl-baseline) | Apache-2.0; custom PyTorch LandmarkTransformer, about 3.24M parameters, input `(batch,64,225)`, 4 glosses (father, hello, is, my). Its card describes 42 hand landmarks padded to 225 and reports 100% on a small 4-class task, explicitly cautioning against generalisation. The checkpoint is about 13 MB; no deployed inference provider or CPU timing is reported. | Useful research reference, but incompatible with this app's `(30,132)` Keras input and too few classes for the chosen demo. Not added to runtime. |
| [KSL word-video multimodal experiments](https://huggingface.co/luciayen/ksl-word-video-multimodal) | CC BY-NC-SA 4.0; six PyTorch video/pose models and checkpoints, repository about 712 MB, 30 classes. E3 is described as a 2-layer BiLSTM over 64×225 landmarks; RGB MViT V2 Small has about 34.3M parameters and pose TransSLR about 8.7M. Reported held-out top-1: 54% RGB MViT and 30% pose TransSLR, despite validation scores of 58% and 73.7%. The model card does not provide a full per-checkpoint runtime/landmark-order/normalisation contract, and its latency figures do not establish this Windows laptop's CPU speed. | Valuable comparison, but weights, input pipelines and license do not suit the small offline Keras app. No PyTorch dependency or adapter added. |
| [Ibrahim Shedoh KSL LSTM repository](https://github.com/ibrahim-shedo/kenya-sing-language-translator-using-LSTM-model-deep-learning-) | MIT-licensed repository; describes 30 signs and an LSTM input of 30×1662 MediaPipe Holistic values (hands, pose and face), stored as per-frame `.npy`; checkpoints are `.h5`. Its documented older `mp.solutions` pipeline differs from current MediaPipe Tasks and this project's 132-value hand representation. No reproducible held-out metrics, model size or CPU timing found in the repository README. | Source-code/architecture reference only. Its features and model cannot plug into this app without a new, consistent Holistic pipeline and re-training. |

External scores are reported by their authors and are not directly comparable: datasets, vocabulary, splits, input processing and hardware differ. The multimodal repository reports 30 classes and 1,487/300/450 train/test/validation samples, and its validation-to-test drop makes the test result more informative. Pretrained checkpoints are not described as trained by Sauti ya Mikono.

## Notes

- MediaPipe Tasks finds 21 points on each visible hand in every video frame.
- The model records hand shape relative to the wrist, scales it to hand size, and keeps wrist position because signing location can matter.
- Each isolated clip is resampled to 30 evenly spaced frames. The LSTM reads the ordered movement and estimates probabilities for the supported vocabulary.
- The application waits for several consistent, confident predictions before it displays and speaks a word. Examples of ordinary movement and unsupported signs are needed to measure rejection reliably.
- Signer-independent testing holds out people from training to check whether the model works for signers it has not seen.

## Known limits and troubleshooting

- It recognises isolated words from the selected vocabulary; it does not translate KSL grammar or continuous sentences.
- The first genuine-data LSTM baseline is not usable: its signer-held-out macro F1 is 0.209, confidence coverage is zero at 0.60+, and it falsely accepts all 30 tested held-out gloss clips. Do not describe this version as a reliable recognizer or use it to speak predictions publicly.
- The current 132 features cover hands only. Face, body position and non-manual markers are not model inputs. The eKitabu videos are useful external data but may have one or few signers, classroom framing and a domain shift from a laptop webcam.
- Confidence and top-two margin reduce ambiguous predictions, but are not a calibrated open-set detector. Collect varied `_idle` and unsupported-sign examples, inspect validation coverage, and tune thresholds before making accuracy claims.
- If an external video has no detectable hands, inspect resolution, lighting and framing. If codecs fail to open, transcode a copy to MP4; never overwrite the source archive.
- On Windows, close video-call apps if the camera is busy. Change `CAMERA_INDEX` in `app.py` for an external camera. Do not mirror frames before tracking; the app mirrors only the display.
- If the model cannot load, install the exact TensorFlow version printed in the notebook. The app checks for 30×132 input and matching output labels and reports incompatibility clearly.
- Keep downloaded videos, credentials, model files, cache and generated datasets out of Git. Check dataset license and participant privacy terms before showing or distributing clips.
