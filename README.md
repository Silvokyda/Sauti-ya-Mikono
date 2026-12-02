# Sauti ya Mikono: Kenyan Sign Language to speech

A webcam watches a signer, MediaPipe tracks 21 points on each hand, an LSTM model
recognises the sign from 2 seconds of movement, and a web page shows the word and speaks it.

```
webcam / video ──> MediaPipe hand tracking ──> 30 frames x 132 numbers ──> LSTM ──> word ──> screen + voice
```

## Files

| File | What it does | Where it runs |
|---|---|---|
| `features.py` | Hand tracking and feature code shared by everything else | laptop |
| `collect.py` | Records 2-second clips of each sign from the webcam | laptop |
| `extract.py` | Turns all clips into one small `dataset.npz` | laptop |
| `train_colab.ipynb` | Trains the model, makes charts for the report | Google Colab |
| `app.py` + `templates/index.html` | The demo web app (live camera or pre-recorded video) | laptop |

## 1. Set up the laptop (Windows)

Install **Python 3.11** from python.org (tick "Add python.exe to PATH"). Then in a terminal inside this folder:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow is installed later (step 4) so its version matches Colab's.
The first run of any script downloads MediaPipe's hand model (`hand_landmarker.task`, about 8 MB) once, so do that while you have internet.

## 2. Record the signs

Choose 8 to 10 signs with a KSL teacher or Deaf signer and agree on how each is performed.
Use folder-friendly names: `hello`, `thank_you`, `help`, `water`, `toilet`, `pain`, `yes`, `no`.

```
python collect.py --sign hello --signer amina --count 40
python collect.py --sign thank_you --signer amina --count 40
...
python collect.py --sign _idle --signer amina --count 40
```

The `_idle` class is important: record hands resting, scratching your face, adjusting clothes, walking past.
Without it, the model will "see" signs all the time.

Tips for good data:
- Start the sign when the screen says GO and finish before the clip ends.
- Change things between batches: lighting, background, distance, clothing, sitting or standing.
- Get at least 3 different signers. The signer name goes in the file name, which lets you test on a person the model never saw.
- Signs that are clearly different (in movement or location) are recognised far more reliably than signs that only differ in finger shape.

## 3. Extract features

```
python extract.py
```

This writes `dataset.npz` and reports any clip where no hands were found.

## 4. Train in Colab

Open `train_colab.ipynb` in Google Colab (File > Upload notebook), run all cells, and upload `dataset.npz` when asked.
It downloads `sign_model.keras` and `labels.json`; put both next to `app.py`.

The notebook prints the TensorFlow version it used. Install the same one on the laptop, for example:

```
pip install tensorflow==2.19.0
```

A version mismatch is the most common reason the model fails to load.

## 5. Run the demo

```
python app.py
```

Open http://127.0.0.1:5000 in Chrome or Edge. Use **Start camera** for a live signer or **Play a video** for a recording.
Everything runs offline once set up, so venue Wi-Fi doesn't matter. Windows' built-in voices do the speaking.

Record a few demo videos of your best signer in advance; they're your backup if the live demo struggles with lighting at the venue.

## Tuning (top of app.py)

- `CONFIDENCE` (0.80): raise it if wrong words appear, lower it if correct signs are missed.
- `STABLE_HITS` (3): how many predictions in a row must agree before a word is spoken.
- `CAMERA_INDEX` (0): set to 1 if you use an external USB camera.

## Experiments for the report

The notebook already produces:
1. Test accuracy and a confusion matrix (which signs get confused).
2. Accuracy vs number of training clips per sign.
3. LSTM (shape + movement) vs Random Forest (shape only).

Worth adding yourself:
- Set `HOLDOUT_SIGNER` in the notebook to test on an unseen person. Compare with the random split.
- Test the live system under bright vs dim light, or at 1 m vs 3 m, and record how many of 20 attempts were correct.

## Known limits (say these openly; judges respect it)

- Only the hands are tracked. KSL also uses facial expression and body position, which this system ignores.
- It recognises single signs, not KSL grammar or full sentences.
- Accuracy drops for signers who are not in the training data. More signers help most.

Possible next steps: track face and pose too, speak each word in Kiswahili as well as English, run on a phone.

## Troubleshooting

- `module 'mediapipe' has no attribute 'solutions'`: you copied code from an old tutorial. This project uses the newer Tasks API and doesn't need `solutions`.
- Camera shows nothing: close Zoom, Teams or the Camera app, which may be holding it, or try `CAMERA_INDEX = 1`.
- No sound: check "Speak words aloud" is ticked and click somewhere on the page once; browsers block speech until you interact.
