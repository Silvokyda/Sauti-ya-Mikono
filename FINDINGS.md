# Sauti ya Mikono: Baseline Findings

**Date:** 4 December 2026  
**Purpose:** Record what the first real-data KSL recognition run showed and what can safely be claimed.

## Summary

The app can track hands and run the recognition pipeline, but this baseline did not recognize the selected words reliably. The current model should be treated as an experiment, not as a dependable KSL translator. The small, uneven dataset and limited signer coverage are likely contributors; the measurements do not prove that data quantity is the only cause.

## Data and evaluation

- The eKitabu run extracted 366 real clips across eight target glosses, with 15 known signers.
- Target clips were split by signer into 187 training, 87 validation and 62 test examples. No known signer appeared in more than one split.
- Three additional glosses were used as `_unknown` training examples. Two held-out glosses, `No_9` and `No_17`, supplied 30 separate unsupported-sign test clips.
- Feature extraction completed without contract errors. Successful hand tracking and feature extraction do not establish successful word recognition.

## Recognition results

- **LSTM:** 27.4% signer-held-out accuracy and 0.209 macro F1 across nine labels. At the 0.60 confidence threshold, coverage was 0%. It rejected none of the 30 held-out unsupported-sign clips.
- **Random Forest comparison:** 58.1% accuracy and 0.526 macro F1 on the same held-out split. This is a stronger baseline, but it has not been exported or validated in the app and is not yet a reliable recognizer.
- **Eight held-out app clips:** All completed through the Flask demo route. The strongest candidate matched the true label on 3 of 8 clips; confidence ranged from 0.320 to 0.422. No word passed the app's speech gate.
- **Local demo observation:** In one Apple clip shown in the app, the candidate was Apple at 16% confidence with a 1% top-two gap. The app showed it as uncertain and did not speak it. This single clip is an illustration, not a separate accuracy measurement.

## Interpretation and limits

The first model did not reliably recognize several tested words, despite valid feature extraction. Class performance was uneven, and the available clips do not cover enough signer and recording variation to establish generalization. The eKitabu data contains no `_idle` examples, so idle rejection has not been validated. The local demo observation does not establish performance on a physical webcam under venue lighting.

These results do not support describing the app as a reliable translator or lowering the speech threshold to force more outputs. The current app speaks only after a confident, stable prediction; uncertain results are expected to remain silent.

## Next research step

Collect more genuine examples across consenting signers, with varied positions, distances, lighting and backgrounds. Add representative `_idle` and unsupported-sign examples. Keep signer-held-out evaluation, then compare a newly trained model and an exported Random Forest artifact on the same held-out data before choosing a model for the app.

## Data-use note

The Kaggle page lists CC BY-NC 4.0 while the archive README says CC0-1.0. The conflict remains unresolved; follow the more restrictive Kaggle page terms and preserve attribution.
