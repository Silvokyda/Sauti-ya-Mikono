"""
extract.py - turn all recorded clips into one small training file.

    python extract.py                 # reads data/videos, writes dataset.npz

Upload dataset.npz (a few MB) to Google Colab and train there with
train_colab.ipynb. Phone videos also work: put them in data/videos/<sign>/
named <signer>_<anything>.mp4 and trim each to about 2 seconds.
"""
import argparse
import os

import cv2
import numpy as np

from features import (CLIP_SECONDS, IDLE_LABEL, SEQ_LEN, HandTracker,
                      frame_features, resample_sequence)

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def clip_to_sequence(tracker, path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1 or fps > 240:
        fps = 30.0
    tracker.reset()
    times, feats, hand_frames, i = [], [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        hands = tracker.process(frame, int(t * 1000))
        times.append(t)
        feats.append(frame_features(hands))
        hand_frames += bool(hands)
        i += 1
    cap.release()
    if i < 5:
        return None, 0.0, 0.0
    duration = times[-1] - times[0]
    seq = resample_sequence(times, feats, times[-1], duration, SEQ_LEN)
    return seq, hand_frames / i, duration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/videos")
    ap.add_argument("--out", default="dataset.npz")
    args = ap.parse_args()

    labels = sorted(d for d in os.listdir(args.data)
                    if os.path.isdir(os.path.join(args.data, d)))
    if not labels:
        raise SystemExit(f"No sign folders found in {args.data}")
    print("Signs:", labels)

    tracker = HandTracker()
    X, y, signers, files = [], [], [], []
    for label in labels:
        folder = os.path.join(args.data, label)
        clips = sorted(f for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXT))
        kept = 0
        for name in clips:
            path = os.path.join(folder, name)
            seq, hand_ratio, duration = clip_to_sequence(tracker, path)
            if seq is None:
                print(f"  skip {path}: unreadable")
                continue
            if label != IDLE_LABEL and hand_ratio < 0.3:
                print(f"  skip {path}: hands found in only {hand_ratio:.0%} of frames")
                continue
            if not (0.6 * CLIP_SECONDS <= duration <= 1.6 * CLIP_SECONDS):
                print(f"  warning {path}: {duration:.1f}s long (aim for ~{CLIP_SECONDS:.0f}s)")
            X.append(seq)
            y.append(label)
            signers.append(name.split("_")[0])
            files.append(path)
            kept += 1
        print(f"{label:>15}: {kept}/{len(clips)} clips")
    tracker.close()

    np.savez_compressed(args.out, X=np.stack(X), y=np.array(y), signers=np.array(signers),
                        files=np.array(files), labels=np.array(labels))
    print(f"\nSaved {len(X)} samples to {args.out}  shape={np.stack(X).shape}")


if __name__ == "__main__":
    main()
