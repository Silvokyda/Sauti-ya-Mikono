"""
collect.py - record short clips of one sign from your webcam.

Example (run once per sign, per signer):
    python collect.py --sign hello --signer amina --count 40
    python collect.py --sign _idle --signer amina --count 40   # hands resting / random movement

Clips are saved to data/videos/<sign>/<signer>_<time>_<n>.mp4
Each clip is exactly CLIP_SECONDS long. Start the sign when the screen says GO
and finish before the clip ends.

Controls: SPACE = start the batch, Q = quit.
"""
import argparse
import os
import re
import time

import cv2

from features import CLIP_SECONDS


def open_camera(index):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # DSHOW opens faster on Windows
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Try --camera 1")
    return cap


def overlay(frame, text, sub="", color=(255, 255, 255)):
    view = cv2.flip(frame, 1)  # mirror only for display, never for saving
    cv2.rectangle(view, (0, 0), (view.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(view, text, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)
    if sub:
        cv2.putText(view, sub, (15, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow("collect", view)
    return cv2.waitKey(1) & 0xFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sign", required=True, help="label, e.g. hello, thank_you, _idle")
    ap.add_argument("--signer", required=True, help="name of the person signing (no spaces)")
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--rest", type=float, default=1.5, help="seconds between clips")
    ap.add_argument("--out", default="data/videos")
    args = ap.parse_args()

    signer = re.sub(r"[^A-Za-z0-9]", "", args.signer) or "anon"   # no underscores: used to split names
    out_dir = os.path.join(args.out, args.sign)
    os.makedirs(out_dir, exist_ok=True)
    cap = open_camera(args.camera)
    stamp = time.strftime("%Y%m%d%H%M%S")

    # wait for SPACE
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        key = overlay(frame, f"Sign: {args.sign}  ({args.count} clips)",
                      "SPACE to start, Q to quit")
        if key == ord("q"):
            return
        if key == ord(" "):
            break

    for n in range(args.count):
        # get ready
        t0 = time.time()
        while time.time() - t0 < args.rest:
            ok, frame = cap.read()
            if ok and overlay(frame, f"Get ready... {n + 1}/{args.count}",
                              f"{args.sign}", (0, 200, 255)) == ord("q"):
                return
        # record
        frames = []
        t0 = time.time()
        while time.time() - t0 < CLIP_SECONDS:
            ok, frame = cap.read()
            if not ok:
                continue
            frames.append(frame)
            if overlay(frame, f"GO  {args.sign}", f"clip {n + 1}/{args.count}",
                       (80, 220, 80)) == ord("q"):
                return
        # fps = real frames captured / real seconds, so the saved file has the true duration
        fps = max(1.0, len(frames) / CLIP_SECONDS)
        path = os.path.join(out_dir, f"{signer}_{stamp}_{n:03d}.mp4")
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            writer.write(f)
        writer.release()
        print(f"saved {path}  ({len(frames)} frames, {fps:.1f} fps)")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
