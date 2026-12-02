"""Extract cached, time-normalised hand landmarks from sign videos.

Examples:
    python extract.py --data data/videos
    python extract.py --data data/imported/videos --manifest data/imported/manifest.csv
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from features import (CLIP_SECONDS, FEATURE_VERSION, IDLE_LABEL, SEQ_LEN, HandTracker,
                      frame_features, resample_video_sequence)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
CACHE_VERSION = FEATURE_VERSION


def read_manifest(path):
    if not path:
        return {}
    mapping = {}
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rel = (row.get("path") or "").replace("\\", "/")
            if rel:
                mapping[rel] = row
                # import_dataset stores paths relative to its output folder, where
                # staged videos live under the "videos" subfolder.
                if rel.lower().startswith("videos/"):
                    mapping[rel[7:]] = row
                mapping[Path(rel).name] = row
    return mapping


def manifest_video_path(data_dir, value):
    value = Path(value)
    if value.parts and value.parts[0].lower() == "videos":
        value = Path(*value.parts[1:])
    return data_dir / value


def clip_to_sequence(tracker, path):
    """Decode any supported duration/FPS video and sample its full gesture."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None, 0.0, 0.0, "could not open video"
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and 1 <= fps <= 240 else 30.0
    tracker.reset()
    times, features, hand_frames, tracking_failures = [], [], 0, 0
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        media_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        # Some codecs report zero for every frame; frame index / FPS is the fallback.
        timestamp = media_ms / 1000.0 if media_ms > 0 else frame_index / fps
        if times and timestamp <= times[-1]:
            timestamp = frame_index / fps
        try:
            hands = tracker.process(frame, round(timestamp * 1000))
        except Exception:
            # A transient bad frame should become a missing-hand frame, not stop
            # extraction of every other sample in this long external dataset.
            tracking_failures += 1
            hands = []
        times.append(timestamp)
        features.append(frame_features(hands))
        hand_frames += bool(hands)
        frame_index += 1
    cap.release()
    if frame_index < 5:
        return None, 0.0, 0.0, "fewer than five decodable frames"
    duration = max(times[-1] - times[0], 0.0)
    sequence = resample_video_sequence(times, features, SEQ_LEN)
    warning = f"hand tracking failed on {tracking_failures} frames" if tracking_failures else ""
    return sequence, hand_frames / frame_index, duration, warning


def cache_key(path):
    stat = path.stat()
    source = f"{CACHE_VERSION}|{stat.st_size}|{stat.st_mtime_ns}|{SEQ_LEN}|{CLIP_SECONDS}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def load_or_extract(tracker, path, cache_dir):
    key = cache_key(path)
    cache_file = cache_dir / f"{key}.npz"
    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as data:
                return data["sequence"], float(data["hand_ratio"]), float(data["duration"]), "", True
        except (OSError, ValueError, KeyError):
            cache_file.unlink(missing_ok=True)
    sequence, ratio, duration, error = clip_to_sequence(tracker, path)
    if sequence is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, sequence=sequence, hand_ratio=ratio, duration=duration)
    return sequence, ratio, duration, error, False


def extract_dataset(data_dir, output, manifest_path=None, cache_dir="data/.feature_cache", idle_dir=None):
    data_dir = Path(data_dir)
    manifest = read_manifest(manifest_path)
    if manifest_path:
        # A manifest is the authoritative import selection; this also ignores
        # leftover files if a smaller selection is imported into the same folder.
        expected = {manifest_video_path(data_dir, row["path"]) for row in manifest.values()
                    if row.get("path") and Path(row["path"]).suffix.lower() in VIDEO_EXTENSIONS}
        missing = sorted(path for path in expected if not path.is_file())
        if missing:
            print(f"Warning: {len(missing)} manifest videos are missing from {data_dir}")
        videos = sorted(expected)
        videos = [path for path in videos if path.is_file()]
    else:
        videos = sorted(path for path in data_dir.rglob("*")
                        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)
    if idle_dir:
        idle_root = Path(idle_dir)
        if idle_root.is_dir():
            videos.extend(sorted(path for path in idle_root.rglob("*")
                                 if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS))
        else:
            print(f"Warning: local negative-example folder not found: {idle_root}")
    if not videos:
        raise SystemExit(f"No supported videos found under {data_dir}")
    tracker = HandTracker()
    X, labels, signers, files, sources, source_datasets = [], [], [], [], [], []
    splits, hand_ratios, local_idle_rows = [], [], []
    counts = {}
    try:
        for index, path in enumerate(videos, start=1):
            try:
                rel = path.relative_to(data_dir).as_posix()
            except ValueError:
                # Optional local idle examples can live outside the imported tree.
                rel = path.name
            row = manifest.get(rel) or manifest.get(path.name) or {}
            is_local_idle = bool(idle_dir and Path(idle_dir).resolve() in path.resolve().parents)
            label = IDLE_LABEL if is_local_idle else (row.get("label") or (path.parent.name if path.parent != data_dir else ""))
            if not label:
                print(f"[{index}/{len(videos)}] skip {path}: sign label is missing")
                continue
            sequence, ratio, duration, error, cached = load_or_extract(
                tracker, path, Path(cache_dir))
            prefix = "cached" if cached else "processed"
            if sequence is None:
                print(f"[{index}/{len(videos)}] skip {path}: {error}")
                continue
            if error:
                print(f"[{index}/{len(videos)}] warning {path}: {error}")
            if label != IDLE_LABEL and ratio < 0.15:
                print(f"[{index}/{len(videos)}] skip {path}: hands detected in only {ratio:.0%} of frames")
                continue
            if duration < 0.25:
                print(f"[{index}/{len(videos)}] warning {path}: very short clip ({duration:.2f}s)")
            if duration > 12:
                print(f"[{index}/{len(videos)}] warning {path}: long clip ({duration:.1f}s); entire clip is time-normalised")
            signer = row.get("signer") or (path.stem.split("_")[0] if "_" in path.stem else "unknown")
            X.append(sequence)
            labels.append(label)
            signers.append(signer)
            files.append(str(path.resolve()))
            sources.append(row.get("source", path.name))
            source_datasets.append(row.get("source_dataset", "local recordings"))
            splits.append(row.get("split", "") or ("train" if is_local_idle else ""))
            hand_ratios.append(ratio)
            local_idle_rows.append(is_local_idle)
            counts[label] = counts.get(label, 0) + 1
            print(f"[{index}/{len(videos)}] {prefix} {label}: {path.name} ({duration:.2f}s, hands {ratio:.0%})")
    finally:
        tracker.close()
    if not X:
        raise SystemExit("No usable videos remained after decoding and hand-tracking checks")

    provenance = {"source_datasets": sorted(set(source_datasets))}
    if manifest_path:
        summary_path = Path(manifest_path).with_name("summary.json")
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                for key in ("source_dataset", "source_url", "license", "selected_signs",
                            "imported_counts", "official_splits_preserved"):
                    if key in summary:
                        provenance[key] = summary[key]
            except (OSError, json.JSONDecodeError) as exc:
                print(f"Warning: could not read dataset summary {summary_path}: {exc}")

    # Keep local idle signers separate so negative examples can be checked on
    # people who were not used to train the idle class.
    idle_groups = sorted({signers[i] for i, is_idle in enumerate(local_idle_rows)
                          if is_idle and signers[i] not in ("", "unknown")})
    if len(idle_groups) >= 3:
        rng = np.random.default_rng(42)
        rng.shuffle(idle_groups)
        test_count = max(1, round(len(idle_groups) * 0.15))
        val_count = max(1, round(len(idle_groups) * 0.15))
        train_count = len(idle_groups) - test_count - val_count
        if train_count < 1:
            train_count, val_count, test_count = 1, 1, len(idle_groups) - 2
        group_split = {name: "train" for name in idle_groups[:train_count]}
        group_split.update({name: "val" for name in idle_groups[train_count:train_count + val_count]})
        group_split.update({name: "test" for name in idle_groups[train_count + val_count:]})
        for i, is_idle in enumerate(local_idle_rows):
            if is_idle and signers[i] in group_split:
                splits[i] = group_split[signers[i]]
        print("Local negative examples split by signer:", group_split)
    elif idle_dir and any(local_idle_rows):
        print("Warning: fewer than three identified local idle signers; idle examples stay in train only.")

    # Preserve the label order in the data file; the training notebook writes it to labels.json.
    unique_labels = list(dict.fromkeys(labels))
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    np.savez_compressed(output, X=np.stack(X).astype("float32"), y=np.asarray(labels),
                        signers=np.asarray(signers), files=np.asarray(files),
                        sources=np.asarray(sources), source_datasets=np.asarray(source_datasets),
                        splits=np.asarray(splits), labels=np.asarray(unique_labels),
                        hand_ratios=np.asarray(hand_ratios, dtype="float32"),
                        feature_version=np.asarray(CACHE_VERSION),
                        source_provenance=np.asarray(json.dumps(provenance, ensure_ascii=False)),
                        source_manifest=np.asarray(str(Path(manifest_path).resolve()) if manifest_path else "local folders"))
    print("\nSamples per sign:")
    for label in unique_labels:
        print(f"  {label:24} {counts[label]:5}")
    print(f"Saved {len(X)} samples to {output}; shape={np.stack(X).shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/videos", help="Root containing sign folders")
    parser.add_argument("--manifest", help="Optional import_dataset.py CSV manifest")
    parser.add_argument("--idle-data", help="Optional local folder of negative examples, e.g. data/videos/_idle")
    parser.add_argument("--out", default="dataset.npz")
    parser.add_argument("--cache", default="data/.feature_cache")
    args = parser.parse_args()
    extract_dataset(args.data, args.out, args.manifest, args.cache, args.idle_data)


if __name__ == "__main__":
    main()
