"""Inspect and stage an already downloaded KSL video dataset.

The script never edits the source dataset. It copies selected, readable videos
into a simple sign-folder layout and writes a manifest with their source,
signer, official split (when supplied), and SHA-256 checksum.

Example:
    python import_dataset.py --source data/downloads/kenyan-sign-language-videos
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
LABEL_FIELDS = ("label", "sign", "gloss", "class", "word", "action", "category")
PATH_FIELDS = ("path", "file", "filename", "relative_path", "video", "video_path", "filepath")
SIGNER_FIELDS = ("signer", "signer_id", "participant", "subject", "person", "actor")
SPLIT_FIELDS = ("split", "subset", "partition", "set")


def normal_key(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def safe_name(value):
    """Make a stable, folder-safe class or signer name."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_")
    return name or "unknown"


def sha256_file(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def read_metadata(root):
    """Read common CSV metadata tables and index rows by their video path."""
    rows_by_path = {}
    for table in root.rglob("*.csv"):
        try:
            with table.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames:
                    continue
                fields = {normal_key(name): name for name in reader.fieldnames if name}
                path_field = next((fields[normal_key(x)] for x in PATH_FIELDS
                                   if normal_key(x) in fields), None)
                if not path_field:
                    continue
                for row in reader:
                    value = (row.get(path_field) or "").strip().replace("\\", "/")
                    if value:
                        rows_by_path[value] = row
                        rows_by_path[Path(value).name] = row
        except (OSError, UnicodeError, csv.Error):
            continue
    return rows_by_path


def metadata_value(row, candidates):
    if not row:
        return ""
    fields = {normal_key(key): value for key, value in row.items() if key}
    for candidate in candidates:
        value = fields.get(normal_key(candidate))
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def inspect_videos(source, include_missing=False):
    """Return video records, using metadata first and folder names as fallback."""
    source = Path(source).resolve()
    metadata = read_metadata(source)
    paths = sorted(path for path in source.rglob("*")
                   if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)
    existing_names = {path.name for path in paths}
    existing_relative = {path.relative_to(source).as_posix() for path in paths}
    missing = sorted(key for key in metadata if "/" in key and key not in existing_relative
                     and Path(key).name not in existing_names)
    records = []
    for path in paths:
        relative = path.relative_to(source)
        row = metadata.get(relative.as_posix()) or metadata.get(path.name)
        label = metadata_value(row, LABEL_FIELDS)
        if not label:
            label = relative.parts[-2] if len(relative.parts) >= 2 else ""
        signer = metadata_value(row, SIGNER_FIELDS)
        if not signer:
            # eKitabu names files like Signer_01_1.mov (signer, repetition).
            stem = path.stem
            signer_match = re.search(r"signer[_\s-]?(\d+)", stem, re.IGNORECASE)
            if signer_match:
                signer = f"signer_{signer_match.group(1)}"
            else:
                signer = re.split(r"[_-](?:\d{6,}|\d{4}-\d{2}-\d{2})", stem, maxsplit=1)[0]
                signer = signer if signer != stem else "unknown"
        split = metadata_value(row, SPLIT_FIELDS)
        records.append({"path": path, "relative_path": relative.as_posix(),
                        "label": safe_name(label), "signer": safe_name(signer),
                        "split": split.lower(), "metadata": row or {}})
    return (records, missing) if include_missing else records


def video_is_readable(path):
    """Check that OpenCV can decode at least one frame when it is installed."""
    try:
        import cv2
    except ImportError:
        return None
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        ok, frame = capture.read()
        return bool(ok and frame is not None and frame.size)
    finally:
        capture.release()


def import_dataset(source, output, signs=None, min_per_sign=1, max_signs=10,
                   include_undersampled=False, verify_video=True, dataset_name=None,
                   source_url="", license_note=""):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {source}")
    if output == source or source in output.parents:
        raise ValueError("The staging output must be outside the source dataset folder so the download stays unchanged.")
    records, missing_sources = inspect_videos(source, include_missing=True)
    if not records:
        raise ValueError(f"No supported video files found under {source}")

    available = Counter(record["label"] for record in records)
    print(f"Inspected {len(records)} video files in {source}")
    print("Available samples per sign:")
    for label, count in sorted(available.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {label:24} {count:5}")

    if signs:
        selected = [safe_name(sign) for sign in signs]
        missing = [sign for sign in selected if sign not in available]
        if missing:
            raise ValueError("Requested signs are absent from this dataset: " + ", ".join(missing))
    else:
        eligible = [label for label, count in available.items() if count >= min_per_sign]
        selected = sorted(eligible, key=lambda label: (-available[label], label))[:max_signs]
        if include_undersampled and len(selected) < max_signs:
            remaining = [label for label in available if label not in selected]
            selected.extend(sorted(remaining, key=lambda label: (-available[label], label))
                            [:max_signs - len(selected)])
    if not selected:
        raise ValueError("No signs meet the requested minimum sample count")

    output.mkdir(parents=True, exist_ok=True)
    seen_hashes = {}
    imported, errors, duplicates = [], [], []
    duplicate_count = 0
    for record in records:
        if record["label"] not in selected:
            continue
        path = record["path"]
        try:
            if path.stat().st_size == 0:
                errors.append((record["relative_path"], "empty file"))
                continue
            readable = video_is_readable(path) if verify_video else None
            if readable is False:
                errors.append((record["relative_path"], "video could not be decoded"))
                continue
            digest = sha256_file(path)
            if digest in seen_hashes:
                record["duplicate_of"] = seen_hashes[digest]
                duplicate_count += 1
                duplicates.append({"source": record["relative_path"], "duplicate_of": seen_hashes[digest],
                                   "sha256": digest, "label": record["label"],
                                   "signer": record["signer"], "split": record["split"]})
                continue
            seen_hashes[digest] = record["relative_path"]
            # A stable hash suffix avoids filename collisions and makes repeat imports idempotent.
            name = safe_name(path.stem) + "_" + digest[:10] + path.suffix.lower()
            target = output / "videos" / record["label"] / name
            target.parent.mkdir(parents=True, exist_ok=True)
            # Avoid replacing a file from a previous import with a colliding name.
            shutil.copy2(path, target)
            imported.append({
                "label": record["label"], "signer": record["signer"],
                "split": record["split"], "source": record["relative_path"],
                "path": target.relative_to(output).as_posix(), "sha256": digest,
                "source_dataset": dataset_name or source.name,
            })
        except OSError as exc:
            errors.append((record["relative_path"], str(exc)))

    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["label", "signer", "split", "source", "path", "sha256", "source_dataset"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(imported)
    with (output / "duplicates.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["source", "duplicate_of", "sha256", "label", "signer", "split"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(duplicates)
    summary = {
        "source_directory": str(source), "source_dataset": dataset_name or source.name,
        "source_url": source_url,
        "selected_signs": selected, "available_counts": dict(sorted(available.items())),
        "imported_counts": dict(sorted(Counter(row["label"] for row in imported).items())),
        "imported_samples": len(imported), "exact_duplicates_skipped": duplicate_count,
        "missing_metadata_paths": missing_sources,
        "decode_check": "OpenCV first-frame check" if verify_video else "not requested",
        "signers_preserved": sorted({row["signer"] for row in imported}),
        "official_splits_preserved": sorted({row["split"] for row in imported if row["split"]}),
        "errors": [{"source": path, "reason": reason} for path, reason in errors],
        "license": license_note or "Not verified; check the source dataset's current terms before reuse or redistribution.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nImported {len(imported)} unique videos to {output / 'videos'}")
    print("Imported samples per sign:")
    for label in selected:
        print(f"  {label:24} {summary['imported_counts'].get(label, 0):5}")
    print(f"Missing video paths named in CSV metadata: {len(missing_sources)}")
    print(f"Skipped {duplicate_count} exact duplicates and {len(errors)} empty, unreadable, or copy-error files")
    print(f"Manifest: {output / 'manifest.csv'}")
    print(f"Summary:  {output / 'summary.json'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Extracted dataset folder; source is read-only")
    parser.add_argument("--dataset-name", default="", help="Dataset title stored in the provenance manifest")
    parser.add_argument("--source-url", default="", help="Dataset page URL stored in the provenance summary")
    parser.add_argument("--license-note", default="", help="License/access note stored in the provenance summary")
    parser.add_argument("--out", default="data/imported", help="Staging folder for copied videos and manifest")
    parser.add_argument("--signs", nargs="+", help="Optional exact sign folder/label subset")
    parser.add_argument("--min-per-sign", type=int, default=20,
                        help="Minimum samples for automatic vocabulary selection (default: 20)")
    parser.add_argument("--max-signs", type=int, default=10,
                        help="Maximum selected signs; most represented eligible signs are chosen")
    parser.add_argument("--include-undersampled", action="store_true",
                        help="Fill remaining slots with signs below --min-per-sign")
    parser.add_argument("--skip-video-check", action="store_true",
                        help="Skip OpenCV decode validation when source videos are remote/slow")
    args = parser.parse_args()
    try:
        import_dataset(args.source, args.out, args.signs, args.min_per_sign, args.max_signs,
                       args.include_undersampled, not args.skip_video_check,
                       args.dataset_name or None, args.source_url, args.license_note)
    except (OSError, ValueError) as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
