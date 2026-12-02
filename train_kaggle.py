"""Run the real-data pipeline in a Kaggle Notebook with eKitabu attached.

Use this script from a Kaggle notebook cell with ``%run /kaggle/input/.../train_kaggle.py``.
It clones this project, imports a small vocabulary subset, extracts landmarks using
the same features.py used by the Flask app, and executes the existing LSTM notebook.
Raw videos stay in Kaggle's working storage and are removed after model/demo export.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


REPOSITORY_URL = "https://github.com/Silvokyda/Sauti-ya-Mikono.git"
DATASET_URL = "https://www.kaggle.com/datasets/ekitabu/kenyan-sign-language-videos"
TARGET_SIGNS = [
    "Apple", "Colour", "Friend", "Gift", "Market", "Monday", "Teach", "Ugali",
]
# These genuine but out-of-vocabulary signs teach the model a reject class.
UNKNOWN_TRAIN_SIGNS = ["Picture", "Tomatoes", "Sweater"]
# These glosses are not used for training; they measure rejection of unseen signs.
OOD_TEST_SIGNS = ["No_9", "No_17"]
MAX_PER_SIGN = {"Ugali": 60}
LICENSE_NOTE = (
    "Kaggle dataset page lists CC BY-NC 4.0. Its bundled README says CC0, which conflicts; "
    "this workflow follows the Kaggle license field and does not redistribute source clips."
)


def run(command: list[str], *, cwd: Path | None = None) -> None:
    """Run a command and stop with a readable message if it fails."""
    print("\n$", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def prune_staging(staged: Path) -> dict[str, int]:
    """Keep a small signer-balanced subset and only official test rows for OOD signs."""
    manifest_path = staged / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    eligible = []
    for row in rows:
        sign = row.get("label", "")
        if sign not in TARGET_SIGNS + UNKNOWN_TRAIN_SIGNS + OOD_TEST_SIGNS:
            continue
        # Unknown class-holdout evaluation uses the dataset's official test videos only.
        if sign in OOD_TEST_SIGNS and row.get("split", "").lower() != "test":
            continue
        eligible.append(row)

    kept = []
    counts: dict[str, int] = {}
    for sign in TARGET_SIGNS + UNKNOWN_TRAIN_SIGNS + OOD_TEST_SIGNS:
        sign_rows = [row for row in eligible if row.get("label") == sign]
        limit = MAX_PER_SIGN.get(sign, len(sign_rows))
        if len(sign_rows) > limit:
            # Round-robin by signer and official partition so one prolific signer
            # cannot fill the whole cap or erase a dataset split.
            groups: dict[tuple[str, str], list[dict]] = {}
            for row in sorted(sign_rows, key=lambda item: (item.get("signer", ""), item.get("path", ""))):
                key = (row.get("split", ""), row.get("signer", "unknown"))
                groups.setdefault(key, []).append(row)
            chosen = []
            while len(chosen) < limit and groups:
                for key in list(sorted(groups)):
                    if groups[key]:
                        chosen.append(groups[key].pop(0))
                        if len(chosen) == limit:
                            break
                    if not groups[key]:
                        del groups[key]
            sign_rows = chosen
        kept.extend(sign_rows)
        counts[sign] = len(sign_rows)

    keep_paths = {row["path"] for row in kept}
    for row in rows:
        if row.get("path") not in keep_paths:
            (staged / row["path"]).unlink(missing_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)

    summary_path = staged / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["selected_signs"] = TARGET_SIGNS
    summary["imported_counts"] = counts
    summary["signer_balanced_caps"] = MAX_PER_SIGN
    summary["ood_signs_use_official_test_split_only"] = OOD_TEST_SIGNS
    summary["staged_video_count_after_balancing"] = len(kept)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Signer-balanced staged counts:", json.dumps(counts, indent=2), flush=True)
    return counts


def locate_dataset(input_root: Path) -> Path:
    manifests = sorted(input_root.rglob("splits_info.csv"))
    if len(manifests) != 1:
        raise RuntimeError(
            f"Expected one attached eKitabu splits_info.csv under {input_root}; "
            f"found {len(manifests)}. Attach only the eKitabu dataset."
        )
    root = manifests[0].parent
    missing = [sign for sign in TARGET_SIGNS + UNKNOWN_TRAIN_SIGNS + OOD_TEST_SIGNS
               if not (root / sign).is_dir()]
    if missing:
        raise RuntimeError(f"Dataset is missing expected gloss folders: {missing}")
    return root


def prepare_dataset(repo: Path, source_root: Path) -> tuple[dict, dict]:
    signs = TARGET_SIGNS + UNKNOWN_TRAIN_SIGNS + OOD_TEST_SIGNS
    staged = repo / "data" / "imported"
    if not (staged / "manifest.csv").exists():
        run([
            sys.executable, "import_dataset.py", "--source", str(source_root),
            "--out", str(staged), "--signs", *signs,
            "--dataset-name", "eKitabu Kenyan Sign Language Videos",
            "--source-url", DATASET_URL, "--license-note", LICENSE_NOTE,
        ], cwd=repo)
    else:
        print("Reusing the already inspected Kaggle staging folder", flush=True)
    prune_staging(staged)
    archive = repo / "dataset_full.npz"
    cache = Path("/kaggle/temp/ksl_feature_cache")
    run([
        sys.executable, "extract.py", "--data", str(staged / "videos"),
        "--manifest", str(staged / "manifest.csv"), "--out", str(archive),
        "--cache", str(cache),
    ], cwd=repo)

    with np.load(archive, allow_pickle=False) as source:
        full = {key: source[key].copy() for key in source.files}

    y = full["y"].astype(str)
    splits = np.char.lower(full["splits"].astype(str))
    counts = {}
    for sign in signs:
        rows = y == sign
        counts[sign] = {
            "samples": int(rows.sum()),
            "signers": int(len(set(full["signers"][rows].astype(str)) - {"", "unknown"})),
            "splits": {part: int(np.sum(rows & (splits == part)))
                       for part in ("train", "val", "validation", "test")},
            "mean_hand_present_frames": float(full["hand_ratios"][rows].mean()) if rows.any() else 0.0,
        }
    print("\nExtracted dataset audit:")
    print(json.dumps(counts, indent=2))

    X = full["X"]
    if X.ndim != 3 or X.shape[1:] != (30, 132):
        raise RuntimeError(f"Unexpected feature shape {X.shape}; expected (N, 30, 132)")
    if not np.isfinite(X).all():
        raise RuntimeError("Extracted features contain NaN or infinite values")
    presence = X[:, :, [65, 131]]
    wrist_origin = np.concatenate((X[:, :, 0:3], X[:, :, 66:69]), axis=2)
    audit = {
        "feature_shape": list(X.shape),
        "non_finite_values": int((~np.isfinite(X)).sum()),
        "presence_flags_outside_0_to_1": int(((presence < -1e-5) | (presence > 1.00001)).sum()),
        "maximum_wrist_relative_origin_error": float(np.abs(wrist_origin).max()),
        "samples_with_no_hand_frames": int(np.all(presence <= 1e-5, axis=(1, 2)).sum()),
        "mean_detected_hand_frame_fraction": float(full["hand_ratios"].mean()),
        "minimum_detected_hand_frame_fraction": float(full["hand_ratios"].min()),
    }
    if audit["presence_flags_outside_0_to_1"]:
        raise RuntimeError("Presence flags fell outside the shared feature contract")
    if audit["maximum_wrist_relative_origin_error"] > 1e-4:
        raise RuntimeError("Wrist-relative landmarks are not centred at the wrist")
    print("Feature and tracking audit:", json.dumps(audit, indent=2), flush=True)
    weak = full["hand_ratios"] < 0.15
    if weak.any():
        print(f"Warning: {int(weak.sum())} samples have <15% hand-present frames after extraction")

    keep = np.isin(y, TARGET_SIGNS + UNKNOWN_TRAIN_SIGNS)
    # Metadata scalars such as feature_version are not indexed per video.
    train_data = {
        key: value[keep] for key, value in full.items()
        if value.ndim > 0 and len(value) == len(y)
        and key not in ("labels", "source_provenance", "source_manifest")
    }
    # Some official source partitions have no training examples for selected
    # glosses. The notebook will make signer-independent group splits instead.
    train_data["splits"] = np.full(int(keep.sum()), "", dtype="U16")
    train_data["y"] = np.asarray([
        label if label in TARGET_SIGNS else "_unknown"
        for label in y[keep]
    ])
    train_data["labels"] = np.asarray(TARGET_SIGNS + ["_unknown"])
    provenance = json.loads(str(full["source_provenance"]))
    provenance.update({
        "source_dataset": "eKitabu Kenyan Sign Language Videos",
        "source_url": DATASET_URL,
        "license": LICENSE_NOTE,
        "dataset_version": 2,
        "supported_signs": TARGET_SIGNS,
        "unknown_training_signs_mapped_to_unknown": UNKNOWN_TRAIN_SIGNS,
        "class_held_out_unknown_evaluation_signs": OOD_TEST_SIGNS,
        "extracted_counts": counts,
        "idle_examples": "none in source dataset; record locally before claiming idle validation",
    })
    train_data["source_provenance"] = np.asarray(json.dumps(provenance, ensure_ascii=False))
    train_data["source_manifest"] = np.asarray(str(staged / "manifest.csv"))
    np.savez_compressed(repo / "dataset.npz", **train_data)

    ood_keep = np.isin(y, OOD_TEST_SIGNS)
    ood_data = {
        key: value[ood_keep] for key, value in full.items()
        if value.ndim > 0 and len(value) == len(y)
        and key not in ("labels", "source_provenance", "source_manifest")
    }
    ood_data["y"] = np.full(int(ood_keep.sum()), "_unknown")
    ood_data["original_signs"] = y[ood_keep]
    np.savez_compressed(repo / "ood_pool.npz", **ood_data)
    (repo / "dataset_import_summary.json").write_text(
        json.dumps(counts, indent=2), encoding="utf-8"
    )
    print(f"\nTraining examples: {len(train_data['y'])}; class labels: {train_data['labels'].tolist()}")
    print(f"Class-held-out unknown examples available: {int(ood_keep.sum())}")
    return counts, provenance


def train_existing_notebook(repo: Path) -> dict:
    """Execute the project's existing notebook in this live Kaggle kernel."""
    try:
        from IPython import get_ipython
    except ImportError as exc:
        raise RuntimeError("Run this script from a Kaggle Jupyter notebook cell") from exc
    shell = get_ipython()
    if shell is None:
        raise RuntimeError("No active notebook kernel; use %run from Kaggle Notebook")
    notebook = json.loads((repo / "train_colab.ipynb").read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        print(f"\n===== Existing training notebook cell {index} =====", flush=True)
        result = shell.run_cell("".join(cell["source"]), store_history=False)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"Training notebook failed in code cell {index}")
    return shell.user_ns


def evaluate_and_export(repo: Path, namespace: dict) -> dict:
    """Measure held-out unknown-sign rejection, model latency and file size."""
    model = namespace["model"]
    labels = list(namespace["labels"])
    unknown_index = labels.index("_unknown")
    temperature_scale = namespace["temperature_scale"]
    X_test = namespace["X_test"]
    test_signers = set(namespace["signers"][namespace["test_idx"]].astype(str))

    with np.load(repo / "ood_pool.npz", allow_pickle=False) as data:
        ood_X = data["X"]
        ood_signers = data["signers"].astype(str)
        ood_labels = data["original_signs"].astype(str)
        # Match the training notebook's held-out signer cohort for the cleanest comparison.
        signer_mask = np.isin(ood_signers, list(test_signers - {"", "unknown"}))
        if signer_mask.any():
            ood_X, ood_signers, ood_labels = ood_X[signer_mask], ood_signers[signer_mask], ood_labels[signer_mask]
        else:
            print("Warning: no class-held-out clips from test signers; evaluating all held-out gloss clips")

    if not len(ood_X):
        raise RuntimeError("No class-held-out unknown clips remained for rejection evaluation")
    ood_probs = temperature_scale(model.predict(ood_X, verbose=0), namespace["temperature"])
    ood_pred = ood_probs.argmax(axis=1)
    reject_rate = float(np.mean(ood_pred == unknown_index))
    per_ood_sign = {
        sign: float(np.mean(ood_pred[ood_labels == sign] == unknown_index))
        for sign in sorted(set(ood_labels.tolist()))
    }

    # Warm up once, then measure single-sequence model calls with synchronization.
    sample = np.asarray(X_test[:1], dtype="float32")
    model(sample, training=False).numpy()
    import time
    durations = []
    for _ in range(100):
        start = time.perf_counter()
        model(sample, training=False).numpy()
        durations.append((time.perf_counter() - start) * 1000)
    latency = {
        "mean_ms": float(np.mean(durations)),
        "median_ms": float(np.median(durations)),
        "p95_ms": float(np.percentile(durations, 95)),
        "measurement": "single 30x132 sequence, model-only, warm CPU/GPU runtime",
    }

    model_path = repo / "sign_model.keras"
    metrics = {
        "supported_signs": [label for label in labels if not label.startswith("_")],
        "model_labels": labels,
        "class_held_out_ood_signs": OOD_TEST_SIGNS,
        "class_held_out_unknown_rejection_rate": reject_rate,
        "class_held_out_rejection_by_sign": per_ood_sign,
        "class_held_out_unknown_samples": int(len(ood_X)),
        "inference_latency": latency,
        "model_size_bytes": model_path.stat().st_size,
        "model_size_mib": round(model_path.stat().st_size / (1024 * 1024), 3),
        "dataset_source": DATASET_URL,
        "idle_status": "No genuine idle examples in this dataset; live idle behavior is not validated.",
    }
    metadata_path = repo / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(metrics)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # One genuine held-out test clip per supported sign can be used for the demo UI.
    # Colab notebook imports google.colab.files into the same namespace. Read the
    # manifest-aligned paths from the untouched extraction archive instead.
    with np.load(repo / "dataset_full.npz", allow_pickle=False) as extracted:
        files = extracted["files"].astype(str)
    test_idx = namespace["test_idx"]
    y_text = namespace["y_text"]
    demo_dir = repo / "data" / "demo_clips"
    demo_dir.mkdir(parents=True, exist_ok=True)
    attribution = [
        "Source: eKitabu Kenyan Sign Language Videos on Kaggle",
        f"{DATASET_URL}",
        "License displayed by Kaggle: CC BY-NC 4.0 (Attribution-NonCommercial 4.0 International).",
        "These are actual held-out test clips. The Flask application must run them through its model.",
        "Do not use these clips commercially; preserve this attribution file when sharing them.",
        "",
    ]
    for sign in TARGET_SIGNS:
        candidates = [int(i) for i in test_idx if y_text[int(i)] == sign]
        if candidates:
            source = Path(files[candidates[0]])
            target = demo_dir / f"{sign}{source.suffix.lower()}"
            shutil.copy2(source, target)
            attribution.append(f"{target.name}: gloss={sign}; source_file={source.name}")
    (demo_dir / "ATTRIBUTION.txt").write_text("\n".join(attribution), encoding="utf-8")
    print("\nAdditional held-out rejection and deployment metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"Demo clips copied: {len(list(demo_dir.glob('*.mov')))} to {demo_dir}")
    return metrics


def main() -> None:
    input_root = Path("/kaggle/input")
    if not input_root.is_dir():
        raise RuntimeError("This script must run in Kaggle with the eKitabu dataset attached")
    source_root = locate_dataset(input_root)
    repo = Path("/kaggle/working/Sauti-ya-Mikono")
    if not repo.exists():
        run(["git", "clone", "--depth", "1", REPOSITORY_URL, str(repo)])

    try:
        import mediapipe as mp
    except ModuleNotFoundError:
        mp = None
    if mp is None or mp.__version__ != "0.10.33":
        run([sys.executable, "-m", "pip", "install", "mediapipe==0.10.33"])
        import importlib
        importlib.invalidate_caches()
        mp = importlib.import_module("mediapipe")
    print("MediaPipe", mp.__version__)

    os.chdir(repo)
    counts, provenance = prepare_dataset(repo, source_root)
    print("Imported class inventory:", json.dumps(counts, indent=2))
    namespace = train_existing_notebook(repo)
    evaluate_and_export(repo, namespace)
    # Raw videos are already read-only under /kaggle/input; remove the staged copies.
    shutil.rmtree(repo / "data" / "imported", ignore_errors=True)
    (repo / "dataset_full.npz").unlink(missing_ok=True)
    (repo / "ood_pool.npz").unlink(missing_ok=True)
    print("\nModel artifacts:", *(str(repo / name) for name in
          ("sign_model.keras", "labels.json", "model_metadata.json")), sep="\n  ")
    print("Demo clips:", repo / "data" / "demo_clips")


if __name__ == "__main__":
    main()
