import csv
import io
import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import import_dataset
import features
import extract
import app as web_app


def test_hand_vector_normalises_shape_and_marks_presence():
    points = np.zeros((21, 3), dtype=np.float32)
    points[:, 0] = np.linspace(0, 1, 21)
    points[:, 1] = np.linspace(0, 0.5, 21)
    vector = features.hand_vector(points)
    assert vector.shape == (66,)
    assert vector[-1] == 1
    assert np.all(np.isfinite(vector))


def test_hand_vector_rejects_tracking_failures_as_missing_hand():
    assert np.array_equal(features.hand_vector(np.full((21, 3), np.nan)), np.zeros(66))
    assert np.array_equal(features.hand_vector(np.zeros((20, 3))), np.zeros(66))


def test_frame_features_keeps_left_right_slots_and_missing_hand_zero():
    points = np.zeros((21, 3), dtype=np.float32)
    left = features.frame_features([("Left", points)])
    assert left[:66][-1] == 1
    assert np.all(left[66:] == 0)


def test_time_resampling_handles_fps_and_rejects_empty_sequences():
    times = np.array([0.0, 0.04, 0.10, 0.20, 0.40])
    frames = np.arange(5 * 132, dtype=np.float32).reshape(5, 132)
    fixed = features.resample_sequence(times, frames, 0.4, 0.4, seq_len=30)
    whole = features.resample_video_sequence(times, frames, seq_len=30)
    assert fixed.shape == whole.shape == (30, 132)
    assert np.all(np.isfinite(whole))
    with pytest.raises(ValueError):
        features.resample_video_sequence([], [])


def test_importer_uses_metadata_selects_subset_and_preserves_source(tmp_path):
    source = tmp_path / "source"
    (source / "videos" / "folder_a").mkdir(parents=True)
    (source / "videos" / "folder_b").mkdir(parents=True)
    (source / "videos" / "folder_a" / "a.mp4").write_bytes(b"alpha")
    (source / "videos" / "folder_b" / "b.mp4").write_bytes(b"bravo")
    with (source / "labels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_path", "gloss", "signer_id", "split"])
        writer.writeheader()
        writer.writerow({"video_path": "videos/folder_a/a.mp4", "gloss": "hello", "signer_id": "s1", "split": "train"})
        writer.writerow({"video_path": "videos/folder_b/b.mp4", "gloss": "help", "signer_id": "s2", "split": "test"})
    original = (source / "videos" / "folder_a" / "a.mp4").read_bytes()
    out = tmp_path / "imported"
    result = import_dataset.import_dataset(source, out, signs=["hello"], verify_video=False)
    assert result["imported_counts"] == {"hello": 1}
    assert (source / "videos" / "folder_a" / "a.mp4").read_bytes() == original
    row = next(csv.DictReader((out / "manifest.csv").open(encoding="utf-8")))
    assert row["signer"] == "s1" and row["split"] == "train"
    assert (out / row["path"]).read_bytes() == original


def test_importer_skips_exact_duplicates(tmp_path):
    source = tmp_path / "source"
    (source / "hello").mkdir(parents=True)
    (source / "hello" / "one.mp4").write_bytes(b"same bytes")
    (source / "hello" / "two.mp4").write_bytes(b"same bytes")
    result = import_dataset.import_dataset(source, tmp_path / "out", verify_video=False)
    assert result["imported_samples"] == 1
    assert result["exact_duplicates_skipped"] == 1


def test_importer_reports_missing_files_and_rejects_corrupt_video(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "hello").mkdir(parents=True)
    (source / "hello" / "present.mp4").write_bytes(b"not a real video")
    with (source / "splits_info.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["relative_path", "class", "split"])
        writer.writeheader()
        writer.writerow({"relative_path": "hello/present.mp4", "class": "hello", "split": "train"})
        writer.writerow({"relative_path": "hello/missing.mp4", "class": "hello", "split": "test"})
    monkeypatch.setattr(import_dataset, "video_is_readable", lambda path: False)
    result = import_dataset.import_dataset(source, tmp_path / "out", signs=["hello"], verify_video=True)
    assert result["missing_metadata_paths"] == ["hello/missing.mp4"]
    assert result["imported_samples"] == 0
    assert result["errors"][0]["reason"] == "video could not be decoded"


class FakeModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def __call__(self, batch, training=False):
        return np.asarray([self.probabilities], dtype=np.float32)


def predict_for(model, labels=("hello", "_idle")):
    predictor = web_app.SignPredictor(model, list(labels))
    results = []
    for i in range(25):
        t = i * 0.15
        results.append(predictor.update(t, np.zeros(132, dtype=np.float32), True))
    return predictor, [item for item in results if item]


def test_predictor_requires_confidence_margin_and_stable_hits():
    predictor, words = predict_for(FakeModel([0.95, 0.05]))
    assert words == ["hello"]
    assert predictor.top["latency_ms"] >= 0
    assert predictor.top["hands"] > 0
    assert predict_for(FakeModel([0.58, 0.42]))[1] == []
    assert predict_for(FakeModel([0.84, 0.80]))[1] == []


def test_temperature_scaling_and_no_hands_do_not_emit_words():
    predictor = web_app.SignPredictor(FakeModel([0.95, 0.05]), ["hello", "_idle"], temperature=2.0)
    emissions = []
    for i in range(25):
        value = predictor.update(i * 0.15, np.zeros(132, np.float32), False)
        if value:
            emissions.append(value)
    assert emissions == []


def test_predictor_blocks_held_sign_and_allows_repeat_after_uncertain_gap():
    model = FakeModel([0.96, 0.04])
    predictor = web_app.SignPredictor(model, ["hello", "_idle"])
    emitted = []
    for i in range(25):
        word = predictor.update(i * 0.15, np.zeros(132, np.float32), True)
        if word:
            emitted.append(word)
    assert emitted == ["hello"]
    model.probabilities = [0.55, 0.45]
    for i in range(25, 32):
        predictor.update(i * 0.15, np.zeros(132, np.float32), True)
    model.probabilities = [0.96, 0.04]
    for i in range(32, 44):
        word = predictor.update(i * 0.15, np.zeros(132, np.float32), True)
        if word:
            emitted.append(word)
    assert emitted == ["hello", "hello"]


def test_predictor_rejects_unknown_class_and_allows_repeated_word_after_it():
    model = FakeModel([0.96, 0.03, 0.01])
    predictor = web_app.SignPredictor(model, ["hello", "_idle", "_unknown"])
    emitted = []
    for i in range(25):
        word = predictor.update(i * 0.15, np.zeros(132, np.float32), True)
        if word:
            emitted.append(word)
    assert emitted == ["hello"]

    model.probabilities = [0.01, 0.02, 0.97]
    for i in range(25, 31):
        assert predictor.update(i * 0.15, np.zeros(132, np.float32), True) is None
    assert predictor.top["label"] == "_unknown"
    assert predictor.top["reason"] == "no sign or unsupported sign"
    assert predictor.blocked is None

    model.probabilities = [0.96, 0.03, 0.01]
    for i in range(31, 44):
        word = predictor.update(i * 0.15, np.zeros(132, np.float32), True)
        if word:
            emitted.append(word)
    assert emitted == ["hello", "hello"]


def test_flask_routes_use_engine_and_validate_upload(monkeypatch, tmp_path):
    class EngineStub:
        def __init__(self):
            self.requested = []
            self.cleared = False
            self.lock = threading.Lock()
            self.frame_no = 1
            self.jpeg = b"jpeg bytes"

        def request(self, source):
            self.requested.append(source)

        def clear_words(self):
            self.cleared = True

        def state(self, since):
            return {"mode": "idle", "message": "ready", "words": [], "top": None, "since": since}

    engine = EngineStub()
    monkeypatch.setattr(web_app, "ENGINE", engine)
    monkeypatch.setattr(web_app, "LABELS", ["hello", "_idle"])
    monkeypatch.setattr(web_app, "UPLOAD_DIR", str(tmp_path))
    client = web_app.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/state?since=4").json["since"] == 4
    stream_response = client.get("/stream", buffered=False)
    assert stream_response.status_code == 200
    assert next(iter(stream_response.response)).startswith(b"--frame\r\nContent-Type: image/jpeg")
    stream_response.close()
    assert client.post("/api/camera").json["ok"]
    assert engine.requested[-1] == ("camera",)
    assert client.post("/api/video").status_code == 400
    assert client.post("/api/video", data={"video": (io.BytesIO(b"video"), "demo.mp4")},
                       content_type="multipart/form-data").status_code == 200
    assert engine.requested[-1][0] == "file"
    assert client.post("/api/stop").json["ok"]
    assert client.post("/api/clear").json["ok"] and engine.cleared


def test_flask_demo_library_runs_a_local_clip_through_the_engine(monkeypatch, tmp_path):
    class EngineStub:
        def __init__(self):
            self.requested = []

        def request(self, source):
            self.requested.append(source)

    demo_dir = tmp_path / "demo_clips"
    demo_dir.mkdir()
    clip = demo_dir / "hello.mov"
    clip.write_bytes(b"licensed demo bytes")
    (demo_dir / "_unknown.mov").write_bytes(b"reject examples are not vocabulary")
    engine = EngineStub()
    monkeypatch.setattr(web_app, "ENGINE", engine)
    monkeypatch.setattr(web_app, "LABELS", ["hello", "_unknown", "_idle"])
    monkeypatch.setattr(web_app, "DEMO_DIR", str(demo_dir))
    client = web_app.app.test_client()

    assert client.get("/api/demos").json == {"demos": [{"filename": "hello.mov", "sign": "hello"}]}
    assert client.post("/api/demo", json={"filename": "hello.mov"}).json["ok"]
    assert engine.requested[-1] == ("file", str(clip.resolve()))
    assert client.post("/api/demo", json={"filename": "../hello.mov"}).status_code == 404
    assert client.post("/api/demo", json={"filename": None}).status_code == 404


def test_feature_cache_reuses_extraction(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"test")
    calls = []
    sequence = np.ones((30, 132), dtype=np.float32)
    monkeypatch.setattr(extract, "clip_to_sequence",
                        lambda tracker, path: (calls.append(path) or sequence, 0.9, 1.4, ""))
    cache = tmp_path / "cache"
    a = extract.load_or_extract(None, video, cache)
    b = extract.load_or_extract(None, video, cache)
    assert len(calls) == 1
    assert not a[4] and b[4]
    assert np.array_equal(a[0], b[0])


def test_extractor_uses_manifest_provenance_and_splits_idle_signers(tmp_path, monkeypatch):
    imported = tmp_path / "imported" / "videos"
    (imported / "hello").mkdir(parents=True)
    selected = imported / "hello" / "sample.mp4"
    selected.write_bytes(b"selected")
    # This stale file is intentionally absent from the manifest and must not leak in.
    stale = imported / "other" / "stale.mp4"
    stale.parent.mkdir()
    stale.write_bytes(b"stale")
    manifest_path = tmp_path / "imported" / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "signer", "split", "source", "path", "source_dataset"])
        writer.writeheader()
        writer.writerow({"label": "hello", "signer": "signer_01", "split": "test",
                         "source": "Agreement/Signer_01_1.mov", "path": "videos/hello/sample.mp4",
                         "source_dataset": "eKitabu"})
    (manifest_path.parent / "summary.json").write_text(json.dumps({
        "source_dataset": "eKitabu", "source_url": "https://example.test/dataset",
        "license": "review required", "selected_signs": ["hello"],
        "imported_counts": {"hello": 1}, "official_splits_preserved": ["test"]}), encoding="utf-8")
    idle = tmp_path / "local" / "_idle"
    idle.mkdir(parents=True)
    for signer in ("amina", "baraka", "chebet"):
        (idle / f"{signer}_clip.mp4").write_bytes(signer.encode())

    class TrackerStub:
        def close(self):
            pass

    sequence = np.ones((30, 132), dtype=np.float32)
    monkeypatch.setattr(extract, "HandTracker", TrackerStub)
    monkeypatch.setattr(extract, "load_or_extract", lambda *args: (sequence, .9, 1.2, "", False))
    output = tmp_path / "dataset.npz"
    extract.extract_dataset(imported, output, str(manifest_path), str(tmp_path / "cache"), str(idle))
    data = np.load(output, allow_pickle=False)
    assert data["X"].shape == (4, 30, 132)
    assert set(data["source_datasets"]) == {"eKitabu", "local recordings"}
    provenance = json.loads(str(data["source_provenance"]))
    assert provenance["source_url"] == "https://example.test/dataset"
    assert provenance["license"] == "review required"
    idle_rows = data["y"] == "_idle"
    assert set(data["splits"][idle_rows]) == {"train", "val", "test"}
    assert set(data["signers"][idle_rows]) == {"amina", "baraka", "chebet"}
    assert "stale.mp4" not in " ".join(data["files"])


def test_load_model_checks_input_output_and_optional_metadata(monkeypatch, tmp_path):
    (tmp_path / "sign_model.keras").write_bytes(b"model placeholder")
    (tmp_path / "labels.json").write_text(json.dumps(["hello", "_idle"]), encoding="utf-8")
    (tmp_path / "model_metadata.json").write_text(json.dumps({
        "sequence_length": 30, "features_per_frame": 132, "temperature": 1.5}), encoding="utf-8")

    class Model:
        input_shape = (None, 30, 132)
        output_shape = (None, 2)

        def __call__(self, batch, training=False):
            return np.asarray([[0.5, 0.5]], dtype=np.float32)

    model = Model()
    fake_tf = types.SimpleNamespace(keras=types.SimpleNamespace(
        models=types.SimpleNamespace(load_model=lambda path: model)))
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    monkeypatch.setattr(web_app, "HERE", str(tmp_path))
    loaded, labels, temperature = web_app.load_model()
    assert loaded is model and labels == ["hello", "_idle"] and temperature == 1.5

    model.input_shape = (None, 64, 225)
    with pytest.raises(RuntimeError, match="Incompatible model"):
        web_app.load_model()


def test_training_notebook_contains_signer_split_and_overlap_guard():
    notebook = json.loads((ROOT / "train_colab.ipynb").read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "GroupShuffleSplit" in source
    assert "signer overlap" in source
    assert "assert not overlap" in source


def test_training_notebook_group_split_keeps_signers_disjoint():
    sklearn = pytest.importorskip("sklearn")
    import collections
    import warnings
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    notebook = json.loads((ROOT / "train_colab.ipynb").read_text(encoding="utf-8"))
    split_cell = "".join(notebook["cells"][4]["source"])
    X, y, signers = [], [], []
    for signer_number in range(8):
        for label in range(2):
            for _ in range(2):
                X.append([signer_number, label])
                y.append(label)
                signers.append(f"signer_{signer_number}")
    namespace = {"np": np, "warnings": warnings, "GroupShuffleSplit": GroupShuffleSplit,
                 "train_test_split": train_test_split, "collections": collections,
                 "X": np.asarray(X), "y": np.asarray(y),
                 "y_text": np.asarray(["hello" if value == 0 else "help" for value in y]),
                 "signers": np.asarray(signers), "splits": np.full(len(X), ""),
                 "SEED": 42}
    exec(compile(split_cell, "train_colab.ipynb:split-cell", "exec"), namespace)
    sets = [set(namespace["signers"][namespace[key]]) for key in ("train_idx", "val_idx", "test_idx")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
