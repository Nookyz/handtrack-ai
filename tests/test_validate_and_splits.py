import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.app.vision.hand_tracker import HandDetection
from training.dataset_schema import LABELS, raw_columns
from training.session_writer import SessionWriter
from training.splits import class_coverage, split_sessions
from training.validate_dataset import ERROR, WARNING, format_report, validate_files

SIZE = (640, 480)
ROOT = Path(__file__).resolve().parents[1]


def _hand(seed: int, handedness: str = "Right") -> HandDetection:
    rng = np.random.default_rng(seed)
    return HandDetection(handedness, 0.95, rng.uniform(0.2, 0.8, (21, 3)).astype(np.float32), rng.uniform(-0.1, 0.1, (21, 3)).astype(np.float32))


def _session(directory: Path, session: str, per_label: int = 3, labels=LABELS, seed: int = 0) -> Path:
    path = directory / f"{session}.csv"
    with SessionWriter(path, session) as w:
        for li, label in enumerate(labels):
            for i in range(per_label):
                w.add_detection(_hand(seed + li * 100 + i), label, i, SIZE)
    return path


def _codes(report, severity=None):
    return {i.code for i in report.issues if severity is None or i.severity == severity}


def _rewrite(path: Path, edit) -> None:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    edit(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=raw_columns(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def test_clean_dataset_has_no_errors(tmp_path):
    paths = [_session(tmp_path, f"s{i}", seed=i * 1000) for i in range(3)]
    report = validate_files(paths, min_per_class=3)
    assert report.errors == [] and report.warnings == []
    assert report.rows == 54 and report.clean_counts["s0"]["fist"] == 3
    assert "RESULT: 0 error(s)" in format_report(report)


def test_no_files_is_an_error():
    assert _codes(validate_files([]), ERROR) == {"no_files"}


def test_bad_header_is_reported_and_file_skipped(tmp_path):
    bad = tmp_path / "x.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    assert "bad_header" in _codes(validate_files([bad]), ERROR)


@pytest.mark.parametrize(
    "column,value,code",
    [
        ("label", "wave", "unknown_label"),
        ("handedness", "Middle", "bad_handedness"),
        ("hand_score", "1.7", "bad_score"),
        ("frame_width", "0", "bad_frame_or_time"),
        ("lm5_x", "nan", "bad_landmarks"),
        ("lm5_x", "abc", "bad_landmarks"),
        ("wlm3_y", "inf", "bad_world_landmarks"),
        ("sample_id", "zzz", "bad_sample_id"),
        ("session_id", "other", "session_mismatch"),
        ("timestamp_ms", "", "missing_value"),
    ],
)
def test_corrupted_row_is_detected(tmp_path, column, value, code):
    path = _session(tmp_path, "s0", per_label=1)
    _rewrite(path, lambda rows: rows[0].update({column: value}))
    report = validate_files([path], min_per_class=1)
    assert code in _codes(report, ERROR)
    assert sum(report.clean_counts["s0"].values()) == len(LABELS) - 1  # only the broken row is excluded


def test_degenerate_hand_is_unnormalizable(tmp_path):
    path = _session(tmp_path, "s0", per_label=1)

    def flatten(rows):
        for col in raw_columns()[8:71]:
            rows[0][col] = "0.5"

    _rewrite(path, flatten)
    assert "unnormalizable" in _codes(validate_files([path]), ERROR)


def test_duplicate_sample_id_across_files(tmp_path):
    a = _session(tmp_path, "s0", per_label=1)
    b = tmp_path / "s1.csv"
    _rewrite(a, lambda rows: None)
    with open(a, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["session_id"] = "s1"  # keeps ids pointing at s0 -> duplicates and mismatch
    with open(b, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=raw_columns(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert "duplicate_sample_id" in _codes(validate_files([a, b]), ERROR)


def test_identical_landmarks_warn_or_conflict(tmp_path):
    path = tmp_path / "s0.csv"
    with SessionWriter(path, "s0") as w:
        w.add_detection(_hand(1), "fist", 0, SIZE)
        w.add_detection(_hand(1), "fist", 1, SIZE)
        w.add_detection(_hand(1), "peace", 2, SIZE)
    report = validate_files([path], min_per_class=1)
    assert "duplicate_landmarks" in _codes(report, WARNING)
    assert "conflicting_labels" in _codes(report, ERROR)


def test_partly_outside_frame_warns(tmp_path):
    path = tmp_path / "s0.csv"
    hand = _hand(1)
    hand.landmarks[4, 0] = 1.2
    with SessionWriter(path, "s0") as w:
        w.add_detection(hand, "fist", 0, SIZE)
    report = validate_files([path], min_per_class=1)
    assert "landmarks_outside_frame" in _codes(report, WARNING) and report.errors == []


def test_dataset_level_warnings(tmp_path):
    path = _session(tmp_path, "s0", per_label=2, labels=("fist", "peace"))
    codes = _codes(validate_files([path], min_per_class=5), WARNING)
    assert {"missing_class", "few_samples", "few_sessions"} <= codes


def test_split_is_deterministic_disjoint_and_complete():
    sessions = [f"s{i}" for i in range(10)]
    a, b = split_sessions(sessions, seed=1), split_sessions(sessions, seed=1)
    assert a == b and split_sessions(sessions, seed=2) != a
    flat = a["train"] + a["val"] + a["test"]
    assert sorted(flat) == sorted(sessions) and len(a["test"]) == 2 and len(a["val"]) == 2


@pytest.mark.parametrize("n,expected", [(3, (1, 1, 1)), (4, (2, 1, 1)), (5, (3, 1, 1))])
def test_small_session_counts_keep_every_split_non_empty(n, expected):
    s = split_sessions([f"s{i}" for i in range(n)])
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == expected


def test_split_needs_three_sessions():
    with pytest.raises(ValueError, match="at least 3"):
        split_sessions(["a", "b"])


def test_manual_split_and_errors():
    s = split_sessions(["a", "b", "c", "d"], val_sessions=["b"], test_sessions=["c"])
    assert s == {"train": ["a", "d"], "val": ["b"], "test": ["c"]}
    with pytest.raises(ValueError, match="both"):
        split_sessions(["a", "b", "c"], val_sessions=["a"])
    with pytest.raises(ValueError, match="unknown"):
        split_sessions(["a", "b", "c"], val_sessions=["x"], test_sessions=["a"])
    with pytest.raises(ValueError, match="both val and test"):
        split_sessions(["a", "b", "c", "d"], val_sessions=["a"], test_sessions=["a"])
    with pytest.raises(ValueError, match="no session left"):
        split_sessions(["a", "b", "c"], val_sessions=["a"], test_sessions=["b", "c"])


def test_class_coverage_reports_missing_classes():
    split = {"train": ["a"], "val": ["b"], "test": ["c"]}
    counts = {"a": {label: 5 for label in LABELS}, "b": {"fist": 5}, "c": {label: 5 for label in LABELS}}
    missing = class_coverage(split, counts)
    assert missing["train"] == [] and "open_palm" in missing["val"] and "fist" not in missing["val"]


def test_build_dataset_end_to_end(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    for i in range(3):
        _session(raw, f"s{i}", per_label=2, seed=i * 1000)
    cmd = [sys.executable, str(ROOT / "training" / "build_dataset.py"), "--raw-dir", str(raw), "--out-dir", str(out), "--min-per-class", "1"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    with open(out / "features.csv", newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 36
    split = json.loads((out / "splits.json").read_text(encoding="utf-8"))
    assert sorted(split["train"] + split["val"] + split["test"]) == ["s0", "s1", "s2"]
    # a corrupted raw file must stop the build
    _rewrite(raw / "s0.csv", lambda rows: rows[0].update({"label": "wave"}))
    assert subprocess.run(cmd, capture_output=True, text=True).returncode == 1
