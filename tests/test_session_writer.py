import csv

import numpy as np
import pytest

from backend.app.vision.hand_tracker import HandDetection
from training.dataset_schema import raw_columns
from training.session_writer import SessionWriter

SIZE = (640, 480)


def _hand(seed: int = 0, degenerate: bool = False) -> HandDetection:
    rng = np.random.default_rng(seed)
    lm = (
        np.full((21, 3), 0.5, dtype=np.float32)
        if degenerate
        else rng.uniform(0.2, 0.8, (21, 3)).astype(np.float32)
    )
    return HandDetection(
        "Right", 0.95, lm, rng.uniform(-0.1, 0.1, (21, 3)).astype(np.float32)
    )


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_new_file_has_header_and_rows_are_flushed_immediately(tmp_path):
    path = tmp_path / "raw" / "s1.csv"
    w = SessionWriter(path, "s1")
    assert w.add_detection(_hand(), "fist", 10, SIZE) == "s1-000000"
    assert w.add_detection(_hand(1), "peace", 43, SIZE) == "s1-000001"
    rows = _rows(
        path
    )  # read while the writer is still open: nothing is lost on a crash
    assert [r["label"] for r in rows] == ["fist", "peace"]
    assert w.counts["fist"] == 1 and w.counts["peace"] == 1 and w.total == 2
    w.close()


def test_invalid_label_and_degenerate_hand_write_nothing(tmp_path):
    with SessionWriter(tmp_path / "s.csv", "s") as w:
        with pytest.raises(ValueError):
            w.add_detection(_hand(), "wave", 0, SIZE)
        with pytest.raises(ValueError, match="degenerate"):
            w.add_detection(_hand(degenerate=True), "fist", 0, SIZE)
        assert w.total == 0
        assert (
            w.add_detection(_hand(), "fist", 0, SIZE) == "s-000000"
        )  # index was not consumed
    assert len(_rows(tmp_path / "s.csv")) == 1


def test_resume_continues_counts_and_indices(tmp_path):
    path = tmp_path / "s.csv"
    with SessionWriter(path, "s") as w:
        for i in range(3):
            w.add_detection(_hand(i), "fist", i, SIZE)
    with SessionWriter(path, "s") as w:
        assert w.counts["fist"] == 3
        assert w.add_detection(_hand(9), "rock", 99, SIZE) == "s-000003"
    rows = _rows(path)
    assert len(rows) == 4 and len({r["sample_id"] for r in rows}) == 4


def test_undo_removes_only_the_last_burst_and_never_reuses_ids(tmp_path):
    path = tmp_path / "s.csv"
    with SessionWriter(path, "s") as w:
        w.add_detection(_hand(0), "fist", 0, SIZE)
        w.add_detection(_hand(1), "fist", 1, SIZE)
        assert w.end_burst() == 2
        w.add_detection(_hand(2), "peace", 2, SIZE)
        w.add_detection(_hand(3), "peace", 3, SIZE)
        assert w.undo_last_burst() == 2
        assert w.counts["peace"] == 0 and w.counts["fist"] == 2
        assert [r["sample_id"] for r in _rows(path)] == ["s-000000", "s-000001"]
        assert (
            w.add_detection(_hand(4), "rock", 4, SIZE) == "s-000004"
        )  # the file keeps working after the rewrite
        assert w.undo_last_burst() == 1
        assert w.undo_last_burst() == 2
        assert w.undo_last_burst() == 0
        assert _rows(path) == []


def test_undo_does_not_touch_samples_from_earlier_runs(tmp_path):
    path = tmp_path / "s.csv"
    with SessionWriter(path, "s") as w:
        w.add_detection(_hand(0), "fist", 0, SIZE)
    with SessionWriter(path, "s") as w:
        assert w.undo_last_burst() == 0
    assert len(_rows(path)) == 1


def test_resume_with_other_column_layout_is_rejected(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="column layout"):
        SessionWriter(path, "s")


def test_header_matches_schema(tmp_path):
    with SessionWriter(tmp_path / "s.csv", "s"):
        with open(tmp_path / "s.csv", newline="", encoding="utf-8") as f:
            assert next(csv.reader(f)) == raw_columns()


def test_empty_new_session_file_is_removed_on_close(tmp_path):
    SessionWriter(tmp_path / "s.csv", "s").close()
    assert not (tmp_path / "s.csv").exists()


def test_resumed_file_is_kept_even_if_nothing_new_is_added(tmp_path):
    with SessionWriter(tmp_path / "s.csv", "s") as w:
        w.add_detection(_hand(), "fist", 0, SIZE)
    SessionWriter(tmp_path / "s.csv", "s").close()
    assert (tmp_path / "s.csv").exists()


@pytest.mark.parametrize("bad", ["", "../x", "a b", "a/b", "-x", "x" * 65])
def test_invalid_session_id_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="session id"):
        SessionWriter(tmp_path / "s.csv", bad)
