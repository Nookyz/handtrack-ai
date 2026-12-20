"""Crash-safe writer for one recording session (dataset/raw/<session_id>.csv)."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from types import TracebackType

from backend.app.vision.hand_tracker import HandDetection
from backend.app.vision.preprocessing import normalize_landmarks
from training.dataset_schema import (
    LABELS,
    detection_to_row,
    make_sample_id,
    raw_columns,
    validate_session_id,
)


class SessionWriter:
    """Appends samples to a raw session file, flushing every row, and tracks per-class counts.

    Samples are grouped in "bursts" (one recording start/stop). The last burst of this run can be undone.
    An existing file with the same session id is resumed: counts and the next sample index continue from it.
    """

    def __init__(self, path: Path, session_id: str) -> None:
        validate_session_id(session_id)
        self._path = Path(path)
        self.session_id = session_id
        self.counts: dict[str, int] = {label: 0 for label in LABELS}
        self._next_index = 0
        self._bursts: list[list[tuple[str, str]]] = []
        self._current: list[tuple[str, str]] = []

        is_new = not self._path.exists() or self._path.stat().st_size == 0
        self._created = is_new
        if is_new:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._load_existing()
        self._open_append(write_header=is_new)

    def _load_existing(self) -> None:
        with open(self._path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != raw_columns():
                raise ValueError(
                    f"{self._path} has a different column layout than the current schema; use another session id"
                )
            for row in reader:
                try:
                    index = int(row["sample_id"].rsplit("-", 1)[1])
                except (IndexError, ValueError) as exc:
                    raise ValueError(
                        f"{self._path}: malformed sample_id {row['sample_id']!r}"
                    ) from exc
                self._next_index = max(self._next_index, index + 1)
                if row["label"] in self.counts:
                    self.counts[row["label"]] += 1

    def _open_append(self, write_header: bool) -> None:
        self._file = open(self._path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file, fieldnames=raw_columns(), lineterminator="\n"
        )
        if write_header:
            self._writer.writeheader()
            self._file.flush()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def add_detection(
        self,
        hand: HandDetection,
        label: str,
        timestamp_ms: int,
        frame_size: tuple[int, int],
    ) -> str:
        """Validate and append one sample. Raises ValueError (nothing is written) for a bad label or unusable hand."""
        normalize_landmarks(
            hand.landmarks, frame_size, hand.handedness
        )  # rejects degenerate or malformed hands
        sample_id = make_sample_id(self.session_id, self._next_index)
        row = detection_to_row(
            hand, label, self.session_id, sample_id, timestamp_ms, frame_size
        )
        self._writer.writerow(row)
        self._file.flush()
        self._next_index += 1
        self.counts[label] += 1
        self._current.append((sample_id, label))
        return sample_id

    def end_burst(self) -> int:
        """Close the current burst. Returns how many samples it holds."""
        n = len(self._current)
        if n:
            self._bursts.append(self._current)
            self._current = []
        return n

    def undo_last_burst(self) -> int:
        """Remove the most recent burst of this run from the file. Returns the number of removed samples."""
        self.end_burst()
        if not self._bursts:
            return 0
        burst = self._bursts.pop()
        remove = {sample_id for sample_id, _ in burst}
        self._file.close()  # required on Windows before replacing the file
        tmp = self._path.with_suffix(".tmp")
        with (
            open(self._path, newline="", encoding="utf-8") as src,
            open(tmp, "w", newline="", encoding="utf-8") as dst,
        ):
            writer = csv.DictWriter(dst, fieldnames=raw_columns(), lineterminator="\n")
            writer.writeheader()
            for row in csv.DictReader(src):
                if row["sample_id"] not in remove:
                    writer.writerow(row)
        os.replace(tmp, self._path)
        self._open_append(write_header=False)
        for _, label in burst:
            self.counts[label] -= 1
        return len(burst)

    def close(self) -> None:
        self.end_burst()
        if not self._file.closed:
            self._file.close()
        if self._created and self.total == 0:
            self._path.unlink(
                missing_ok=True
            )  # do not leave empty session files behind

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
