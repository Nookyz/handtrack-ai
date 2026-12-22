"""Validate raw dataset files (Phase 1).

Usage:
    python training/validate_dataset.py                    # all files in dataset/raw
    python training/validate_dataset.py path/to/a.csv ...  # specific files
Exit code 1 if any error is found. Warnings do not fail the check.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.vision.preprocessing import normalize_landmarks  # noqa: E402
from training.dataset_schema import LABELS, landmark_columns, raw_columns  # noqa: E402

ERROR, WARNING = "error", "warning"
_SAMPLE_ID_RE = re.compile(r"^(?P<session>.+)-(?P<index>\d{6,})$")
_LM, _WLM = landmark_columns(), landmark_columns(world=True)
_META = ["sample_id", "session_id", "timestamp_ms", "label", "handedness", "hand_score", "frame_width", "frame_height"]


@dataclass(frozen=True)
class Issue:
    severity: str
    file: str
    line: int | None
    code: str
    message: str


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)
    rows: int = 0
    files: int = 0
    clean_counts: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == WARNING]


def _floats(row: dict, columns: list[str]) -> tuple[np.ndarray | None, str | None]:
    values = []
    for col in columns:
        try:
            values.append(float(row[col]))
        except (TypeError, ValueError):
            return None, f"missing or non-numeric value in {col}"
    arr = np.array(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None, "NaN or infinite landmark value"
    return arr, None


def _check_row(row: dict, stem: str) -> tuple[list[tuple[str, str, str]], np.ndarray | None]:
    """Return (issues as (severity, code, message), image landmarks (21, 3) or None)."""
    if None in row:
        return [(ERROR, "extra_fields", "row has more fields than the header")], None
    missing = [c for c in _META if row.get(c) in (None, "")]
    if missing:
        return [(ERROR, "missing_value", f"empty metadata: {', '.join(missing)}")], None

    out: list[tuple[str, str, str]] = []
    if row["label"] not in LABELS:
        out.append((ERROR, "unknown_label", f"label {row['label']!r} is not one of {', '.join(LABELS)}"))
    if row["handedness"] not in ("Left", "Right"):
        out.append((ERROR, "bad_handedness", f"handedness {row['handedness']!r} is not Left or Right"))
    try:
        score = float(row["hand_score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError
    except ValueError:
        out.append((ERROR, "bad_score", f"hand_score {row['hand_score']!r} is not a number in [0, 1]"))
    try:
        width, height, ts = int(row["frame_width"]), int(row["frame_height"]), int(row["timestamp_ms"])
        if width <= 0 or height <= 0 or ts < 0:
            raise ValueError
    except ValueError:
        out.append((ERROR, "bad_frame_or_time", "frame_width/frame_height must be positive integers and timestamp_ms >= 0"))
        width = height = 0
    match = _SAMPLE_ID_RE.match(row["sample_id"])
    if not match or match["session"] != row["session_id"]:
        out.append((ERROR, "bad_sample_id", f"sample_id {row['sample_id']!r} does not match '<session_id>-<index>'"))
    if row["session_id"] != stem:
        out.append((ERROR, "session_mismatch", f"session_id {row['session_id']!r} differs from the file name {stem!r}"))

    lm, err = _floats(row, _LM)
    if err:
        out.append((ERROR, "bad_landmarks", err))
        return out, None
    _, werr = _floats(row, _WLM)
    if werr:
        out.append((ERROR, "bad_world_landmarks", werr))
    points = lm.reshape(21, 3)
    if width > 0 and height > 0:
        try:
            normalize_landmarks(points, (width, height), row["handedness"])
        except ValueError as exc:
            out.append((ERROR, "unnormalizable", str(exc)))
    if ((points[:, :2] < 0) | (points[:, :2] > 1)).any():
        out.append((WARNING, "landmarks_outside_frame", "part of the hand is outside the frame"))
    return out, points


def validate_files(paths: list[Path], min_per_class: int = 100) -> Report:
    report = Report()
    seen_ids: dict[str, tuple[str, int]] = {}
    seen_content: dict[tuple, tuple[str, str, int]] = {}

    def add(sev: str, file: str, line: int | None, code: str, msg: str) -> None:
        report.issues.append(Issue(sev, file, line, code, msg))

    if not paths:
        add(ERROR, "-", None, "no_files", "no raw CSV files found")
        return report

    for path in paths:
        report.files += 1
        name = path.name
        try:
            f = open(path, newline="", encoding="utf-8")
        except OSError as exc:
            add(ERROR, name, None, "unreadable", str(exc))
            continue
        with f:
            reader = csv.DictReader(f)
            if reader.fieldnames != raw_columns():
                add(ERROR, name, 1, "bad_header", "columns differ from the current schema (training/dataset_schema.py)")
                continue
            for row in reader:
                line = reader.line_num
                report.rows += 1
                problems, points = _check_row(row, path.stem)
                for sev, code, msg in problems:
                    add(sev, name, line, code, msg)
                has_error = any(sev == ERROR for sev, _, _ in problems)

                sid = row.get("sample_id") or ""
                if sid in seen_ids:
                    first = seen_ids[sid]
                    add(ERROR, name, line, "duplicate_sample_id", f"{sid} already used in {first[0]} line {first[1]}")
                    has_error = True
                else:
                    seen_ids[sid] = (name, line)

                if points is not None:
                    key = (row["session_id"], tuple(np.round(points, 5).ravel()))
                    if key in seen_content:
                        other_label, other_file, other_line = seen_content[key]
                        if other_label != row["label"]:
                            add(
                                ERROR,
                                name,
                                line,
                                "conflicting_labels",
                                f"identical landmarks labeled {other_label!r} in {other_file} line {other_line} and {row['label']!r} here",
                            )
                            has_error = True
                        else:
                            add(WARNING, name, line, "duplicate_landmarks", f"identical landmarks as {other_file} line {other_line}")
                    else:
                        seen_content[key] = (row["label"], name, line)

                if not has_error:
                    report.clean_counts[row["session_id"]][row["label"]] += 1

    totals = {label: sum(counts.get(label, 0) for counts in report.clean_counts.values()) for label in LABELS}
    for label, n in totals.items():
        if n == 0:
            add(WARNING, "-", None, "missing_class", f"no valid samples for {label!r}")
        elif n < min_per_class:
            add(WARNING, "-", None, "few_samples", f"{label!r} has only {n} valid samples (recommended at least {min_per_class})")
    if len(report.clean_counts) < 3:
        add(WARNING, "-", None, "few_sessions", f"{len(report.clean_counts)} session(s) with valid samples; a train/val/test split by session needs at least 3")
    return report


def format_report(report: Report, max_examples: int = 3) -> str:
    lines = [f"Checked {report.files} file(s), {report.rows} row(s)."]
    if report.clean_counts:
        width = max(len(s) for s in report.clean_counts) + 2
        lines.append("\nValid samples per session and class:")
        lines.append(f"{'session':<{width}}" + "".join(f"{label:>11}" for label in LABELS) + f"{'total':>8}")
        for session in sorted(report.clean_counts):
            counts = report.clean_counts[session]
            lines.append(f"{session:<{width}}" + "".join(f"{counts.get(label, 0):>11}" for label in LABELS) + f"{sum(counts.values()):>8}")
        totals = [sum(c.get(label, 0) for c in report.clean_counts.values()) for label in LABELS]
        lines.append(f"{'TOTAL':<{width}}" + "".join(f"{t:>11}" for t in totals) + f"{sum(totals):>8}")

    groups: dict[tuple[str, str], list[Issue]] = defaultdict(list)
    for issue in report.issues:
        groups[(issue.severity, issue.code)].append(issue)
    for (severity, code), items in sorted(groups.items(), key=lambda kv: (kv[0][0] != ERROR, kv[0][1])):
        lines.append(f"\n[{severity.upper()}] {code} x{len(items)}")
        for it in items[:max_examples]:
            where = f"{it.file}:{it.line}" if it.line else it.file
            lines.append(f"  {where}  {it.message}")
        if len(items) > max_examples:
            lines.append(f"  ... and {len(items) - max_examples} more")
    lines.append(f"\nRESULT: {len(report.errors)} error(s), {len(report.warnings)} warning(s). " + ("Fix the errors above." if report.errors else "No errors."))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="raw CSV files (default: dataset/raw/*.csv)")
    ap.add_argument("--min-per-class", type=int, default=100)
    args = ap.parse_args()
    paths = args.paths or sorted((ROOT / "dataset" / "raw").glob("*.csv"))
    report = validate_files(paths, args.min_per_class)
    print(format_report(report))
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
