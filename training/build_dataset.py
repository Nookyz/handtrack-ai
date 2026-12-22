"""Build processed features and a session-based split from raw files (Phase 1).

Usage:
    python training/build_dataset.py
    python training/build_dataset.py --seed 7 --val-fraction 0.2 --test-fraction 0.2
    python training/build_dataset.py --val-sessions <id> --test-sessions <id>
Writes dataset/processed/features.csv and dataset/processed/splits.json. Refuses to run if validation finds errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.dataset_schema import feature_row, processed_columns  # noqa: E402
from training.splits import SPLIT_NAMES, class_coverage, split_sessions  # noqa: E402
from training.validate_dataset import format_report, validate_files  # noqa: E402


def _csv_list(text: str | None) -> list[str] | None:
    return [item.strip() for item in text.split(",") if item.strip()] if text else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "dataset" / "raw")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dataset" / "processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--val-sessions", help="comma-separated session ids (use together with --test-sessions)")
    ap.add_argument("--test-sessions", help="comma-separated session ids (use together with --val-sessions)")
    ap.add_argument("--min-per-class", type=int, default=100)
    args = ap.parse_args()

    paths = sorted(args.raw_dir.glob("*.csv"))
    report = validate_files(paths, args.min_per_class)
    print(format_report(report))
    if report.errors:
        print("\nBuild aborted: fix the validation errors first.", file=sys.stderr)
        return 1

    counts = {session: dict(per_label) for session, per_label in report.clean_counts.items()}
    try:
        split = split_sessions(list(counts), args.val_fraction, args.test_fraction, args.seed, _csv_list(args.val_sessions), _csv_list(args.test_sessions))
    except ValueError as exc:
        print(f"\nBuild aborted: {exc}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(args.out_dir / "features.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=processed_columns(), lineterminator="\n")
        writer.writeheader()
        for path in paths:
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    writer.writerow(feature_row(row))
                    n_rows += 1

    missing = class_coverage(split, counts)
    meta = {"seed": args.seed, **split, "missing_classes": {name: m for name, m in missing.items() if m}}
    (args.out_dir / "splits.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {n_rows} rows to {args.out_dir / 'features.csv'}")
    for name in SPLIT_NAMES:
        n = sum(sum(counts[s].values()) for s in split[name])
        print(f"  {name:<5} {n:>6} samples  sessions: {', '.join(split[name])}")
    for name, labels in missing.items():
        if labels:
            print(f"WARNING: split '{name}' has no samples for: {', '.join(labels)}")
    print(f"Split saved to {args.out_dir / 'splits.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
