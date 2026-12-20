"""Download the MediaPipe Hand Landmarker model into models/ (git-ignored)."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEFAULT = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=DEFAULT)
    ap.add_argument(
        "--force", action="store_true", help="re-download if the file exists"
    )
    args = ap.parse_args()

    if args.output.exists() and not args.force:
        print(
            f"Already exists: {args.output} ({args.output.stat().st_size} bytes). Use --force to replace."
        )
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".part")
    try:
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 16):
                f.write(chunk)
        if tmp.stat().st_size < 1_000_000:
            raise RuntimeError(
                f"Downloaded file is suspiciously small ({tmp.stat().st_size} bytes)."
            )
        tmp.replace(args.output)
    except Exception as exc:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
