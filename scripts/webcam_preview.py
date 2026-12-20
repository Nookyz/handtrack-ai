"""Webcam preview (Phase 0): verifies capture works and shows measured FPS.

Usage:
    python scripts/webcam_preview.py
    python scripts/webcam_preview.py --index 1 --backend msmf --width 1280 --height 720
Keys: q or Esc to quit.
"""

from __future__ import annotations

import argparse
import logging
import platform
import time
from collections import deque

import cv2

log = logging.getLogger("webcam_preview")


def backend_id(name: str) -> int:
    table = {
        "any": cv2.CAP_ANY,
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
    }
    return table[name]


def open_camera(
    index: int, backend: str, width: int, height: int, fps: int
) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, backend_id(backend))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open camera index {index} with backend '{backend}'."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # best effort: keep the latest frame
    return cap


def main() -> int:
    default_backend = "dshow" if platform.system() == "Windows" else "any"
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument(
        "--backend", choices=["any", "dshow", "msmf"], default=default_backend
    )
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument(
        "--max-failures",
        type=int,
        default=30,
        help="consecutive read failures before exit",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        cap = open_camera(args.index, args.backend, args.width, args.height, args.fps)
    except RuntimeError as exc:
        log.error(
            "%s Try --backend msmf, another --index, or close other apps using the camera.",
            exc,
        )
        return 1

    log.info(
        "Requested %dx%d@%d, driver reports %dx%d@%.1f",
        args.width,
        args.height,
        args.fps,
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        cap.get(cv2.CAP_PROP_FPS),
    )

    stamps: deque[float] = deque(maxlen=60)
    failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                log.warning("Frame read failed (%d/%d)", failures, args.max_failures)
                if failures >= args.max_failures:
                    log.error("Too many consecutive failures; stopping.")
                    return 1
                continue
            failures = 0

            now = time.perf_counter()
            stamps.append(now)
            fps = (
                (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
            )
            h, w = frame.shape[:2]
            cv2.putText(
                frame,
                f"{w}x{h}  {fps:.1f} FPS (measured)",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("GestureVision - webcam preview (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
