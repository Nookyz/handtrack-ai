"""Webcam preview (Phase 0): verifies capture works and shows measured FPS.

Usage:
    python scripts/webcam_preview.py
    python scripts/webcam_preview.py --index 1 --backend msmf --width 1280 --height 720
    python scripts/webcam_preview.py --fourcc auto        # let the driver choose the pixel format
    python scripts/webcam_preview.py --exposure -6        # experimental manual exposure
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
    table = {"any": cv2.CAP_ANY, "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY), "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)}
    return table[name]


def fourcc_code(text: str) -> int:
    """Four-character pixel format code, e.g. 'MJPG' or 'YUY2'."""
    if len(text) != 4:
        raise ValueError(f"fourcc must be 4 characters, got {text!r}")
    a, b, c, d = (ord(ch) for ch in text)
    return a | (b << 8) | (c << 16) | (d << 24)


def fourcc_text(code: int) -> str:
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))


def open_camera(index: int, backend: str, width: int, height: int, fps: int, fourcc: str | None = "MJPG", exposure: float | None = None) -> cv2.VideoCapture:
    """Open a camera and request a mode. The driver may ignore requests; check the logged values."""
    cap = cv2.VideoCapture(index, backend_id(backend))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open camera index {index} with backend '{backend}'.")
    if fourcc:  # set the pixel format first: it decides which resolution/fps combinations exist
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_code(fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # best effort: keep the latest frame
    if exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # DirectShow/V4L convention: 0.25 = manual
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    log.info(
        "Requested %s %dx%d@%d, driver reports %s %dx%d@%.1f",
        fourcc or "auto",
        width,
        height,
        fps,
        fourcc_text(int(cap.get(cv2.CAP_PROP_FOURCC))),
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        cap.get(cv2.CAP_PROP_FPS),
    )
    if exposure is not None:
        log.info(
            "Exposure requested %.1f, driver reports %.1f (auto_exposure=%.2f)", exposure, cap.get(cv2.CAP_PROP_EXPOSURE), cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        )
    return cap


def add_camera_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--index", type=int, default=0)
    # MSMF gives the full 30 FPS on the Logitech C310; DirectShow was stuck at ~15 FPS in our tests.
    ap.add_argument("--backend", choices=["any", "dshow", "msmf"], default="msmf" if platform.system() == "Windows" else "any")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--fourcc", default="MJPG", help="pixel format request (MJPG, YUY2, ...) or 'auto' to skip")
    ap.add_argument("--exposure", type=float, default=None, help="experimental manual exposure (DirectShow: log2 seconds, e.g. -6)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_arguments(ap)
    ap.add_argument("--max-failures", type=int, default=30, help="consecutive read failures before exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        cap = open_camera(args.index, args.backend, args.width, args.height, args.fps, None if args.fourcc.lower() == "auto" else args.fourcc, args.exposure)
    except (RuntimeError, ValueError) as exc:
        log.error("%s Try --backend msmf, another --index, or close other apps using the camera.", exc)
        return 1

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

            stamps.append(time.perf_counter())
            fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
            h, w = frame.shape[:2]
            cv2.putText(frame, f"{w}x{h}  {fps:.1f} FPS (measured)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("GestureVision - webcam preview (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
