"""Live hand tracking preview (Phase 1): webcam + MediaPipe Hand Landmarker + overlay.

The HUD shows three separate numbers so a low FPS can be traced to its cause:
  cam    - frames per second delivered by the camera itself
  proc   - frames per second processed (tracking + drawing)
  infer  - average hand tracking time per frame

Usage:
    python scripts/hand_tracking_preview.py
    python scripts/hand_tracking_preview.py --num-hands 1 --backend msmf --no-mirror
Keys: q or Esc to quit.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import deque
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webcam_preview import add_camera_arguments, open_camera  # noqa: E402  (same folder)

from backend.app.capture.camera import CameraCapture  # noqa: E402
from backend.app.vision.hand_tracker import HandTracker  # noqa: E402
from backend.app.vision.overlay import draw_hands  # noqa: E402

log = logging.getLogger("hand_tracking_preview")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_camera_arguments(ap)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "hand_landmarker.task")
    ap.add_argument("--num-hands", type=int, default=2)
    ap.add_argument("--min-confidence", type=float, default=0.5, help="detection/presence/tracking threshold")
    ap.add_argument("--no-mirror", action="store_true", help="do not flip the displayed image horizontally")
    ap.add_argument("--max-failures", type=int, default=30)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        tracker = HandTracker(
            args.model,
            num_hands=args.num_hands,
            min_detection_confidence=args.min_confidence,
            min_presence_confidence=args.min_confidence,
            min_tracking_confidence=args.min_confidence,
        )
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    try:
        cap = open_camera(args.index, args.backend, args.width, args.height, args.fps, None if args.fourcc.lower() == "auto" else args.fourcc, args.exposure)
    except (RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        tracker.close()
        return 1

    capture = CameraCapture(cap, max_consecutive_failures=args.max_failures)
    capture.start()
    loop_times: deque[float] = deque(maxlen=60)
    infer_ms: deque[float] = deque(maxlen=60)
    last_seq, dropped = 0, 0
    try:
        while True:
            item = capture.read(last_seq, timeout=1.0)
            if item is None:
                if capture.error:
                    log.error("Camera stopped: %s", capture.error)
                    return 1
                log.warning("No new frame for 1 s")
                continue
            raw, seq = item
            if last_seq:
                dropped += seq - last_seq - 1
            last_seq = seq

            # Detect on the raw frame: handedness labels are only correct for a non-mirrored image.
            t0 = time.perf_counter()
            hands = tracker.detect(raw)
            infer_ms.append((time.perf_counter() - t0) * 1000)

            # Mirror for display only (selfie view): flip the image and the landmarks together.
            if args.no_mirror:
                view = raw.copy()
            else:
                view = cv2.flip(raw, 1)
                hands = [h.mirrored_horizontally() for h in hands]
            draw_hands(view, hands)

            loop_times.append(time.perf_counter())
            proc_fps = (len(loop_times) - 1) / (loop_times[-1] - loop_times[0]) if len(loop_times) > 1 else 0.0
            status = f"{len(hands)} hand(s)" if hands else "no hand"
            cv2.putText(
                view,
                f"cam {capture.capture_fps:.1f} | proc {proc_fps:.1f} FPS | infer {sum(infer_ms) / len(infer_ms):.1f} ms",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(view, f"{status} | dropped {dropped}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("GestureVision - hand tracking (q to quit)", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.stop()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
