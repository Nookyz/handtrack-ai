"""Live gesture recognition (Phase 2): webcam + hand tracking + trained MLP + smoothing.

Usage:
    python scripts/gesture_preview.py                             # newest model in models/
    python scripts/gesture_preview.py --model models/<name> --threshold 0.85 --window 10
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

from webcam_preview import add_camera_arguments, open_camera  # noqa: E402

from backend.app.capture.camera import CameraCapture  # noqa: E402
from backend.app.vision.classifier import GestureClassifier  # noqa: E402
from backend.app.vision.hand_tracker import HandTracker  # noqa: E402
from backend.app.vision.inference import UNKNOWN, GestureRecognizer, latest_model  # noqa: E402
from backend.app.vision.overlay import draw_hands, draw_label  # noqa: E402

log = logging.getLogger("gesture_preview")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  add_camera_arguments(ap)
  ap.add_argument("--model", type=Path, help="artifact folder (default: newest in models/)")
  ap.add_argument("--hand-model", type=Path, default=ROOT / "models" / "hand_landmarker.task")
  ap.add_argument("--threshold", type=float, help="override the confidence threshold stored with the model")
  ap.add_argument("--window", type=int, default=7, help="frames used for the majority vote (1 = no smoothing)")
  ap.add_argument("--num-hands", type=int, default=2)
  ap.add_argument("--no-mirror", action="store_true")
  args = ap.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

  model_dir = args.model or latest_model(ROOT / "models")
  if model_dir is None:
    log.error("No trained model in models/. Run: python training/train.py")
    return 1
  try:
    classifier = GestureClassifier(model_dir, args.threshold)
    recognizer = GestureRecognizer(classifier, window=args.window)
    tracker = HandTracker(args.hand_model, num_hands=args.num_hands)
  except (OSError, ValueError, KeyError) as exc:
    log.error("%s", exc)
    return 1
  try:
    cap = open_camera(args.index, args.backend, args.width, args.height, args.fps, None if args.fourcc.lower() == "auto" else args.fourcc, args.exposure)
  except (RuntimeError, ValueError) as exc:
    log.error("%s", exc)
    tracker.close()
    return 1
  log.info("Model %s, threshold %.2f, window %d", model_dir.name, classifier.threshold, args.window)

  capture = CameraCapture(cap)
  capture.start()
  loop_times: deque[float] = deque(maxlen=60)
  work_ms: deque[float] = deque(maxlen=60)
  last_seq = 0
  try:
    while True:
      item = capture.read(last_seq, timeout=1.0)
      if item is None:
        if capture.error:
          log.error("Camera stopped: %s", capture.error)
          return 1
        continue
      raw, last_seq = item
      height, width = raw.shape[:2]

      t0 = time.perf_counter()
      gestures = recognizer.process(tracker.detect(raw), (width, height))
      work_ms.append((time.perf_counter() - t0) * 1000)

      view = raw.copy() if args.no_mirror else cv2.flip(raw, 1)
      for gesture in gestures:
        hand = gesture.hand if args.no_mirror else gesture.hand.mirrored_horizontally()
        draw_hands(view, [hand])
        draw_label(view, hand, gesture.label if gesture.label == UNKNOWN else f"{gesture.label} {gesture.confidence:.0%}")

      loop_times.append(time.perf_counter())
      fps = (len(loop_times) - 1) / (loop_times[-1] - loop_times[0]) if len(loop_times) > 1 else 0.0
      cv2.putText(
        view,
        f"cam {capture.capture_fps:.0f} | proc {fps:.0f} FPS | {sum(work_ms) / len(work_ms):.1f} ms",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
      )
      cv2.imshow("GestureVision - recognition (q to quit)", view)
      if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break
  finally:
    capture.stop()
    tracker.close()
    cv2.destroyAllWindows()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
