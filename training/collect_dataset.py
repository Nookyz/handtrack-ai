"""Collect labeled hand landmark samples into dataset/raw/<session_id>.csv (Phase 1).

Usage:
    python training/collect_dataset.py                       # new session named by date and time
    python training/collect_dataset.py --name desk-lamp      # new session with a suffix
    python training/collect_dataset.py --session <id>        # continue an existing session
Keys:
    1-6    choose the gesture (stops recording)      SPACE  start/stop recording
    z      undo the last recording of this run       q/Esc  quit
Only one hand is recorded per sample. Use a new session for every change of place, lighting or person:
train/validation/test are split by session.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from backend.app.capture.camera import CameraCapture  # noqa: E402
from backend.app.vision.hand_tracker import HandTracker  # noqa: E402
from backend.app.vision.overlay import draw_hands  # noqa: E402
from training.dataset_schema import LABELS, validate_session_id  # noqa: E402
from training.session_writer import SessionWriter  # noqa: E402
from webcam_preview import add_camera_arguments, open_camera  # noqa: E402

log = logging.getLogger("collect_dataset")
GREEN, RED, YELLOW, WHITE = (0, 220, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255)


def default_session_id(name: str | None) -> str:
    session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    if name:
        session_id += "-" + re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")
    return session_id


def put(
    frame, text: str, org: tuple[int, int], color=WHITE, scale: float = 0.55
) -> None:
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2 if scale > 0.5 else 1,
        cv2.LINE_AA,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_camera_arguments(ap)
    ap.add_argument(
        "--session", help="full session id; continues the file if it exists"
    )
    ap.add_argument("--name", help="suffix for a new session id (e.g. desk-lamp)")
    ap.add_argument(
        "--model", type=Path, default=ROOT / "models" / "hand_landmarker.task"
    )
    ap.add_argument("--output-dir", type=Path, default=ROOT / "dataset" / "raw")
    ap.add_argument(
        "--target",
        type=int,
        default=300,
        help="samples per class to aim for (shown in the HUD only)",
    )
    ap.add_argument(
        "--interval-ms",
        type=int,
        default=100,
        help="minimum time between saved samples",
    )
    ap.add_argument(
        "--min-score",
        type=float,
        default=0.8,
        help="minimum handedness score to save a sample",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="MediaPipe detection/presence/tracking threshold",
    )
    ap.add_argument(
        "--no-mirror",
        action="store_true",
        help="do not flip the displayed image horizontally",
    )
    ap.add_argument("--max-failures", type=int, default=30)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    session_id = args.session or default_session_id(args.name)
    try:
        validate_session_id(session_id)
    except ValueError as exc:
        log.error("%s", exc)
        return 1
    try:
        tracker = HandTracker(
            args.model,
            num_hands=1,
            min_detection_confidence=args.min_confidence,
            min_presence_confidence=args.min_confidence,
            min_tracking_confidence=args.min_confidence,
        )
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    try:
        cap = open_camera(
            args.index,
            args.backend,
            args.width,
            args.height,
            args.fps,
            None if args.fourcc.lower() == "auto" else args.fourcc,
            args.exposure,
        )
    except (RuntimeError, ValueError) as exc:
        log.error("%s", exc)
        tracker.close()
        return 1
    try:
        writer = SessionWriter(args.output_dir / f"{session_id}.csv", session_id)
    except (ValueError, OSError) as exc:
        log.error("%s", exc)
        cap.release()
        tracker.close()
        return 1

    log.info(
        "Session %s -> %s (%d samples already in the file)",
        session_id,
        writer.path,
        writer.total,
    )
    capture = CameraCapture(cap, max_consecutive_failures=args.max_failures)
    capture.start()
    loop_times: deque[float] = deque(maxlen=60)
    label: str | None = None
    recording, last_saved, last_seq = False, 0.0, 0
    message = "Choose a gesture with keys 1-6"
    t_start = time.monotonic()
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
            hands = tracker.detect(
                raw
            )  # raw frame: handedness is only correct for a non-mirrored image

            if recording and label and hands:
                now = time.monotonic()
                if (
                    hands[0].score >= args.min_score
                    and (now - last_saved) * 1000 >= args.interval_ms
                ):
                    try:
                        writer.add_detection(
                            hands[0],
                            label,
                            int((now - t_start) * 1000),
                            (width, height),
                        )
                        last_saved = now
                    except ValueError as exc:
                        message = f"skipped sample: {exc}"

            if args.no_mirror:
                view = raw.copy()
            else:
                view = cv2.flip(raw, 1)
                hands = [h.mirrored_horizontally() for h in hands]
            draw_hands(view, hands)

            loop_times.append(time.perf_counter())
            fps = (
                (len(loop_times) - 1) / (loop_times[-1] - loop_times[0])
                if len(loop_times) > 1
                else 0.0
            )
            state = "REC" if recording else "paused"
            put(
                view,
                f"{state} | {label or 'no gesture selected'} | {fps:.0f} FPS | {'hand' if hands else 'no hand'}",
                (10, 25),
                RED if recording else YELLOW,
            )
            put(view, message, (10, 50), WHITE)
            for i, name in enumerate(LABELS):
                done = writer.counts[name]
                color = (
                    GREEN
                    if done >= args.target
                    else (YELLOW if name == label else WHITE)
                )
                put(
                    view,
                    f"{i + 1} {name}: {done}/{args.target}",
                    (10, height - 10 - 22 * (len(LABELS) - i)),
                    color,
                )
            put(view, "SPACE rec | z undo | q quit", (10, height - 10), WHITE, 0.5)
            cv2.imshow("GestureVision - dataset collection", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key < ord("1") + len(LABELS):
                if recording:
                    recording = False
                    writer.end_burst()
                label = LABELS[key - ord("1")]
                message = f"Gesture: {label}. Press SPACE to record"
            elif key == ord(" "):
                if label is None:
                    message = "Choose a gesture first (keys 1-6)"
                elif recording:
                    recording = False
                    message = f"Saved {writer.end_burst()} samples of {label}"
                else:
                    recording, last_saved = True, 0.0
                    message = f"Recording {label}..."
            elif key == ord("z"):
                recording = False
                message = (
                    f"Removed the last recording ({writer.undo_last_burst()} samples)"
                )
    finally:
        capture.stop()
        tracker.close()
        writer.close()
        cv2.destroyAllWindows()
        log.info("Session %s closed. Samples per class: %s", session_id, writer.counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
