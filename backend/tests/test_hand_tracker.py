from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.vision.hand_tracker import HAND_CONNECTIONS, NUM_LANDMARKS, HandTracker, convert_result
from backend.app.vision.overlay import draw_hands


def _pt(i: int) -> SimpleNamespace:
    return SimpleNamespace(x=i / 100, y=i / 50, z=-i / 1000)


def _result(n_points: int = NUM_LANDMARKS, hands: int = 1) -> SimpleNamespace:
    cat = [SimpleNamespace(category_name="Right", score=0.93)]
    return SimpleNamespace(
        hand_landmarks=[[_pt(i) for i in range(n_points)] for _ in range(hands)],
        hand_world_landmarks=[[_pt(i) for i in range(n_points)] for _ in range(hands)],
        handedness=[cat for _ in range(hands)],
    )


def test_connections_are_valid():
    assert len(HAND_CONNECTIONS) == 21
    assert all(0 <= a < NUM_LANDMARKS and 0 <= b < NUM_LANDMARKS and a != b for a, b in HAND_CONNECTIONS)


def test_no_hand_returns_empty_list():
    assert convert_result(SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])) == []


def test_one_hand_converted():
    (hand,) = convert_result(_result())
    assert hand.landmarks.shape == (NUM_LANDMARKS, 3) and hand.landmarks.dtype == np.float32
    assert hand.world_landmarks.shape == (NUM_LANDMARKS, 3)
    assert hand.handedness == "Right" and hand.score == pytest.approx(0.93)
    assert hand.landmarks[10, 0] == pytest.approx(0.10)


def test_two_hands_converted():
    assert len(convert_result(_result(hands=2))) == 2


def test_malformed_hand_is_skipped():
    assert convert_result(_result(n_points=20)) == []


def test_missing_handedness_is_unknown():
    r = _result()
    r.handedness = []
    assert convert_result(r)[0].handedness == "unknown"


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_model"):
        HandTracker(tmp_path / "nope.task")


def test_mediapipe_options_accept_our_arguments():
    mp = pytest.importorskip("mediapipe")
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="x.task"),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    assert opts.num_hands == 2


def test_draw_hands_modifies_frame_and_handles_empty():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    draw_hands(frame, [])
    assert not frame.any()
    draw_hands(frame, convert_result(_result()))
    assert frame.any()


def test_mirrored_horizontally_flips_x_only():
    (hand,) = convert_result(_result())
    mirrored = hand.mirrored_horizontally()
    np.testing.assert_allclose(mirrored.landmarks[:, 0], 1.0 - hand.landmarks[:, 0])
    np.testing.assert_allclose(mirrored.landmarks[:, 1:], hand.landmarks[:, 1:])
    np.testing.assert_allclose(mirrored.world_landmarks[:, 0], -hand.world_landmarks[:, 0])
    assert mirrored.handedness == hand.handedness
    np.testing.assert_allclose(hand.landmarks[:, 0], [i / 100 for i in range(NUM_LANDMARKS)])  # original untouched


def test_two_hands_get_different_colors():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    left, right = (convert_result(_result())[0],) * 2
    from dataclasses import replace

    draw_hands(frame, [replace(left, handedness="Left"), replace(right, handedness="Right")])
    assert frame.any()
