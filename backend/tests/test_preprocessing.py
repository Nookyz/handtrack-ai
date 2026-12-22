import numpy as np
import pytest

from backend.app.vision.preprocessing import FEATURE_DIM, MIDDLE_FINGER_MCP, WRIST, normalize_landmarks

FRAME = (640, 480)


def _hand_px() -> np.ndarray:
    """A hand-like point set in pixel units (21, 3)."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(-60, 60, size=(21, 3))
    pts[WRIST] = (0, 0, 0)
    pts[MIDDLE_FINGER_MCP] = (5, -90, 10)
    return pts + np.array([320.0, 300.0, 0.0])


def _to_norm(px: np.ndarray, frame: tuple[int, int]) -> np.ndarray:
    return px / np.array([frame[0], frame[1], frame[0]])


def test_output_shape_dtype_and_anchors():
    f = normalize_landmarks(_to_norm(_hand_px(), FRAME), FRAME)
    assert f.shape == (FEATURE_DIM,) and f.dtype == np.float32
    pts = f.reshape(21, 3)
    np.testing.assert_allclose(pts[WRIST], 0, atol=1e-6)
    assert np.linalg.norm(pts[MIDDLE_FINGER_MCP]) == pytest.approx(1.0, abs=1e-5)


def test_translation_invariant():
    a = normalize_landmarks(_to_norm(_hand_px(), FRAME), FRAME)
    b = normalize_landmarks(_to_norm(_hand_px() + np.array([-100.0, 40.0, 0.0]), FRAME), FRAME)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_scale_invariant():
    px = _hand_px()
    wrist = px[WRIST]
    bigger = (px - wrist) * 1.7 + wrist
    np.testing.assert_allclose(normalize_landmarks(_to_norm(px, FRAME), FRAME), normalize_landmarks(_to_norm(bigger, FRAME), FRAME), atol=1e-5)


def test_same_hand_in_different_frame_sizes_gives_same_features():
    px = _hand_px()
    a = normalize_landmarks(_to_norm(px, (640, 480)), (640, 480))
    b = normalize_landmarks(_to_norm(px, (1280, 720)), (1280, 720))
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_left_hand_is_mirrored_into_right_hand():
    px = _hand_px()
    right = normalize_landmarks(_to_norm(px, FRAME), FRAME, "Right")
    mirrored_px = px.copy()
    mirrored_px[:, 0] = FRAME[0] - mirrored_px[:, 0]  # the same hand seen as its mirror image
    left = normalize_landmarks(_to_norm(mirrored_px, FRAME), FRAME, "Left")
    np.testing.assert_allclose(left, right, atol=1e-4)


def test_mirror_can_be_disabled():
    lm = _to_norm(_hand_px(), FRAME)
    np.testing.assert_allclose(normalize_landmarks(lm, FRAME, "Left", mirror_left=False), normalize_landmarks(lm, FRAME, "Right"))


def test_right_and_unknown_hands_are_not_mirrored():
    lm = _to_norm(_hand_px(), FRAME)
    np.testing.assert_allclose(normalize_landmarks(lm, FRAME, "Right"), normalize_landmarks(lm, FRAME, None))


def test_input_is_not_modified():
    lm = _to_norm(_hand_px(), FRAME).astype(np.float32)
    before = lm.copy()
    normalize_landmarks(lm, FRAME, "Left")
    np.testing.assert_array_equal(lm, before)


def test_degenerate_hand_raises():
    with pytest.raises(ValueError, match="degenerate"):
        normalize_landmarks(np.full((21, 3), 0.5), FRAME)


@pytest.mark.parametrize("bad", [np.zeros((20, 3)), np.zeros((21, 2)), np.full((21, 3), np.nan)])
def test_invalid_landmarks_raise(bad):
    with pytest.raises(ValueError):
        normalize_landmarks(bad, FRAME)


def test_invalid_frame_size_raises():
    with pytest.raises(ValueError, match="frame_size"):
        normalize_landmarks(_to_norm(_hand_px(), FRAME), (0, 480))
