import numpy as np

from lsf.normalize import normalize
from lsf.schema import (
    HAND_COUNT,
    LEFT_SHOULDER,
    POSE_COUNT,
    RIGHT_SHOULDER,
    LandmarkSequence,
)


def _empty_hands(shape):
    return np.zeros(shape, dtype=np.float32)


def test_normalize_centers_and_scales_on_shoulders():
    pose = np.zeros((1, POSE_COUNT, 3), dtype=np.float32)
    pose[0, LEFT_SHOULDER] = [2.0, 1.0, 0.0]
    pose[0, RIGHT_SHOULDER] = [6.0, 1.0, 0.0]
    pose[0, 0] = [6.0, 1.0, 0.0]  # point au niveau de l'épaule droite
    seq = LandmarkSequence(
        pose,
        _empty_hands((1, HAND_COUNT, 3)),
        _empty_hands((1, HAND_COUNT, 3)),
    )

    out = normalize(seq)

    # Centre = (4, 1, 0), échelle = 4 → épaules à ±0.5.
    np.testing.assert_allclose(out.pose[0, LEFT_SHOULDER], [-0.5, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out.pose[0, RIGHT_SHOULDER], [0.5, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out.pose[0, 0], [0.5, 0.0, 0.0], atol=1e-6)
    assert out.left_hand.shape == seq.left_hand.shape
    # La séquence d'entrée n'est pas modifiée.
    np.testing.assert_allclose(seq.pose[0, LEFT_SHOULDER], [2.0, 1.0, 0.0])


def test_normalize_preserves_missing_landmarks_as_nan():
    pose = np.full((1, POSE_COUNT, 3), np.nan, dtype=np.float32)
    seq = LandmarkSequence(
        pose,
        np.full((1, HAND_COUNT, 3), np.nan, dtype=np.float32),
        np.full((1, HAND_COUNT, 3), np.nan, dtype=np.float32),
    )

    out = normalize(seq)

    assert np.isnan(out.pose).all()
    assert np.isnan(out.left_hand).all()
    assert np.isnan(out.right_hand).all()


def test_normalize_uses_global_fallback_when_shoulders_missing():
    pose = np.zeros((2, POSE_COUNT, 3), dtype=np.float32)
    pose[0, LEFT_SHOULDER] = [0.0, 0.0, 0.0]
    pose[0, RIGHT_SHOULDER] = [2.0, 0.0, 0.0]  # centre=1, échelle=2
    pose[1, LEFT_SHOULDER] = np.nan
    pose[1, RIGHT_SHOULDER] = np.nan
    # point arbitraire sur la frame 1
    pose[1, 0] = [3.0, 1.0, 0.0]
    seq = LandmarkSequence(
        pose,
        _empty_hands((2, HAND_COUNT, 3)),
        _empty_hands((2, HAND_COUNT, 3)),
    )

    out = normalize(seq)

    # Frame 1 sans épaules → repli médian : centre=1, échelle=2.
    np.testing.assert_allclose(out.pose[1, 0], [1.0, 0.5, 0.0], atol=1e-6)
    # Les épaules restent NaN (non détectées).
    assert np.isnan(out.pose[1, LEFT_SHOULDER]).all()
    # Frame 0 valide : normalisation standard.
    np.testing.assert_allclose(out.pose[0, LEFT_SHOULDER], [-0.5, 0.0, 0.0], atol=1e-6)


def test_normalize_face_optional():
    pose = np.zeros((1, POSE_COUNT, 3), dtype=np.float32)
    pose[0, LEFT_SHOULDER] = [-1.0, 0.0, 0.0]
    pose[0, RIGHT_SHOULDER] = [1.0, 0.0, 0.0]
    face = np.zeros((1, 468, 3), dtype=np.float32)
    face[0, 0] = [1.0, 0.0, 0.0]
    seq = LandmarkSequence(
        pose,
        _empty_hands((1, HAND_COUNT, 3)),
        _empty_hands((1, HAND_COUNT, 3)),
        face=face,
    )

    out = normalize(seq)

    assert out.face is not None
    np.testing.assert_allclose(out.face[0, 0], [0.5, 0.0, 0.0], atol=1e-6)
