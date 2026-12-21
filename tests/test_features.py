import numpy as np

from lsf.features import (
    feature_dim,
    feature_layout,
    resample_features,
    sequence_to_features,
)
from lsf.schema import HAND_COUNT, POSE_COUNT, LandmarkSequence


def _seq(t=7, face=False):
    rng = np.random.default_rng(1)
    pose = rng.normal(size=(t, POSE_COUNT, 3)).astype(np.float32)
    lh = rng.normal(size=(t, HAND_COUNT, 3)).astype(np.float32)
    rh = rng.normal(size=(t, HAND_COUNT, 3)).astype(np.float32)
    if face:
        return LandmarkSequence(pose, lh, rh, face=rng.normal(size=(t, 4, 3)).astype(np.float32))
    return LandmarkSequence(pose, lh, rh)


def test_feature_dim_matches_sequence_features():
    feats = sequence_to_features(_seq())
    assert feats.shape == (7, feature_dim(use_face=False))
    assert feature_dim(use_face=False) == 228
    assert feature_layout(False) == "pose+left_hand+right_hand"


def test_feature_dim_with_face():
    feats = sequence_to_features(_seq(face=True), use_face=True)
    # 228 + 4*3 + 1 (visage réduit à 4 points dans ce test)
    assert feats.shape == (7, 228 + 13)


def test_missing_landmarks_are_zeroed_and_presence_set():
    pose = np.zeros((2, POSE_COUNT, 3), dtype=np.float32)
    lh = np.full((2, HAND_COUNT, 3), np.nan, dtype=np.float32)
    lh[0] = 0.0  # main gauche présente sur la frame 0 uniquement
    rh = np.full((2, HAND_COUNT, 3), np.nan, dtype=np.float32)
    seq = LandmarkSequence(pose, lh, rh)

    feats = sequence_to_features(seq)

    pose_block = 33 * 3 + 1
    lh_block = 21 * 3 + 1
    assert feats[0, pose_block - 1] == 1.0  # présence pose
    assert feats[0, pose_block + lh_block - 1] == 1.0  # présence main gauche
    assert feats[1, pose_block + lh_block - 1] == 0.0  # main gauche absente
    # Main droite absente : coordonnées à 0 et indicateur de présence à 0.
    assert feats[0, pose_block + lh_block] == 0.0
    assert feats[0, -1] == 0.0
    assert np.isfinite(feats).all()


def test_resample_preserves_shape_and_endpoints():
    x = np.stack([np.arange(5.0)] * 3, axis=1).astype(np.float32)  # (5, 3)
    out = resample_features(x, 9)
    assert out.shape == (9, 3)
    np.testing.assert_allclose(out[0], x[0])
    np.testing.assert_allclose(out[-1], x[-1])
    np.testing.assert_allclose(out[:, 0], np.linspace(0, 4, 9), atol=1e-5)


def test_resample_single_frame():
    x = np.ones((1, 4), dtype=np.float32)
    out = resample_features(x, 6)
    assert out.shape == (6, 4)
    assert np.allclose(out, 1.0)


def test_trim_to_active_crops_rest_frames():
    from lsf.features import trim_to_active

    feats = np.zeros((20, 228), dtype=np.float32)
    feats[6:12, 227] = 1.0  # main droite présente sur les frames 6..11

    out = trim_to_active(feats, pad=2)

    assert out.shape[0] == 10  # frames 4..13
    np.testing.assert_array_equal(out, feats[4:14])


def test_trim_to_active_keeps_sequence_without_hands():
    from lsf.features import trim_to_active

    feats = np.zeros((15, 228), dtype=np.float32)
    out = trim_to_active(feats, pad=2)
    assert out.shape == feats.shape
