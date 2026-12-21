import numpy as np
import pytest

from lsf.schema import (
    FACE_COUNT,
    HAND_COUNT,
    POSE_COUNT,
    LandmarkSequence,
)


def _make_sequence(face=False):
    rng = np.random.default_rng(0)
    return LandmarkSequence(
        pose=rng.normal(size=(5, POSE_COUNT, 3)).astype(np.float32),
        left_hand=rng.normal(size=(5, HAND_COUNT, 3)).astype(np.float32),
        right_hand=rng.normal(size=(5, HAND_COUNT, 3)).astype(np.float32),
        face=rng.normal(size=(5, FACE_COUNT, 3)).astype(np.float32) if face else None,
    )


def test_save_load_roundtrip_without_face(tmp_path):
    seq = _make_sequence(face=False)
    path = tmp_path / "sample.npz"

    seq.save(path)
    loaded = LandmarkSequence.load(path)

    assert loaded.face is None
    assert loaded.n_frames == 5
    np.testing.assert_array_equal(loaded.pose, seq.pose)
    np.testing.assert_array_equal(loaded.left_hand, seq.left_hand)
    np.testing.assert_array_equal(loaded.right_hand, seq.right_hand)


def test_save_load_roundtrip_with_face(tmp_path):
    seq = _make_sequence(face=True)
    path = tmp_path / "sample_face.npz"

    seq.save(path)
    loaded = LandmarkSequence.load(path)

    assert loaded.face is not None
    np.testing.assert_array_equal(loaded.face, seq.face)


def test_presence_ignores_nan_frames():
    pose = np.zeros((4, POSE_COUNT, 3), dtype=np.float32)
    pose[1, 0, 0] = np.nan  # frame 1 invalide
    hand = np.full((4, HAND_COUNT, 3), np.nan, dtype=np.float32)
    hand[2:] = 0.0  # mains présentes sur les frames 2 et 3
    seq = LandmarkSequence(
        pose,
        hand,
        np.full((4, HAND_COUNT, 3), np.nan, dtype=np.float32),
    )

    assert seq.presence("pose").tolist() == [True, False, True, True]
    assert seq.presence("left_hand").tolist() == [False, False, True, True]
    assert seq.presence("right_hand").tolist() == [False, False, False, False]
    # Groupe sans tableau (face absente) → aucune présence.
    assert seq.presence("face").tolist() == [False, False, False, False]
    with pytest.raises(KeyError):
        seq.presence("inconnu")
