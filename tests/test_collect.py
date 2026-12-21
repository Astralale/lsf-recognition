import json

import numpy as np

from lsf.collect import import_collected_clips
from lsf.schema import LEFT_SHOULDER, RIGHT_SHOULDER, LandmarkSequence


def _frame(with_right_hand=True, with_left_hand=True):
    pose = [[0.2, 0.4, 0.0] for _ in range(33)]
    pose[LEFT_SHOULDER] = [0.2, 0.4, 0.1]
    pose[RIGHT_SHOULDER] = [0.8, 0.5, -0.05]
    left = [[0.3 + 0.01 * i, 0.2, 0.0] for i in range(21)] if with_left_hand else []
    right = [[0.6, 0.2 - 0.005 * i, 0.0] for i in range(21)] if with_right_hand else []
    return {"pose": pose, "left_hand": left, "right_hand": right}


def _write_clip(path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_import_isolated_and_continuous_clips(tmp_path):
    collected = tmp_path / "collected"
    frames = [_frame(with_right_hand=(i % 2 == 0)) for i in range(10)]

    _write_clip(
        collected / "sign__BONJOUR__1.json",
        version=1,
        kind="isolated",
        gloss="bonjour",
        glosses=["BONJOUR"],
        fps=30.0,
        n_frames=len(frames),
        include_face=False,
        frames=frames,
    )
    _write_clip(
        collected / "phrase__BONJOUR_MERCI__1.json",
        version=1,
        kind="continuous",
        gloss=None,
        glosses=["bonjour", "merci"],
        fps=30.0,
        n_frames=len(frames),
        include_face=False,
        frames=frames,
    )
    _write_clip(collected / "bad.json", version=1, kind="isolated", frames=[])

    iso_out = tmp_path / "processed"
    cont_out = tmp_path / "continuous"
    result = import_collected_clips(collected, iso_out, cont_out)

    assert result["isolated"] == 1
    assert result["continuous"] == 1
    assert result["skipped"] == 1

    # --- dataset isolé ---
    iso_rows = [json.loads(line) for line in (iso_out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(iso_rows) == 1
    row = iso_rows[0]
    assert row["gloss"] == "BONJOUR"
    assert row["n_frames"] == 10
    assert 0.0 < row["presence"]["right_hand"] < 1.0  # main droite absente 1 frame sur 2

    seq = LandmarkSequence.load(iso_out / row["landmarks"])
    assert seq.pose.shape == (10, 33, 3)
    # normalisation : épaules à distance 1 et milieu ~0
    dist = np.linalg.norm(seq.pose[0, LEFT_SHOULDER, :2] - seq.pose[0, RIGHT_SHOULDER, :2])
    assert abs(float(dist) - 1.0) < 1e-4
    midpoint = seq.pose[0, [LEFT_SHOULDER, RIGHT_SHOULDER]].mean(axis=0)[:2]
    assert np.allclose(midpoint, 0.0, atol=1e-4)
    assert seq.presence("left_hand").all()
    assert seq.presence("right_hand").tolist() == [i % 2 == 0 for i in range(10)]

    # --- dataset continu ---
    cont_rows = [json.loads(line) for line in (cont_out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(cont_rows) == 1
    assert cont_rows[0]["glosses"] == ["BONJOUR", "MERCI"]
    assert (cont_out / cont_rows[0]["landmarks"]).exists()


def test_import_merges_existing_manifest(tmp_path):
    collected = tmp_path / "collected"
    frames = [_frame() for _ in range(8)]
    _write_clip(
        collected / "a.json",
        version=1,
        kind="isolated",
        gloss="OUI",
        glosses=["OUI"],
        fps=30.0,
        n_frames=8,
        include_face=False,
        frames=frames,
    )
    iso_out = tmp_path / "processed"
    cont_out = tmp_path / "continuous"

    import_collected_clips(collected, iso_out, cont_out)
    _write_clip(
        collected / "b.json",
        version=1,
        kind="isolated",
        gloss="NON",
        glosses=["NON"],
        fps=30.0,
        n_frames=8,
        include_face=False,
        frames=frames,
    )
    import_collected_clips(collected, iso_out, cont_out)

    rows = [json.loads(line) for line in (iso_out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(r["gloss"] for r in rows) == ["NON", "OUI"]
