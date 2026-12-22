import json

import numpy as np
import pytest

from lsf.ctc_data import load_continuous_samples
from lsf.dataset import Sample, load_samples, split_by_signer
from lsf.lsfb import Segment, _chunk, convert_lsfb, find_phrases, lemma_to_gloss, parse_annotations


def _ann(start, end, lemma, sign_type="lexical"):
    return {"start_ms": start, "end_ms": end, "gloss": lemma, "lemma": lemma, "sign_type": sign_type}


def test_lemma_to_gloss_keeps_variants_distinct():
    assert lemma_to_gloss("école") == "ECOLE"
    assert lemma_to_gloss("aller.1") == "ALLER.1"
    assert lemma_to_gloss("aujourd'hui") == "AUJOURD'HUI"
    for odd in (None, "", "oui++", "personne deplacee", "ns:cree(1h)", "../x"):
        assert lemma_to_gloss(odd) is None


def test_parse_merges_both_hands_and_keeps_non_lexical_as_breaks():
    segs = parse_annotations(
        [_ann(500, 700, "b"), _ann(0, 300, "a"), _ann(10, 350, "a"), _ann(400, 450, None, "pointing")]
    )
    assert segs == [Segment(0, 350, "A"), Segment(400, 450, None), Segment(500, 700, "B")]


def test_chunk_never_leaves_a_single_sign_when_avoidable():
    sizes = lambda n: [len(c) for c in _chunk(list(range(n)), 2, 4)]  # noqa: E731
    assert [sizes(n) for n in (1, 2, 4, 5, 6, 9)] == [[], [2], [4], [3, 2], [4, 2], [4, 3, 2]]


def test_phrases_cut_on_unknown_sign_pointing_gap_and_overlap():
    def phrases(*segs):
        return find_phrases(list(segs), {"A", "B", "C"})

    a, b, c = Segment(0, 300, "A"), Segment(400, 700, "B"), Segment(800, 1100, "C")
    assert phrases(a, b, c) == [[0, 1, 2]]
    assert phrases(a, b, Segment(800, 1100, "INCONNU")) == [[0, 1]]
    assert phrases(a, Segment(310, 390, None), b, c) == [[2, 3]]
    assert phrases(a, b, Segment(1300, 1500, "C")) == [[0, 1]]
    # C est signé pendant B : ordre ambigu, aucun des deux n'est utilisé.
    assert phrases(a, b, Segment(500, 900, "C")) == []


def _write_recording(folder, name, signer, rows, n_frames=200):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pose = rng.uniform(0.3, 0.7, (n_frames, 23, 3)).astype(np.float16)
    pose[:, 11], pose[:, 12] = (0.7, 0.4, 0.0), (0.3, 0.4, 0.0)
    np.save(folder / f"{name}.pose.upper_pose.npy", pose)
    for side in ("left", "right"):
        hand = rng.uniform(0.3, 0.7, (n_frames, 21, 3)).astype(np.float16)
        np.save(folder / f"{name}.pose.{side}_hand.npy", hand)
    (folder / f"{name}.annotations.both_hands.json").write_text(json.dumps(rows), encoding="utf-8")
    (folder / f"{name}.signer.txt").write_text(signer, encoding="utf-8")


def test_convert_lsfb_end_to_end(tmp_path):
    rows = [_ann(400, 800, "oui"), _ann(900, 1300, "aller.1"), _ann(1400, 1800, "non")]
    _write_recording(tmp_path / "in" / "s1", "R1_S001_A", "S001", rows)
    _write_recording(tmp_path / "in" / "s2", "R2_S002_B", "S002", rows)
    iso, cont = tmp_path / "iso", tmp_path / "cont"

    result = convert_lsfb(tmp_path / "in", {"OUI", "NON", "ALLER"}, iso, cont, min_count=2)
    assert (result["isolated"], result["continuous"], result["signers"]) == (4, 2, 2)

    samples = load_samples(iso)
    assert {s.gloss for s in samples} == {"OUI", "NON"}  # ALLER.1 n'est pas ALLER
    phrases = load_continuous_samples(cont)
    assert all(p.glosses == ["OUI", "ALLER.1", "NON"] for p in phrases)
    # 1400 ms + 2 x 80 ms de marge = 78 frames à 50 i/s, soit 39 à 25 i/s.
    assert phrases[0].features.shape == (39, 228)
    assert np.isfinite(phrases[0].features).all()
    assert (phrases[0].features[:, 99] == 1).all()  # posture présente malgré les jambes absentes
    row = json.loads((cont / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["license"] == "CC BY-NC-SA 4.0"


def test_split_by_signer_is_disjoint():
    x = np.zeros((4, 228), dtype=np.float32)
    samples = [Sample(str(i), "A", x, signer=f"S{i % 5}") for i in range(50)]
    train, val = split_by_signer(samples, 0.2, seed=1)
    assert len(val) == 10 and len(train) == 40
    assert not {s.signer for s in train} & {s.signer for s in val}
    with pytest.raises(ValueError, match="signer"):
        split_by_signer([Sample("a", "A", x), Sample("b", "A", x)])
