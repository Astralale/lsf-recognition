import json

import numpy as np

from lsf.dataset import Sample, filter_min_samples, load_samples
from lsf.synthetic import generate_synthetic_dataset


def _sample(i: int, gloss: str) -> Sample:
    return Sample(id=f"{gloss}/{i}", gloss=gloss, features=np.zeros((4, 3), dtype=np.float32))


def test_filter_min_samples_drops_rare_glosses():
    samples = [_sample(0, "A"), _sample(1, "A"), _sample(2, "B")]
    assert {s.gloss for s in filter_min_samples(samples, 2)} == {"A"}
    assert len(filter_min_samples(samples, 1)) == 3


def test_load_samples_min_hand_presence(tmp_path):
    data_dir = tmp_path / "synthetic"
    generate_synthetic_dataset(data_dir, signs=("OUI", "NON"), samples_per_sign=2, seed=0)
    manifest = data_dir / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    # Premier clip : mains quasi absentes → doit être écarté avec le seuil 0.15.
    rows[0]["presence"] = {"pose": 1.0, "left_hand": 0.05, "right_hand": 0.10}
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    assert len(load_samples(data_dir)) == len(rows)
    kept = load_samples(data_dir, min_hand_presence=0.15)
    assert len(kept) == len(rows) - 1
    assert rows[0]["id"] not in {s.id for s in kept}
