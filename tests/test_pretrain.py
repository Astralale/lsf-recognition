import json

import numpy as np
import pytest

from lsf.features import harmonize_features

torch = pytest.importorskip("torch")

from lsf.model import SignClassifier, init_from_checkpoint, load_checkpoint, save_checkpoint  # noqa: E402
from lsf.synthetic import generate_synthetic_dataset  # noqa: E402
from lsf.train import TrainConfig, train_model  # noqa: E402


def test_harmonize_zeroes_legs_and_interpolates_seen_hands_only():
    x = np.ones((5, 228), dtype=np.float32)
    x[:, 100:164] = 0  # main gauche jamais détectée
    x[:, 164:227] = np.arange(5)[:, None]
    x[[0, 2], 164:228] = 0  # main droite absente aux frames 0 et 2
    original = x.copy()
    y = harmonize_features(x)
    assert (x == original).all()
    assert (y[:, :69] == 1).all() and (y[:, 69:99] == 0).all() and (y[:, 99] == 1).all()
    assert (y[:, 100:164] == 0).all()
    assert y[:, 164].tolist() == [1, 1, 2, 3, 4]
    assert (y[:, 227] == 1).all()


def test_pretrain_then_finetune(tmp_path):
    generate_synthetic_dataset(tmp_path / "d", signs=("OUI", "NON", "MERCI"), samples_per_sign=4, seed=0)
    small = dict(epochs=1, d_model=16, n_heads=2, n_layers=1, dim_feedforward=16, harmonize=True)
    train_model(tmp_path / "d", TrainConfig(**small), tmp_path / "pre.pt")

    fresh = SignClassifier(228, 2, d_model=16, n_heads=2, n_layers=1, dim_feedforward=16)
    copied = init_from_checkpoint(fresh, tmp_path / "pre.pt")
    source, _ = load_checkpoint(tmp_path / "pre.pt")
    assert "head.weight" not in copied
    assert torch.equal(fresh.pos_embedding, source.pos_embedding)

    config = TrainConfig(**small, init_from=str(tmp_path / "pre.pt"), glosses=("OUI", "NON"))
    result = train_model(tmp_path / "d", config, tmp_path / "ft.pt")
    assert result["classes"] == ["NON", "OUI"]
    assert load_checkpoint(tmp_path / "ft.pt")[1]["harmonized"] is True

    other = SignClassifier(228, 2, d_model=32, n_heads=2, n_layers=1, dim_feedforward=16)
    with pytest.raises(ValueError, match="incompatible"):
        init_from_checkpoint(other, tmp_path / "pre.pt")
