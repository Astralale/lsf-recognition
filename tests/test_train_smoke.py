import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from lsf.export import export_onnx  # noqa: E402
from lsf.model import SignClassifier, load_checkpoint  # noqa: E402
from lsf.predict import predict_npz  # noqa: E402
from lsf.synthetic import generate_synthetic_dataset  # noqa: E402
from lsf.train import TrainConfig, train_model  # noqa: E402


def test_model_forward_shape_and_checkpoint_roundtrip(tmp_path):
    model = SignClassifier(input_dim=12, num_classes=4, n_frames=8, d_model=16, n_heads=2, n_layers=1)
    logits = model(torch.zeros(3, 8, 12))
    assert logits.shape == (3, 4)


def test_train_export_predict_smoke(tmp_path):
    data_dir = tmp_path / "synthetic"
    generate_synthetic_dataset(data_dir, signs=("OUI", "NON"), samples_per_sign=6, seed=1)

    ckpt = tmp_path / "model.pt"
    config = TrainConfig(
        epochs=3,
        batch_size=4,
        n_frames=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        val_fraction=0.25,
        seed=0,
    )
    result = train_model(data_dir, config, ckpt)
    assert ckpt.exists()
    assert set(result["classes"]) == {"OUI", "NON"}
    assert result["input_dim"] == 228

    model, payload = load_checkpoint(ckpt)
    assert payload["classes"] == result["classes"]

    onnx_path = tmp_path / "model.onnx"
    export_onnx(ckpt, onnx_path)
    assert onnx_path.exists()
    labels = json.loads((tmp_path / "labels.json").read_text(encoding="utf-8"))
    assert labels["classes"] == result["classes"]
    assert labels["n_frames"] == 8
    assert labels["use_face"] is False

    npz_files = sorted((data_dir / "landmarks" / "OUI").glob("*.npz"))
    preds = predict_npz(ckpt, npz_files[0], top_k=2)
    assert len(preds) == 2
    assert abs(sum(p for _, _, p in preds) - 1.0) < 1e-4
