import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from lsf.ctc_train import CtcTrainConfig, train_ctc  # noqa: E402
from lsf.export import export_ctc_onnx  # noqa: E402
from lsf.predict import predict_ctc_npz  # noqa: E402
from lsf.synthetic import generate_synthetic_continuous_dataset  # noqa: E402


def test_ctc_train_export_predict_smoke(tmp_path):
    data_dir = tmp_path / "synthetic_continous"
    rows = generate_synthetic_continuous_dataset(
        data_dir,
        signs=("OUI", "NON", "BONJOUR"),
        n_phrases=8,
        min_signs=2,
        max_signs=3,
        seed=2,
    )
    assert len(rows) == 8
    assert all("glosses" in row for row in rows)

    ckpt = tmp_path / "ctc.pt"
    config = CtcTrainConfig(
        epochs=2,
        batch_size=2,
        max_frames=320,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        val_fraction=0.25,
        seed=0,
    )
    result = train_ctc(data_dir, config, ckpt)
    assert ckpt.exists()
    assert set(result["classes"]) == {"BONJOUR", "NON", "OUI"}

    onnx_path = tmp_path / "ctc.onnx"
    export_ctc_onnx(ckpt, onnx_path, window_frames=64)
    assert onnx_path.exists()
    labels = json.loads((tmp_path / "ctc_labels.json").read_text(encoding="utf-8"))
    assert labels["type"] == "ctc"
    assert labels["classes"] == result["classes"]
    assert labels["blank_index"] == 0
    assert labels["window_frames"] == 64
    assert labels["input_dim"] == 228

    npz_files = sorted((data_dir / "landmarks").glob("*.npz"))
    glosses, phrase = predict_ctc_npz(ckpt, npz_files[0])
    assert isinstance(glosses, list)
    assert isinstance(phrase, str)
