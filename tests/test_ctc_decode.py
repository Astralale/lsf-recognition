import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lsf.ctc_model import ContinuousSignClassifier, greedy_decode_logits  # noqa: E402
from lsf.ctc_train import edit_distance  # noqa: E402


def _one_hot(ids: list[int], vocab: int) -> np.ndarray:
    logits = np.full((len(ids), vocab), -10.0, dtype=np.float32)
    for t, idx in enumerate(ids):
        logits[t, idx] = 10.0
    return logits


def test_greedy_decode_collapses_repeats_and_blanks():
    # index 0 = blank, 1 = A, 2 = B
    logits = _one_hot([0, 1, 1, 0, 2, 0, 0, 1], vocab=3)
    assert greedy_decode_logits(logits, classes=["A", "B"]) == ["A", "B", "A"]


def test_greedy_decode_empty_when_only_blanks():
    logits = _one_hot([0, 0, 0], vocab=3)
    assert greedy_decode_logits(logits, classes=["A", "B"]) == []


def test_ctc_model_output_shape():
    model = ContinuousSignClassifier(
        input_dim=12,
        num_classes=4,
        max_frames=16,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
    )
    # Le front-end convolutif sous-échantillonne ×4 : T=10 → ceil(10/4) = 3 pas.
    logits = model(torch.zeros(2, 10, 12))
    assert logits.shape == (2, 3, 5)  # 4 classes + blank
    logits = model(torch.zeros(1, 15, 12))
    assert logits.shape == (1, 4, 5)  # ceil(15/4) = 4


def test_edit_distance():
    assert edit_distance(["A", "B", "C"], ["A", "B", "C"]) == 0
    assert edit_distance(["A", "B", "C"], ["A", "C"]) == 1
    assert edit_distance([], ["A", "B"]) == 2
