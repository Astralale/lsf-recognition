"""Export du modèle PyTorch entraîné vers ONNX + métadonnées pour la démo web."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import torch

from .model import load_checkpoint


def export_onnx(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    labels_path: str | Path | None = None,
    opset: int = 17,
) -> Path:
    """Exporte un checkpoint en ONNX et écrit ``labels.json`` à côté.

    Vérifie que la sortie ONNX correspond à la sortie PyTorch.
    """
    model, payload = load_checkpoint(checkpoint_path)
    cfg = payload["model_config"]
    n_frames = int(cfg["n_frames"])
    input_dim = int(cfg["input_dim"])

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, n_frames, input_dim, dtype=torch.float32)

    export_kwargs: dict = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "opset_version": opset,
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
        torch_out = model(dummy).numpy()

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy.numpy()})[0]
    if not np.allclose(torch_out, ort_out, atol=1e-4):
        raise RuntimeError("La sortie ONNX diffère de la sortie PyTorch.")

    if labels_path is None:
        labels_path = onnx_path.with_name("labels.json")
    labels_path = Path(labels_path)
    meta = {
        "classes": list(payload["classes"]),
        "gloss_fr": dict(payload["gloss_fr"]),
        "n_frames": n_frames,
        "input_dim": input_dim,
        "use_face": bool(payload.get("use_face", False)),
        "feature_layout": payload.get("feature_layout", "pose+left_hand+right_hand"),
    }
    labels_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return onnx_path
