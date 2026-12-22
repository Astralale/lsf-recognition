"""Inférence locale (PyTorch) sur un fichier de landmarks déjà extrait."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .features import harmonize_features, resample_features, sequence_to_features
from .model import load_checkpoint
from .schema import LandmarkSequence


def predict_features(model, payload: dict, features: np.ndarray, top_k: int = 5):
    """Retourne la liste ``[(gloss, mot_français, probabilité), …]`` triée."""
    n_frames = int(payload["model_config"]["n_frames"])
    if payload.get("harmonized", False):
        features = harmonize_features(features)
    x = resample_features(features, n_frames)
    tensor = torch.from_numpy(x).unsqueeze(0)  # (1, T, D)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

    classes: list[str] = payload["classes"]
    gloss_fr: dict[str, str] = payload.get("gloss_fr", {})
    order = np.argsort(probs)[::-1][:top_k]
    return [(classes[i], gloss_fr.get(classes[i], classes[i].lower()), float(probs[i])) for i in order]


def predict_npz(checkpoint_path: str | Path, npz_path: str | Path, top_k: int = 5):
    """Charge un ``.npz`` de landmarks, calcule les features et prédit."""
    model, payload = load_checkpoint(checkpoint_path)
    seq = LandmarkSequence.load(npz_path)
    features = sequence_to_features(seq, use_face=bool(payload.get("use_face", False)))
    return predict_features(model, payload, features, top_k=top_k)


def predict_ctc_npz(
    checkpoint_path: str | Path,
    npz_path: str | Path,
) -> tuple[list[str], str]:
    """Décode une séquence complète avec un modèle CTC.

    Returns:
        ``(glosses, phrase_française)``.
    """
    from .ctc_model import greedy_decode_logits, load_ctc_checkpoint

    model, payload = load_ctc_checkpoint(checkpoint_path)
    seq = LandmarkSequence.load(npz_path)
    features = sequence_to_features(seq, use_face=bool(payload.get("use_face", False)))
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).unsqueeze(0)
        logits = model(tensor)[0].cpu().numpy()
    glosses = greedy_decode_logits(
        logits, payload["classes"], int(payload.get("blank_index", 0))
    )
    gloss_fr: dict[str, str] = payload.get("gloss_fr", {})
    phrase = " ".join(gloss_fr.get(g, g.lower()) for g in glosses)
    return glosses, phrase
