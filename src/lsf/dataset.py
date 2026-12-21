"""Chargement du manifest et des échantillons de landmarks pour l'entraînement."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import sequence_to_features, trim_to_active
from .schema import LandmarkSequence


@dataclass
class Sample:
    """Un échantillon prêt pour l'entraînement (features de longueur variable)."""

    id: str
    gloss: str
    features: np.ndarray  # (T, D)


def load_manifest(processed_dir: str | Path) -> list[dict]:
    """Lit ``<processed_dir>/manifest.jsonl``."""
    path = Path(processed_dir) / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Manifest introuvable : {path}")
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_samples(
    processed_dir: str | Path,
    use_face: bool = False,
    trim: bool = True,
) -> list[Sample]:
    """Charge chaque échantillon du manifest et calcule ses features ``(T, D)``.

    Args:
        trim: recadrer sur la partie active (mains détectées) pour retirer les
            plages de repos en début/fin de clip.
    """
    processed_dir = Path(processed_dir)
    samples: list[Sample] = []
    for row in load_manifest(processed_dir):
        seq = LandmarkSequence.load(processed_dir / row["landmarks"])
        features = sequence_to_features(seq, use_face=use_face)
        if trim:
            features = trim_to_active(features)
        samples.append(Sample(id=row["id"], gloss=row["gloss"], features=features))
    return samples


def split_samples(
    samples: list[Sample],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample]]:
    """Découpe stratifiée par gloss en ``(train, val)``.

    Chaque gloss ayant au moins 2 échantillons contribue au jeu de validation.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction doit être dans [0, 1)")

    rng = np.random.default_rng(seed)
    by_gloss: dict[str, list[Sample]] = {}
    for sample in samples:
        by_gloss.setdefault(sample.gloss, []).append(sample)

    train: list[Sample] = []
    val: list[Sample] = []
    for gloss in sorted(by_gloss):
        group = by_gloss[gloss]
        order = rng.permutation(len(group))
        if val_fraction > 0 and len(group) > 1:
            n_val = int(round(len(group) * val_fraction))
            n_val = max(1, min(n_val, len(group) - 1))
        else:
            n_val = 0
        for k, idx in enumerate(order):
            (val if k < n_val else train).append(group[int(idx)])
    return train, val
