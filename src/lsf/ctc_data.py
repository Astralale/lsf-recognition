"""Chargement des séquences continues (phrases) pour l'entraînement CTC."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import sequence_to_features
from .schema import LandmarkSequence


@dataclass
class ContinuousSample:
    """Une phrase : séquence de features et liste ordonnée de glosses cibles."""

    id: str
    glosses: list[str]
    features: np.ndarray  # (T, D)
    signer: str = ""  # vide si inconnu


def load_continuous_manifest(data_dir: str | Path) -> list[dict]:
    path = Path(data_dir) / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Manifest introuvable : {path}")
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "glosses" not in row:
            raise ValueError(
                f"L'échantillon {row.get('id')!r} n'a pas de champ 'glosses' "
                "(ce dataset n'est pas un dataset continu)."
            )
        rows.append(row)
    return rows


def load_continuous_samples(
    data_dir: str | Path, use_face: bool = False
) -> list[ContinuousSample]:
    data_dir = Path(data_dir)
    samples: list[ContinuousSample] = []
    for row in load_continuous_manifest(data_dir):
        seq = LandmarkSequence.load(data_dir / row["landmarks"])
        features = sequence_to_features(seq, use_face=use_face)
        samples.append(
            ContinuousSample(
                id=row["id"],
                glosses=[str(g) for g in row["glosses"]],
                features=features,
                signer=str(row.get("signer") or ""),
            )
        )
    return samples


def split_continuous_samples(
    samples: list[ContinuousSample],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[ContinuousSample], list[ContinuousSample]]:
    """Découpe aléatoire des phrases en ``(train, val)``."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction doit être dans [0, 1)")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    if val_fraction > 0 and len(samples) > 1:
        n_val = max(1, min(int(round(len(samples) * val_fraction)), len(samples) - 1))
    else:
        n_val = 0
    val_idx = {int(i) for i in order[:n_val]}
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val
