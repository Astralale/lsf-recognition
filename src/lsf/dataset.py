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
    signer: str = ""  # vide si inconnu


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
    min_hand_presence: float = 0.0,
) -> list[Sample]:
    """Charge chaque échantillon du manifest et calcule ses features ``(T, D)``.

    Args:
        trim: recadrer sur la partie active (mains détectées) pour retirer les
            plages de repos en début/fin de clip.
        min_hand_presence: écarter les clips dont la meilleure main est
            détectée sur moins de cette fraction de frames (champ ``presence``
            du manifest ; 0 = tout garder).
    """
    processed_dir = Path(processed_dir)
    samples: list[Sample] = []
    for row in load_manifest(processed_dir):
        if min_hand_presence > 0:
            presence = row.get("presence") or {}
            hands = max(presence.get("left_hand", 1.0), presence.get("right_hand", 1.0))
            if hands < min_hand_presence:
                continue
        seq = LandmarkSequence.load(processed_dir / row["landmarks"])
        features = sequence_to_features(seq, use_face=use_face)
        if trim:
            features = trim_to_active(features)
        samples.append(
            Sample(
                id=row["id"],
                gloss=row["gloss"],
                features=features,
                signer=str(row.get("signer") or ""),
            )
        )
    return samples


def filter_min_samples(samples: list[Sample], min_samples: int) -> list[Sample]:
    """Garde uniquement les glosses ayant au moins ``min_samples`` échantillons."""
    if min_samples <= 1:
        return list(samples)
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.gloss] = counts.get(sample.gloss, 0) + 1
    return [s for s in samples if counts[s.gloss] >= min_samples]


def split_by_signer(samples: list, val_fraction: float = 0.2, seed: int = 42) -> tuple[list, list]:
    """Découpe en ``(train, val)`` sans signeur commun (isolé ou continu).

    Des signeurs tirés au hasard vont en validation jusqu'à atteindre
    ``val_fraction`` des échantillons.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction doit être dans ]0, 1[")
    if any(not s.signer for s in samples):
        raise ValueError("Découpage par signeur : champ 'signer' absent du manifest.")
    signers = sorted({s.signer for s in samples})
    if len(signers) < 2:
        raise ValueError("Découpage par signeur : il faut au moins 2 signeurs.")
    rng = np.random.default_rng(seed)
    held_out: set[str] = set()
    n_val = 0
    for i in rng.permutation(len(signers))[:-1]:
        if n_val >= val_fraction * len(samples):
            break
        held_out.add(signers[int(i)])
        n_val += sum(s.signer == signers[int(i)] for s in samples)
    train = [s for s in samples if s.signer not in held_out]
    val = [s for s in samples if s.signer in held_out]
    return train, val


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
