"""Construction des features par frame à partir des landmarks normalisés.

Le vecteur de features d'une frame est la concaténation, pour chaque groupe de
landmarks actif (posture, main gauche, main droite, [visage]), des coordonnées
normalisées à plat (``K * 3`` valeurs, NaN remplacés par 0) suivies d'un
indicateur de présence (1 si le groupe est détecté, 0 sinon).

Sans le visage : ``33*3+1 + 21*3+1 + 21*3+1 = 228`` dimensions.
Avec le visage (478 points) : ``228 + 478*3 + 1 = 1663`` dimensions.
"""

from __future__ import annotations

import numpy as np

from .schema import FACE_COUNT, HAND_COUNT, POSE_COUNT, LandmarkSequence

BASE_SLOTS: tuple[str, ...] = ("pose", "left_hand", "right_hand")
SLOT_LANDMARK_COUNTS: dict[str, int] = {
    "pose": POSE_COUNT,
    "left_hand": HAND_COUNT,
    "right_hand": HAND_COUNT,
    "face": FACE_COUNT,
}


def active_slots(use_face: bool = False) -> tuple[str, ...]:
    """Groupes de landmarks utilisés, dans l'ordre du vecteur de features."""
    return BASE_SLOTS + (("face",) if use_face else ())


def feature_layout(use_face: bool = False) -> str:
    """Identifiant lisible de la disposition des features (stocké dans le modèle)."""
    return "+".join(active_slots(use_face))


def feature_dim(use_face: bool = False, face_count: int = FACE_COUNT) -> int:
    """Dimension du vecteur de features par frame."""
    total = 0
    for name in active_slots(use_face):
        count = face_count if name == "face" else SLOT_LANDMARK_COUNTS[name]
        total += count * 3 + 1  # coordonnées + indicateur de présence
    return total


def sequence_to_features(seq: LandmarkSequence, use_face: bool = False) -> np.ndarray:
    """Convertit une séquence de landmarks en matrice de features ``(T, D)``.

    Args:
        seq: séquence normalisée (les NaN marquent les landmarks absents).
        use_face: inclure les landmarks du visage (``seq.face`` doit exister).
    """
    blocks: list[np.ndarray] = []
    for name in active_slots(use_face):
        arr = seq.slot(name)
        if arr is None:
            raise ValueError(
                f"use_face={use_face} mais la séquence ne contient pas de groupe {name!r}"
            )
        t = arr.shape[0]
        presence = (~np.isnan(arr).any(axis=(1, 2))).astype(np.float32)[:, None]
        clean = np.nan_to_num(arr, nan=0.0).reshape(t, -1)
        blocks.append(clean.astype(np.float32))
        blocks.append(presence)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def trim_to_active(
    features: np.ndarray,
    pad: int = 4,
    min_frames: int = 8,
) -> np.ndarray:
    """Recadre une séquence sur sa partie active (au moins une main détectée).

    Les vidéos réelles contiennent souvent de longues plages de repos avant/après
    le signe. On garde ``pad`` frames de marge de chaque côté. Si aucune main
    n'est détectée ou si le résultat est trop court, la séquence est inchangée.
    """
    if features.shape[1] < 228:
        return features
    left_present = features[:, 163] > 0.5  # fin du bloc left_hand (21*3+1)
    right_present = features[:, 227] > 0.5  # fin du bloc right_hand
    active = left_present | right_present
    idx = np.where(active)[0]
    if len(idx) == 0:
        return features
    start = max(0, int(idx[0]) - pad)
    end = min(features.shape[0], int(idx[-1]) + pad + 1)
    if end - start < min_frames:
        return features
    return features[start:end]


def harmonize_features(features: np.ndarray) -> np.ndarray:
    """Aligne des features de provenances différentes (sans visage).

    - points de pose 23 à 32 (hanches, jambes) mis à 0 : absents de certains
      corpus et sans information pour les signes ;
    - main détectée au moins une fois : frames manquantes interpolées (valeur la
      plus proche aux bords) et indicateur de présence à 1. Une main jamais
      détectée reste absente.

    À appliquer après :func:`trim_to_active`, qui utilise la présence des mains.
    """
    out = np.array(features, dtype=np.float32)
    out[:, 23 * 3 : POSE_COUNT * 3] = 0.0
    frames = np.arange(len(out))
    start = POSE_COUNT * 3 + 1
    for _ in range(2):
        flag = start + HAND_COUNT * 3
        seen = np.where(out[:, flag] > 0.5)[0]
        if 0 < len(seen) < len(out):
            for j in range(start, flag):
                out[:, j] = np.interp(frames, seen, out[seen, j])
            out[:, flag] = 1.0
        start = flag + 1
    return out


def resample_features(features: np.ndarray, n_frames: int) -> np.ndarray:
    """Ré-échantillonne une séquence ``(T, D)`` à ``n_frames`` frames (linéaire)."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"features doit être de forme (T, D), reçu {features.shape}")
    if n_frames <= 0:
        raise ValueError("n_frames doit être positif")
    t = features.shape[0]
    if t == n_frames:
        return features.copy()
    if t == 1:
        return np.repeat(features, n_frames, axis=0)

    src = np.linspace(0.0, 1.0, t)
    dst = np.linspace(0.0, 1.0, n_frames)
    out = np.empty((n_frames, features.shape[1]), dtype=np.float32)
    for j in range(features.shape[1]):
        out[:, j] = np.interp(dst, src, features[:, j])
    return out
