"""Normalisation des landmarks pour les rendre invariants au signeur.

Chaque frame est recentrée sur le milieu des épaules et mise à l'échelle par la
largeur d'épaules (distance 2D entre les épaules gauche et droite). Cela rend
les coordonnées indépendantes de la position et de la taille du signeur dans
l'image.
"""

from __future__ import annotations

import numpy as np

from .schema import LEFT_SHOULDER, RIGHT_SHOULDER, LandmarkSequence

_EPS = 1e-6


def _shoulder_frame(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcule centre, échelle et validité par frame à partir de la posture.

    Returns:
        center: ``(T, 3)`` (NaN si épaules non détectées).
        scale: ``(T,)`` largeur d'épaules en 2D (NaN si non détectées).
        valid: ``(T,)`` booléen.
    """
    left = pose[:, LEFT_SHOULDER, :]
    right = pose[:, RIGHT_SHOULDER, :]
    valid = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))

    center = np.full((pose.shape[0], 3), np.nan, dtype=np.float32)
    scale = np.full((pose.shape[0],), np.nan, dtype=np.float32)
    if valid.any():
        center[valid] = (left[valid] + right[valid]) / 2.0
        # Distance 2D (x, y) : plus stable que la distance 3D.
        scale[valid] = np.linalg.norm(left[valid, :2] - right[valid, :2], axis=1)
    return center, scale, valid


def normalize(seq: LandmarkSequence) -> LandmarkSequence:
    """Normalise une séquence de landmarks.

    Les frames où les épaules ne sont pas détectées utilisent un repli global
    (médiane des frames valides, ou centre=0 / échelle=1 s'il n'y en a aucune).
    Les entrées ne sont pas modifiées ; une nouvelle séquence est retournée.
    """
    center, scale, valid = _shoulder_frame(seq.pose)

    if valid.any():
        fallback_center = np.nanmedian(center[valid], axis=0).astype(np.float32)
        fallback_scale = float(np.nanmedian(scale[valid]))
    else:
        fallback_center = np.zeros(3, dtype=np.float32)
        fallback_scale = 1.0

    if not np.isfinite(fallback_scale) or fallback_scale < _EPS:
        fallback_scale = 1.0

    center = np.where(valid[:, None], center, fallback_center[None, :]).astype(np.float32)
    scale = np.where(valid, scale, fallback_scale).astype(np.float32)
    # Protège contre les échelles dégénérées frame par frame.
    scale = np.where(np.isfinite(scale) & (scale > _EPS), scale, fallback_scale)

    def _apply(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        return (arr - center[:, None, :]) / scale[:, None, None]

    return LandmarkSequence(
        pose=_apply(seq.pose),
        left_hand=_apply(seq.left_hand),
        right_hand=_apply(seq.right_hand),
        face=_apply(seq.face) if seq.face is not None else None,
    )
