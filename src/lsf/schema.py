"""Schéma des landmarks MediaPipe Holistic utilisés par le projet.

MediaPipe Holistic fournit trois familles de points (visage, posture, mains).
On conserve chacune dans un tableau séparé de forme ``(T, K, 3)`` en float32,
où ``T`` est le nombre de frames et ``K`` le nombre de landmarks du groupe.
Les points absents (main non détectée, visage non extrait) valent ``NaN``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

POSE_COUNT = 33
HAND_COUNT = 21
# MediaPipe 1.5+ renvoie 478 points (468 du maillage + 10 de l'iris).
# L'extraction s'adapte si une version antérieure n'en renvoie que 468.
FACE_COUNT = 478

# Indices MediaPipe Pose utilisés pour la normalisation.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

# Ordre et taille des groupes de landmarks.
SLOTS: tuple[str, ...] = ("pose", "left_hand", "right_hand", "face")
SLOT_SIZES: dict[str, int] = {
    "pose": POSE_COUNT,
    "left_hand": HAND_COUNT,
    "right_hand": HAND_COUNT,
    "face": FACE_COUNT,
}
# Note : la taille réelle du groupe ``face`` peut être 468 ou 478 selon la
# version de MediaPipe ; les tableaux sauvegardés font foi.


class LandmarkSequence:
    """Séquence de landmarks d'une vidéo.

    Attributes:
        pose: tableau ``(T, 33, 3)``.
        left_hand: tableau ``(T, 21, 3)``.
        right_hand: tableau ``(T, 21, 3)``.
        face: tableau ``(T, 478, 3)`` ou ``None`` si le visage n'a pas été extrait.
    """

    def __init__(
        self,
        pose: np.ndarray,
        left_hand: np.ndarray,
        right_hand: np.ndarray,
        face: np.ndarray | None = None,
    ) -> None:
        self.pose = np.asarray(pose, dtype=np.float32)
        self.left_hand = np.asarray(left_hand, dtype=np.float32)
        self.right_hand = np.asarray(right_hand, dtype=np.float32)
        self.face = None if face is None else np.asarray(face, dtype=np.float32)

    @property
    def n_frames(self) -> int:
        return int(self.pose.shape[0])

    def slot(self, name: str) -> np.ndarray | None:
        """Retourne le tableau d'un groupe (ou ``None`` s'il n'existe pas)."""
        if name not in SLOTS:
            raise KeyError(f"Groupe inconnu : {name!r} (attendu : {SLOTS})")
        return getattr(self, name)

    def presence(self, name: str) -> np.ndarray:
        """Masque booléen ``(T,)`` indiquant les frames où le groupe est détecté."""
        arr = self.slot(name)
        if arr is None:
            return np.zeros(self.n_frames, dtype=bool)
        return ~np.isnan(arr).any(axis=(1, 2))

    def save(self, path: str | Path) -> None:
        """Sauvegarde la séquence dans un fichier ``.npz`` compressé."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pose": self.pose,
            "left_hand": self.left_hand,
            "right_hand": self.right_hand,
        }
        if self.face is not None:
            payload["face"] = self.face
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "LandmarkSequence":
        """Charge une séquence sauvegardée par :meth:`save`."""
        with np.load(path) as data:
            return cls(
                pose=data["pose"],
                left_hand=data["left_hand"],
                right_hand=data["right_hand"],
                face=data["face"] if "face" in data.files else None,
            )
