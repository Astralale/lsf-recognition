"""Génère un jeu de données synthétique de landmarks pour valider le pipeline.

Ce jeu ne représente PAS de vrais signes LSF : il sert uniquement à vérifier
que l'extraction de features, l'entraînement, l'export ONNX et l'inférence
fonctionnent de bout en bout (utile pour les tests et les démos techniques).

Chaque classe a une trajectoire distincte de la main droite dans le repère
normalisé (épaules à ±0.5, centre en 0).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import HAND_COUNT, LEFT_SHOULDER, POSE_COUNT, RIGHT_SHOULDER, LandmarkSequence

SYNTHETIC_SIGNS: tuple[str, ...] = ("BONJOUR", "MERCI", "OUI", "NON", "MANGER")


def _hand_trajectory(gloss: str, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trajectoire (x, y) du poignet droit pour un temps normalisé ``u ∈ [0, 1]``."""
    if gloss == "BONJOUR":
        return 0.30 + 0.03 * np.sin(2 * np.pi * u), -0.15 + 0.30 * u
    if gloss == "MERCI":
        angle = 2 * np.pi * u
        return 0.28 + 0.12 * np.cos(angle), 0.05 + 0.12 * np.sin(angle)
    if gloss == "OUI":
        return 0.30 + 0.0 * u, 0.05 + 0.15 * np.sin(4 * np.pi * u)
    if gloss == "NON":
        return 0.25 + 0.15 * np.sin(4 * np.pi * u), 0.05 + 0.0 * u
    if gloss == "MANGER":
        return 0.32 - 0.22 * u, 0.18 - 0.25 * u
    raise ValueError(f"Signe synthétique inconnu : {gloss!r}")


def _synthesize_sample(gloss: str, rng: np.random.Generator) -> LandmarkSequence:
    t = int(rng.integers(20, 49))
    u = np.linspace(0.0, 1.0, t)

    hx, hy = _hand_trajectory(gloss, u)
    ox, oy = rng.normal(0.0, 0.025, size=2)
    hx = hx + ox + rng.normal(0.0, 0.012, size=t)
    hy = hy + oy + rng.normal(0.0, 0.012, size=t)

    right = np.zeros((t, HAND_COUNT, 3), dtype=np.float32)
    right[:, :, 0] = hx[:, None]
    right[:, :, 1] = hy[:, None]
    right += rng.normal(0.0, 0.02, size=(1, HAND_COUNT, 3)).astype(np.float32)

    left = np.zeros((t, HAND_COUNT, 3), dtype=np.float32)
    left[:, :, 0] = -0.35 + rng.normal(0.0, 0.02)
    left[:, :, 1] = 0.25 + rng.normal(0.0, 0.02)
    left += rng.normal(0.0, 0.02, size=(1, HAND_COUNT, 3)).astype(np.float32)

    pose = np.zeros((t, POSE_COUNT, 3), dtype=np.float32)
    pose[:, LEFT_SHOULDER] = [-0.5, 0.0, 0.0]
    pose[:, RIGHT_SHOULDER] = [0.5, 0.0, 0.0]

    return LandmarkSequence(pose=pose, left_hand=left, right_hand=right)


def generate_synthetic_dataset(
    output_dir: str | Path,
    signs: tuple[str, ...] = SYNTHETIC_SIGNS,
    samples_per_sign: int = 12,
    seed: int = 0,
) -> list[dict]:
    """Écrit un dataset synthétique au format ``processed`` (manifest + .npz)."""
    output_dir = Path(output_dir)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for gloss in signs:
        for k in range(samples_per_sign):
            stem = f"synthetic_{k:03d}"
            seq = _synthesize_sample(gloss, rng)
            rel = f"landmarks/{gloss}/{stem}.npz"
            seq.save(output_dir / rel)
            rows.append(
                {
                    "id": f"{gloss}/{stem}",
                    "gloss": gloss,
                    "video": "",
                    "landmarks": rel,
                    "n_frames": seq.n_frames,
                    "has_face": False,
                    "presence": {"pose": 1.0, "left_hand": 1.0, "right_hand": 1.0},
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def _rest_segment(n_frames: int, rng: np.random.Generator) -> LandmarkSequence:
    """Segment « repos » : mains immobiles le long du corps, sans signe."""
    pose = np.zeros((n_frames, POSE_COUNT, 3), dtype=np.float32)
    pose[:, LEFT_SHOULDER] = [-0.5, 0.0, 0.0]
    pose[:, RIGHT_SHOULDER] = [0.5, 0.0, 0.0]

    left = np.zeros((n_frames, HAND_COUNT, 3), dtype=np.float32)
    left[:, :, 0] = -0.32 + rng.normal(0.0, 0.01)
    left[:, :, 1] = 0.35 + rng.normal(0.0, 0.01)
    left += rng.normal(0.0, 0.012, size=(n_frames, 1, 3)).astype(np.float32)

    right = np.zeros((n_frames, HAND_COUNT, 3), dtype=np.float32)
    right[:, :, 0] = 0.32 + rng.normal(0.0, 0.01)
    right[:, :, 1] = 0.35 + rng.normal(0.0, 0.01)
    right += rng.normal(0.0, 0.012, size=(n_frames, 1, 3)).astype(np.float32)

    return LandmarkSequence(pose=pose, left_hand=left, right_hand=right)


def _concat_sequences(parts: list[LandmarkSequence]) -> LandmarkSequence:
    return LandmarkSequence(
        pose=np.concatenate([p.pose for p in parts], axis=0),
        left_hand=np.concatenate([p.left_hand for p in parts], axis=0),
        right_hand=np.concatenate([p.right_hand for p in parts], axis=0),
    )


def generate_synthetic_continuous_dataset(
    output_dir: str | Path,
    signs: tuple[str, ...] = SYNTHETIC_SIGNS,
    n_phrases: int = 200,
    min_signs: int = 2,
    max_signs: int = 4,
    rest_frames: tuple[int, int] = (6, 10),
    seed: int = 0,
) -> list[dict]:
    """Écrit un dataset synthétique **continu** : phrases de 2 à 4 signes.

    Chaque phrase = repos + signe + repos + signe + … + repos. Le manifest
    contient ``glosses`` (la séquence cible pour CTC) au lieu d'un seul gloss.
    Les combinaisons de signes sont uniques (utile pour un jeu de validation
    sur des phrases non vues).
    """
    output_dir = Path(output_dir)
    rng = np.random.default_rng(seed)
    n_sign_types = len(signs)
    seen: set[tuple[str, ...]] = set()
    rows: list[dict] = []

    attempt = 0
    index = 0
    while index < n_phrases and attempt < n_phrases * 50:
        attempt += 1
        k = int(rng.integers(min_signs, max_signs + 1))
        phrase = [str(signs[int(rng.integers(0, n_sign_types))]) for _ in range(k)]
        for j in range(1, k):
            while phrase[j] == phrase[j - 1]:
                phrase[j] = str(signs[int(rng.integers(0, n_sign_types))])
        key = tuple(phrase)
        if key in seen:
            continue
        seen.add(key)

        parts: list[LandmarkSequence] = [_rest_segment(int(rng.integers(*rest_frames)), rng)]
        for j, gloss in enumerate(phrase):
            parts.append(_synthesize_sample(gloss, rng))
            if j < k - 1:
                parts.append(_rest_segment(int(rng.integers(*rest_frames)), rng))
        parts.append(_rest_segment(int(rng.integers(*rest_frames)), rng))

        seq = _concat_sequences(parts)
        stem = f"phrase_{index:04d}"
        rel = f"landmarks/{stem}.npz"
        seq.save(output_dir / rel)
        rows.append(
            {
                "id": stem,
                "glosses": phrase,
                "landmarks": rel,
                "n_frames": seq.n_frames,
                "has_face": False,
                "presence": {"pose": 1.0, "left_hand": 1.0, "right_hand": 1.0},
            }
        )
        index += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows
