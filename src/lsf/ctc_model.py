"""Modèle de reconnaissance continue : Transformer + tête CTC.

Vocabulaire de sortie : index 0 = blank CTC, index ``i`` (1..C) = classe ``i-1``.
Le modèle produit des logits ``(B, T, C+1)`` pour chaque frame d'entrée.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model import TransformerBlock


class ContinuousSignClassifier(nn.Module):
    """Encodeur Transformer frame-par-frame avec sortie CTC."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        max_frames: int = 320,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        blank_index: int = 0,
    ) -> None:
        super().__init__()
        if blank_index != 0:
            raise ValueError("blank_index doit valoir 0 (les classes sont indexées 1..C)")
        self.config = {
            "input_dim": int(input_dim),
            "num_classes": int(num_classes),
            "max_frames": int(max_frames),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "dim_feedforward": int(dim_feedforward),
            "dropout": float(dropout),
            "blank_index": int(blank_index),
        }
        self.vocab_size = int(num_classes) + 1

        # Front-end convolutif temporel avec sous-échantillonnage ×4 :
        # capte les motifs de mouvement locaux et raccourcit la séquence pour
        # l'attention et l'alignement CTC (T → ceil(T/4)).
        self.frontend = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        pos_len = max_frames // 4 + 2
        self.pos_embedding = nn.Parameter(torch.zeros(1, pos_len, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, dim_feedforward, dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``(B, T, D)`` → logits ``(B, ceil(T/4), C+1)``."""
        t = x.shape[1]
        if t > self.config["max_frames"]:
            raise ValueError(f"T={t} dépasse max_frames={self.config['max_frames']}")
        h = self.frontend(x.transpose(1, 2)).transpose(1, 2)  # (B, T', d_model)
        h = h + self.pos_embedding[:, : h.shape[1], :]
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


def greedy_decode_logits(
    logits: np.ndarray,
    classes: list[str],
    blank_index: int = 0,
) -> list[str]:
    """Décodage CTC glouton : collapse des répétitions puis suppression des blanks."""
    ids = np.asarray(logits).argmax(axis=-1)
    decoded: list[str] = []
    prev = -1
    for raw in ids:
        idx = int(raw)
        if idx != prev and idx != blank_index:
            decoded.append(classes[idx - 1])
        prev = idx
    return decoded


def save_ctc_checkpoint(
    path: str | Path,
    model: ContinuousSignClassifier,
    *,
    classes: list[str],
    gloss_fr: dict[str, str],
    use_face: bool,
    feature_layout: str,
    extra: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "kind": "ctc",
        "model_config": dict(model.config),
        "state_dict": model.state_dict(),
        "classes": list(classes),
        "gloss_fr": dict(gloss_fr),
        "use_face": bool(use_face),
        "feature_layout": str(feature_layout),
        "blank_index": 0,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_ctc_checkpoint(path: str | Path) -> tuple[ContinuousSignClassifier, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = ContinuousSignClassifier(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
