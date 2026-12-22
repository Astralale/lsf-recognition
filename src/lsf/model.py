"""Modèle de classification de signes isolés.

Architecture :
    features (B, T, D)
      → projection linéaire + embedding positionnel
      → Transformer encoder (norm_first, GELU)
      → LayerNorm + mean pooling temporel
      → tête linéaire (B, num_classes)
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class TransformerBlock(nn.Module):
    """Bloc Transformer pré-norm à attention multi-têtes écrite explicitement.

    On n'utilise pas ``nn.TransformerEncoderLayer`` car son chemin rapide
    (``aten::_transformer_encoder_layer_fwd``) n'est pas exportable en ONNX.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model doit être divisible par n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # (B, T, H, head_dim)
        q = q.transpose(1, 2)  # (B, H, T, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)  # (B, H, T, head_dim)
        out = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.resid_dropout(self.out_proj(out))
        x = x + self.resid_dropout(self.ff(self.norm2(x)))
        return x


class SignClassifier(nn.Module):
    """Classifieur de séquences de landmarks pour signes isolés."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        n_frames: int = 32,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "input_dim": int(input_dim),
            "num_classes": int(num_classes),
            "n_frames": int(n_frames),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "dim_feedforward": int(dim_feedforward),
            "dropout": float(dropout),
        }

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_embedding = nn.Parameter(torch.zeros(1, n_frames, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, dim_feedforward, dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``(B, T, D)`` → logits ``(B, num_classes)``."""
        t = x.shape[1]
        h = self.input_proj(x) + self.pos_embedding[:, :t, :]
        for block in self.blocks:
            h = block(h)
        h = self.norm(h).mean(dim=1)
        return self.head(h)


def save_checkpoint(
    path: str | Path,
    model: SignClassifier,
    *,
    classes: list[str],
    gloss_fr: dict[str, str],
    use_face: bool,
    feature_layout: str,
    extra: dict | None = None,
) -> Path:
    """Sauvegarde le modèle et ses métadonnées pour l'export / l'inférence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_config": dict(model.config),
        "state_dict": model.state_dict(),
        "classes": list(classes),
        "gloss_fr": dict(gloss_fr),
        "use_face": bool(use_face),
        "feature_layout": str(feature_layout),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def init_from_checkpoint(model: SignClassifier, path: str | Path) -> list[str]:
    """Initialise tout le modèle sauf la tête de classification (pré-entraînement).

    Returns:
        Noms des paramètres copiés.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    source = {k: v for k, v in payload["state_dict"].items() if not k.startswith("head.")}
    target = model.state_dict()
    bad = [k for k, v in source.items() if k not in target or target[k].shape != v.shape]
    if bad or len(source) != sum(not k.startswith("head.") for k in target):
        raise ValueError(f"Architecture incompatible avec {path} : {bad or 'couches manquantes'}")
    model.load_state_dict({**target, **source})
    return sorted(source)


def load_checkpoint(path: str | Path) -> tuple[SignClassifier, dict]:
    """Charge un checkpoint sauvegardé par :func:`save_checkpoint`."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = SignClassifier(**payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
