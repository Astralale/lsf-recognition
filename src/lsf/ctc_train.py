"""Entraînement du modèle continu (Transformer + CTC)."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .ctc_data import ContinuousSample, load_continuous_samples, split_continuous_samples
from .ctc_model import (
    ContinuousSignClassifier,
    greedy_decode_logits,
    save_ctc_checkpoint,
)
from .dataset import split_by_signer
from .features import feature_layout
from .vocabulary import gloss_to_french


@dataclass
class CtcTrainConfig:
    epochs: int = 150
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    max_frames: int = 320
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    val_fraction: float = 0.2
    seed: int = 42
    noise_std: float = 0.0
    use_face: bool = False
    blank_index: int = 0
    eval_every: int = 5
    val_by_signer: bool = False


class ContinuousDataset(Dataset):
    """Dataset CTC : ``(features (T, D), cibles 1-based)``."""

    def __init__(
        self,
        samples: list[ContinuousSample],
        gloss_to_idx: dict[str, int],
        *,
        augment: bool = False,
        noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.samples = samples
        self.gloss_to_idx = gloss_to_idx
        self.augment = augment
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        feats = sample.features
        if self.augment and self.noise_std > 0:
            feats = feats + self.rng.normal(0.0, self.noise_std, feats.shape).astype(np.float32)
        target = [self.gloss_to_idx[g] for g in sample.glosses]
        return (
            torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)),
            torch.tensor(target, dtype=torch.long),
        )


def ctc_collate(batch):
    """Pad les séquences à la longueur max du batch ; concatène les cibles."""
    max_t = max(item[0].shape[0] for item in batch)
    dim = batch[0][0].shape[1]
    feats = torch.zeros((len(batch), max_t, dim), dtype=torch.float32)
    input_lengths = torch.zeros(len(batch), dtype=torch.long)
    targets: list[torch.Tensor] = []
    target_lengths = torch.zeros(len(batch), dtype=torch.long)
    for i, (f, t) in enumerate(batch):
        feats[i, : f.shape[0]] = f
        input_lengths[i] = f.shape[0]
        targets.append(t)
        target_lengths[i] = t.numel()
    return feats, input_lengths, torch.cat(targets), target_lengths


def _decode_sample(
    model: nn.Module,
    feats: np.ndarray,
    classes: list[str],
    blank_index: int,
) -> list[str]:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)).unsqueeze(0)
        logits = model(x)[0].cpu().numpy()
    return greedy_decode_logits(logits, classes, blank_index)


def edit_distance(a: list[str], b: list[str]) -> int:
    """Distance de Levenshtein entre deux séquences de glosses."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def _evaluate(
    model: nn.Module,
    samples: list[ContinuousSample],
    classes: list[str],
    blank_index: int,
) -> dict:
    preds = [_decode_sample(model, s.features, classes, blank_index) for s in samples]
    exact = sum(p == s.glosses for p, s in zip(preds, samples)) / max(len(samples), 1)
    errors = sum(edit_distance(p, s.glosses) for p, s in zip(preds, samples))
    tokens = sum(len(s.glosses) for s in samples)
    return {
        "phrase_acc": float(exact),
        "gloss_error_rate": float(errors / max(tokens, 1)),
        "predictions": preds,
    }


def train_ctc(
    data_dir: str | Path,
    config: CtcTrainConfig,
    output: str | Path,
) -> dict:
    """Entraîne un ``ContinuousSignClassifier`` avec perte CTC et sauvegarde le checkpoint."""
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    samples = load_continuous_samples(data_dir, use_face=config.use_face)
    if not samples:
        raise ValueError("Aucun échantillon continu dans le manifest.")

    classes = sorted({g for s in samples for g in s.glosses})
    if len(classes) < 2:
        raise ValueError("Il faut au moins 2 glosses différentes pour entraîner un modèle CTC.")
    gloss_to_idx = {g: i + 1 for i, g in enumerate(classes)}  # 1-based, 0 = blank

    input_dim = int(samples[0].features.shape[1])
    for sample in samples:
        if sample.features.shape[1] != input_dim:
            raise ValueError(f"Dimension de features incohérente pour {sample.id}")
        if sample.features.shape[0] > config.max_frames:
            raise ValueError(
                f"{sample.id} fait {sample.features.shape[0]} frames > max_frames={config.max_frames}"
            )

    split = split_by_signer if config.val_by_signer else split_continuous_samples
    train_samples, val_samples = split(samples, config.val_fraction, config.seed)
    if not train_samples:
        raise ValueError("Jeu d'entraînement vide.")

    train_ds = ContinuousDataset(
        train_samples,
        gloss_to_idx,
        augment=config.noise_std > 0,
        noise_std=config.noise_std,
        seed=config.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=ctc_collate,
    )

    model = ContinuousSignClassifier(
        input_dim=input_dim,
        num_classes=len(classes),
        max_frames=config.max_frames,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        blank_index=config.blank_index,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.CTCLoss(blank=config.blank_index, zero_infinity=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs)
    )

    best_score: tuple[float, float] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for feats, input_lengths, targets, target_lengths in train_loader:
            optimizer.zero_grad()
            logits = model(feats)  # (B, ceil(T/4), V)
            # Longueurs de sortie après le sous-échantillonnage ×4 du front-end.
            output_lengths = (input_lengths + 3) // 4
            log_probs = nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)  # (T', B, V)
            loss = criterion(log_probs, targets, output_lengths, target_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1
        scheduler.step()

        metrics: dict = {"epoch": epoch, "train_loss": loss_sum / max(n_batches, 1)}
        should_eval = bool(val_samples) and (
            epoch == 1 or epoch == config.epochs or epoch % max(1, config.eval_every) == 0
        )
        if should_eval:
            val_metrics = _evaluate(model, val_samples, classes, config.blank_index)
            metrics["val_phrase_acc"] = val_metrics["phrase_acc"]
            metrics["val_gloss_error_rate"] = val_metrics["gloss_error_rate"]
            score = (val_metrics["gloss_error_rate"], -val_metrics["phrase_acc"])
            if best_score is None or score < best_score:
                best_score = score
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
        history.append(metrics)

        if should_eval or epoch == 1:
            msg = f"epoch {epoch:3d} | train_loss {metrics['train_loss']:.4f}"
            if "val_phrase_acc" in metrics:
                msg += (
                    f" | val_phrase_acc {metrics['val_phrase_acc']:.3f}"
                    f" | val_GER {metrics['val_gloss_error_rate']:.3f}"
                )
            print(msg, flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val: dict | None = None
    if val_samples:
        final_val = _evaluate(model, val_samples, classes, config.blank_index)

    fr_map = gloss_to_french()
    gloss_fr = {g: fr_map.get(g, g.lower()) for g in classes}

    save_ctc_checkpoint(
        output,
        model,
        classes=classes,
        gloss_fr=gloss_fr,
        use_face=config.use_face,
        feature_layout=feature_layout(config.use_face),
        extra={
            "train_config": asdict(config),
            "history": history,
            "best_gloss_error_rate": None if best_score is None else best_score[0],
            "val_phrase_acc": None if final_val is None else final_val["phrase_acc"],
            "val_gloss_error_rate": None if final_val is None else final_val["gloss_error_rate"],
        },
    )

    return {
        "checkpoint": str(output),
        "classes": classes,
        "input_dim": input_dim,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "val_phrase_acc": None if final_val is None else final_val["phrase_acc"],
        "val_gloss_error_rate": None if final_val is None else final_val["gloss_error_rate"],
        "val_examples": (
            []
            if final_val is None
            else [
                {"target": s.glosses, "pred": p}
                for s, p in zip(val_samples, final_val["predictions"])
            ]
        ),
        "history": history,
    }
