"""Entraînement du classifieur de signes isolés (PyTorch)."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .dataset import Sample, filter_min_samples, load_samples, split_by_signer, split_samples
from .features import feature_layout, harmonize_features, resample_features
from .model import SignClassifier, init_from_checkpoint, save_checkpoint
from .vocabulary import gloss_to_french


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    n_frames: int = 32
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    val_fraction: float = 0.2
    seed: int = 42
    noise_std: float = 0.01
    label_smoothing: float = 0.0
    use_face: bool = False
    trim: bool = True
    min_samples: int = 1
    min_hand_presence: float = 0.0
    val_by_signer: bool = False
    harmonize: bool = False
    init_from: str | None = None
    glosses: tuple[str, ...] | None = None


class SignDataset(Dataset):
    """Dataset PyTorch : features variables → ré-échantillonnage à ``n_frames``."""

    def __init__(
        self,
        samples: list[Sample],
        gloss_to_idx: dict[str, int],
        n_frames: int,
        *,
        augment: bool = False,
        noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.samples = samples
        self.gloss_to_idx = gloss_to_idx
        self.n_frames = n_frames
        self.augment = augment
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, feats: np.ndarray) -> np.ndarray:
        out = feats.copy()
        if self.noise_std > 0:
            out = out + self.rng.normal(0.0, self.noise_std, out.shape).astype(np.float32)
        if out.shape[0] > 6 and self.rng.random() < 0.5:
            # Légère variation de vitesse : on garde une portion aléatoire.
            t = out.shape[0]
            i0 = int(self.rng.uniform(0.0, 0.15) * (t - 1))
            i1 = max(i0 + 2, int(self.rng.uniform(0.85, 1.0) * (t - 1)) + 1)
            out = out[i0:i1]
        return out.astype(np.float32)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        feats = self._augment(sample.features) if self.augment else sample.features
        x = resample_features(feats, self.n_frames)
        return torch.from_numpy(x), self.gloss_to_idx[sample.gloss]


def _collect_predictions(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(y.cpu().numpy())
    return np.concatenate(preds), np.concatenate(labels)


def _confusion_matrix(labels: np.ndarray, preds: np.ndarray, n_classes: int) -> list[list[int]]:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for y, p in zip(labels, preds):
        cm[int(y), int(p)] += 1
    return cm.tolist()


def train_model(
    processed_dir: str | Path,
    config: TrainConfig,
    output: str | Path,
) -> dict:
    """Entraîne un ``SignClassifier`` et sauvegarde le checkpoint.

    Returns:
        Un dictionnaire de métriques (meilleure accuracy val, historique, classes…).
    """
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    samples = load_samples(
        processed_dir,
        use_face=config.use_face,
        trim=config.trim,
        min_hand_presence=config.min_hand_presence,
    )
    if config.glosses is not None:
        samples = [s for s in samples if s.gloss in set(config.glosses)]
    samples = filter_min_samples(samples, config.min_samples)
    if config.harmonize:
        if config.use_face:
            raise ValueError("harmonize et use_face sont incompatibles.")
        for sample in samples:
            sample.features = harmonize_features(sample.features)
    if not samples:
        raise ValueError("Aucun échantillon dans le manifest.")

    classes = sorted({s.gloss for s in samples})
    if len(classes) < 2:
        raise ValueError("Il faut au moins 2 glosses différentes pour entraîner un classifieur.")
    gloss_to_idx = {g: i for i, g in enumerate(classes)}

    input_dim = int(samples[0].features.shape[1])
    for sample in samples:
        if sample.features.shape[1] != input_dim:
            raise ValueError(
                f"Dimension de features incohérente pour {sample.id} : "
                f"{sample.features.shape[1]} != {input_dim}"
            )

    split = split_by_signer if config.val_by_signer else split_samples
    train_samples, val_samples = split(samples, config.val_fraction, config.seed)
    if not train_samples:
        raise ValueError("Jeu d'entraînement vide.")
    if not any(s.gloss == v.gloss for s in train_samples for v in val_samples):
        raise ValueError("Le découpage n'a placé aucune classe dans le jeu de validation.")

    train_ds = SignDataset(
        train_samples,
        gloss_to_idx,
        config.n_frames,
        augment=True,
        noise_std=config.noise_std,
        seed=config.seed,
    )
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = (
        DataLoader(
            SignDataset(val_samples, gloss_to_idx, config.n_frames),
            batch_size=config.batch_size,
        )
        if val_samples
        else None
    )

    model = SignClassifier(
        input_dim=input_dim,
        num_classes=len(classes),
        n_frames=config.n_frames,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
    )
    if config.init_from:
        init_from_checkpoint(model, config.init_from)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs)
    )

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * y.numel()
            n_seen += int(y.numel())
        scheduler.step()

        metrics: dict = {"epoch": epoch, "train_loss": train_loss / max(n_seen, 1)}
        if val_loader is not None:
            val_preds, val_labels = _collect_predictions(model, val_loader)
            val_acc = float((val_preds == val_labels).mean())
            metrics["val_acc"] = val_acc
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(metrics)

        if epoch == 1 or epoch == config.epochs or epoch % 5 == 0:
            msg = f"epoch {epoch:3d} | train_loss {metrics['train_loss']:.4f}"
            if "val_acc" in metrics:
                msg += f" | val_acc {metrics['val_acc']:.3f}"
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)

    confusion: list[list[int]] | None = None
    final_val_acc: float | None = None
    if val_loader is not None:
        val_preds, val_labels = _collect_predictions(model, val_loader)
        final_val_acc = float((val_preds == val_labels).mean())
        confusion = _confusion_matrix(val_labels, val_preds, len(classes))
    train_preds, train_labels = _collect_predictions(
        model, DataLoader(train_ds, batch_size=config.batch_size)
    )
    train_acc = float((train_preds == train_labels).mean())

    fr_map = gloss_to_french()
    gloss_fr = {g: fr_map.get(g, g.lower()) for g in classes}

    save_checkpoint(
        output,
        model,
        classes=classes,
        gloss_fr=gloss_fr,
        use_face=config.use_face,
        feature_layout=feature_layout(config.use_face),
        extra={
            "train_config": asdict(config),
            "harmonized": config.harmonize,
            "history": history,
            "best_val_acc": best_val_acc if val_loader is not None else None,
            "final_val_acc": final_val_acc,
            "train_acc": train_acc,
            "confusion_matrix": confusion,
        },
    )

    return {
        "checkpoint": str(output),
        "classes": classes,
        "input_dim": input_dim,
        "n_train": len(train_samples),
        "n_val": len(val_samples),
        "best_val_acc": best_val_acc if val_loader is not None else None,
        "final_val_acc": final_val_acc,
        "train_acc": train_acc,
        "confusion_matrix": confusion,
        "history": history,
    }
