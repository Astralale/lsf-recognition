"""Chargement du vocabulaire de référence (glosses LSF → français)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_VOCABULARY_PATH = Path(__file__).resolve().parents[2] / "config" / "vocabulary.yaml"
EXTRA_LABELS_PATH = Path(__file__).resolve().parents[2] / "config" / "real_labels.yaml"


@dataclass(frozen=True)
class Sign:
    """Un signe du vocabulaire : gloss normalisée, sens français, catégorie."""

    gloss: str
    fr: str
    category: str


def load_vocabulary(path: str | Path | None = None) -> list[Sign]:
    """Charge le vocabulaire YAML et retourne la liste des signes.

    Raises:
        ValueError: si deux signes partagent la même gloss.
    """
    path = Path(path) if path is not None else DEFAULT_VOCABULARY_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    signs: list[Sign] = []
    for category in data.get("categories", []):
        cat_id = category["id"]
        for entry in category.get("signs", []):
            signs.append(
                Sign(gloss=str(entry["gloss"]), fr=str(entry["fr"]), category=cat_id)
            )

    glosses = [s.gloss for s in signs]
    duplicates = {g for g in glosses if glosses.count(g) > 1}
    if duplicates:
        raise ValueError(f"Glosses en double dans le vocabulaire : {sorted(duplicates)}")
    return signs


def gloss_to_french(path: str | Path | None = None) -> dict[str, str]:
    """Retourne un dictionnaire ``{gloss: mot français}``.

    Inclut, s'il existe, ``config/real_labels.yaml`` (traductions des signes
    réels collectés hors vocabulaire principal).
    """
    mapping = {sign.gloss: sign.fr for sign in load_vocabulary(path)}
    if path is None and EXTRA_LABELS_PATH.exists():
        with EXTRA_LABELS_PATH.open("r", encoding="utf-8") as fh:
            extra = yaml.safe_load(fh) or {}
        for gloss, fr in extra.items():
            mapping.setdefault(str(gloss), str(fr))
    return mapping
