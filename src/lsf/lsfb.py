"""Conversion de LSFB-CONT (langue des signes de Belgique francophone) vers le pipeline.

Source : https://huggingface.co/datasets/ppoitier/lsfb-cont — CC BY-NC-SA 4.0.
La LSFB est proche de la LSF mais distincte : une glose identique ne garantit pas
un signe identique. Les sorties vont donc dans des dossiers séparés (``*_nc``).

Entrée (écrite par ``scripts/fetch_lsfb.py``), par enregistrement ``<id>`` à 50 i/s :

- ``<id>.pose.upper_pose.npy`` ``(T, 23, 3)`` : points 0 à 22 de MediaPipe Pose ;
- ``<id>.pose.{left,right}_hand.npy`` ``(T, 21, 3)`` : mains MediaPipe ;
- ``<id>.annotations.both_hands.json`` : segments ``{start_ms, end_ms, lemma,
  sign_type, …}`` des deux mains réunies ;
- ``<id>.signer.txt`` : identifiant anonyme du signeur.

Gloses : le lemme est seulement mis en majuscules sans accents (convention du
projet). Les variantes (``aller.1``, ``papa.8``) sont des signes différents et ne
sont ni fusionnées ni renommées.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .collect import _presence, _write_manifest
from .normalize import normalize
from .schema import HAND_COUNT, POSE_COUNT, LandmarkSequence

SOURCE = "lsfb-cont"
LICENSE = "CC BY-NC-SA 4.0"
SOURCE_FPS = 50
UPPER_POSE_COUNT = 23
ANNOTATION_SUFFIX = ".annotations.both_hands.json"
# Chevauchement toléré entre deux signes successifs (imprécision d'annotation).
OVERLAP_TOLERANCE_MS = 60

_GLOSS_RE = re.compile(r"[A-Z0-9][A-Z0-9.'\-]*")


@dataclass(frozen=True)
class Segment:
    """Unité annotée ; ``gloss`` vaut ``None`` si elle n'est pas exploitable."""

    start_ms: int
    end_ms: int
    gloss: str | None


def lemma_to_gloss(lemma: str | None) -> str | None:
    """Lemme LSFB → glose (majuscules, sans accents), ``None`` si notation atypique."""
    text = unicodedata.normalize("NFD", (lemma or "").strip())
    text = "".join(c for c in text if not unicodedata.combining(c)).upper()
    return text if _GLOSS_RE.fullmatch(text) else None


def parse_annotations(rows: Iterable[dict]) -> list[Segment]:
    """Trie les segments et réunit les doublons main gauche / main droite.

    Les unités non lexicales (pointages, signes illustratifs, bouées…) sont
    conservées avec ``gloss=None`` : elles interrompent les phrases.
    """
    merged: list[Segment] = []
    for row in sorted(rows, key=lambda r: (r["start_ms"], r["end_ms"])):
        gloss = lemma_to_gloss(row.get("lemma")) if row.get("sign_type") == "lexical" else None
        seg = Segment(int(row["start_ms"]), int(row["end_ms"]), gloss)
        if merged and gloss and merged[-1].gloss == gloss and seg.start_ms < merged[-1].end_ms:
            last = merged[-1]
            merged[-1] = Segment(last.start_ms, max(last.end_ms, seg.end_ms), gloss)
        else:
            merged.append(seg)
    return merged


def _overlaps(segments: list[Segment]) -> list[bool]:
    """Segments réalisés en même temps qu'un autre (ordre ambigu)."""
    flags = [False] * len(segments)
    latest = None  # indice du segment qui se termine le plus tard jusqu'ici
    for i, seg in enumerate(segments):
        if latest is not None and seg.start_ms < segments[latest].end_ms - OVERLAP_TOLERANCE_MS:
            flags[i] = flags[latest] = True
        if latest is None or seg.end_ms > segments[latest].end_ms:
            latest = i
    return flags


def _chunk(run: list[int], min_signs: int, max_signs: int) -> list[list[int]]:
    """Découpe une suite en morceaux de taille ``min_signs`` à ``max_signs``."""
    chunks: list[list[int]] = []
    while len(run) >= min_signs:
        size = min(max_signs, len(run))
        rest = len(run) - size
        if 0 < rest < min_signs and size - (min_signs - rest) >= min_signs:
            size -= min_signs - rest
        chunks.append(run[:size])
        run = run[size:]
    return chunks


def find_phrases(
    segments: list[Segment],
    allowed: set[str],
    min_signs: int = 2,
    max_signs: int = 4,
    max_gap_ms: int = 500,
) -> list[list[int]]:
    """Suites de signes lexicaux consécutifs, en indices de ``segments``.

    Un signe hors ``allowed``, une unité non lexicale, un chevauchement ou une
    pause de plus de ``max_gap_ms`` coupe la phrase : la cible décrit ainsi tous
    les signes visibles dans l'extrait.
    """
    overlaps = _overlaps(segments)
    phrases: list[list[int]] = []
    run: list[int] = []
    for i, seg in enumerate(segments):
        usable = seg.gloss in allowed and not overlaps[i]
        if run and (not usable or seg.start_ms - segments[run[-1]].end_ms > max_gap_ms):
            phrases.extend(_chunk(run, min_signs, max_signs))
            run = []
        if usable:
            run.append(i)
    phrases.extend(_chunk(run, min_signs, max_signs))
    return phrases


def _window(
    segments: list[Segment], first: int, last: int, margin_ms: int, n_frames: int
) -> tuple[int, int]:
    """Bornes en frames, avec une marge qui n'empiète pas sur les voisins."""
    start, end = segments[first].start_ms, segments[last].end_ms
    lo, hi = start - margin_ms, end + margin_ms
    if first > 0:
        lo = max(lo, min(start, segments[first - 1].end_ms))
    if last + 1 < len(segments):
        hi = min(hi, max(end, segments[last + 1].start_ms))
    a = max(0, int(round(lo * SOURCE_FPS / 1000)))
    b = min(n_frames, int(round(hi * SOURCE_FPS / 1000)))
    return a, b


def build_sequence(pose: np.ndarray, left: np.ndarray, right: np.ndarray) -> LandmarkSequence:
    """Assemble et normalise un extrait au schéma du projet (33 points de pose).

    Les points 23 à 32 (hanches, jambes) n'existent pas dans LSFB-CONT. Ils sont
    mis à 0 *après* normalisation, valeur que ``features`` donne aux points absents.
    """
    if pose.shape[1:] != (UPPER_POSE_COUNT, 3) or left.shape[1:] != (HAND_COUNT, 3):
        raise ValueError(f"Formes inattendues : pose {pose.shape}, main {left.shape}")
    full = np.full((pose.shape[0], POSE_COUNT, 3), np.nan, dtype=np.float32)
    full[:, :UPPER_POSE_COUNT] = pose
    seq = normalize(LandmarkSequence(pose=full, left_hand=left, right_hand=right))
    seq.pose[:, UPPER_POSE_COUNT:] = 0.0
    return seq


def _cap_isolated(candidates: list[dict], max_per_gloss: int, seed: int) -> list[dict]:
    """Limite chaque glose en alternant les signeurs (diversité maximale)."""
    rng = np.random.default_rng(seed)
    by_gloss: dict[str, dict[str, list[dict]]] = {}
    for cand in candidates:
        by_gloss.setdefault(cand["gloss"], {}).setdefault(cand["signer"], []).append(cand)
    kept: list[dict] = []
    for gloss in sorted(by_gloss):
        queues = []
        for signer in sorted(by_gloss[gloss]):
            group = by_gloss[gloss][signer]
            queues.append([group[int(i)] for i in rng.permutation(len(group))])
        picked = 0
        while picked < max_per_gloss and any(queues):
            for queue in queues:
                if queue and picked < max_per_gloss:
                    kept.append(queue.pop())
                    picked += 1
    return kept


def convert_lsfb(
    input_dir: str | Path,
    vocabulary: set[str],
    isolated_output: str | Path = "data/processed_nc",
    continuous_output: str | Path | None = "data/continuous_nc",
    *,
    min_count: int = 50,
    isolated_min_count: int | None = None,
    max_per_gloss: int = 60,
    min_signs: int = 2,
    max_signs: int = 4,
    max_gap_ms: int = 500,
    margin_ms: int = 80,
    stride: int = 2,
    max_frames: int = 320,
    min_frames: int = 4,
    seed: int = 0,
) -> dict:
    """Convertit les enregistrements en datasets isolé et continu.

    Args:
        vocabulary: gloses retenues pour les signes isolés (égalité stricte).
        continuous_output: ``None`` pour ne produire que les signes isolés.
        isolated_min_count: ajoute aux signes isolés toute glose vue au moins N fois
            (pré-entraînement).
        min_count: occurrences minimales d'une glose pour figurer dans les phrases.
        stride: sous-échantillonnage temporel (2 : 50 → 25 i/s, proche de la webcam).
    """
    input_dir = Path(input_dir)
    isolated_output = Path(isolated_output)
    if continuous_output is not None:
        continuous_output = Path(continuous_output)
    files = sorted(input_dir.rglob(f"*{ANNOTATION_SUFFIX}"))
    if not files:
        raise FileNotFoundError(f"Aucune annotation LSFB dans {input_dir}")

    records = []
    counts: Counter[str] = Counter()
    for path in files:
        base = str(path)[: -len(ANNOTATION_SUFFIX)]
        segments = parse_annotations(json.loads(path.read_text(encoding="utf-8")))
        signer = Path(base + ".signer.txt").read_text(encoding="utf-8").strip()
        records.append((base, signer, segments))
        counts.update(s.gloss for s in segments if s.gloss)
    allowed = {g for g, n in counts.items() if n >= min_count}
    if isolated_min_count is not None:
        vocabulary = vocabulary | {g for g, n in counts.items() if n >= isolated_min_count}

    isolated: list[dict] = []
    phrases: list[dict] = []
    for rec, (_, signer, segments) in enumerate(records):
        overlaps = _overlaps(segments)
        for i, seg in enumerate(segments):
            if seg.gloss in vocabulary and not overlaps[i]:
                isolated.append(
                    {"rec": rec, "signer": signer, "gloss": seg.gloss, "first": i, "last": i}
                )
        if continuous_output is None:
            continue
        for idx in find_phrases(segments, allowed, min_signs, max_signs, max_gap_ms):
            phrases.append(
                {
                    "rec": rec,
                    "signer": signer,
                    "glosses": [segments[i].gloss for i in idx],
                    "first": idx[0],
                    "last": idx[-1],
                }
            )
    isolated = _cap_isolated(isolated, max_per_gloss, seed)

    by_rec: dict[int, list[dict]] = {}
    for item in isolated + phrases:
        by_rec.setdefault(item["rec"], []).append(item)

    iso_rows: dict[str, dict] = {}
    cont_rows: dict[str, dict] = {}
    skipped = 0
    for rec, items in by_rec.items():
        base, signer, segments = records[rec]
        pose, left, right = (
            np.load(f"{base}.pose.{name}.npy", allow_pickle=False)
            for name in ("upper_pose", "left_hand", "right_hand")
        )
        for item in items:
            a, b = _window(segments, item["first"], item["last"], margin_ms, len(pose))
            t = len(range(a, b, stride))
            glosses = item.get("glosses")
            # CTC : assez de pas de sortie (÷4), un blank en plus par répétition.
            needed = 0
            if glosses:
                needed = len(glosses) + sum(x == y for x, y in zip(glosses, glosses[1:]))
            if t < min_frames or t > max_frames or (t + 3) // 4 < needed:
                skipped += 1
                continue
            cut = slice(a, b, stride)
            seq = build_sequence(pose[cut], left[cut], right[cut])
            stem = f"{Path(base).name}_{a}_{b}"
            common = {
                "source": SOURCE,
                "license": LICENSE,
                "signer": signer,
                "recording": Path(base).name,
                "n_frames": seq.n_frames,
                "has_face": False,
                "presence": _presence(seq),
            }
            if glosses:
                rel = f"landmarks/{stem}.npz"
                seq.save(continuous_output / rel)
                cont_rows[stem] = {"id": stem, "glosses": glosses, "landmarks": rel, **common}
            else:
                gloss = item["gloss"]
                rel = f"landmarks/{gloss}/{stem}.npz"
                seq.save(isolated_output / rel)
                iso_rows[f"{gloss}/{stem}"] = {
                    "id": f"{gloss}/{stem}", "gloss": gloss, "video": "", "landmarks": rel, **common
                }

    _write_manifest(isolated_output / "manifest.jsonl", iso_rows)
    if continuous_output is not None:
        _write_manifest(continuous_output / "manifest.jsonl", cont_rows)
    return {
        "recordings": len(records),
        "signers": len({signer for _, signer, _ in records}),
        "isolated": len(iso_rows),
        "isolated_glosses": len({r["gloss"] for r in iso_rows.values()}),
        "continuous": len(cont_rows),
        "continuous_glosses": len({g for r in cont_rows.values() for g in r["glosses"]}),
        "skipped": skipped,
    }
