"""Import des clips de landmarks collectés dans le navigateur (onglet « Collecte »).

Format JSON attendu (écrit par `web/src/lib/collect.ts`) :

    {
      "version": 1,
      "kind": "isolated" | "continuous",
      "gloss": "BONJOUR" | null,
      "glosses": ["BONJOUR", ...],
      "created_at": "2026-...",
      "fps": 30.0,
      "n_frames": 45,
      "include_face": false,
      "frames": [
        {"pose": [[x,y,z], ...], "left_hand": [[...], ...], "right_hand": [...]}
      ]
    }

Les clips isolés alimentent un dataset ``<isolated_output>`` (manifest avec
``gloss``), les clips continus un dataset ``<continuous_output>`` (manifest avec
``glosses``). Les landmarks sont normalisés puis sauvegardés en ``.npz``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .normalize import normalize
from .schema import FACE_COUNT, HAND_COUNT, POSE_COUNT, LandmarkSequence

_SLOT_KEYS = (
    ("pose", POSE_COUNT),
    ("left_hand", HAND_COUNT),
    ("right_hand", HAND_COUNT),
)


def _frames_to_sequence(frames: list[dict], include_face: bool) -> LandmarkSequence:
    """Reconstruit une ``LandmarkSequence`` (NaN pour les groupes absents)."""
    t = len(frames)
    pose = np.full((t, POSE_COUNT, 3), np.nan, dtype=np.float32)
    left = np.full((t, HAND_COUNT, 3), np.nan, dtype=np.float32)
    right = np.full((t, HAND_COUNT, 3), np.nan, dtype=np.float32)

    face_arr: np.ndarray | None = None
    if include_face:
        face_n = FACE_COUNT
        for frame in frames:
            pts = frame.get("face")
            if pts:
                face_n = len(pts)
                break
        face_arr = np.full((t, face_n, 3), np.nan, dtype=np.float32)

    for i, frame in enumerate(frames):
        for name, expected in _SLOT_KEYS:
            pts = frame.get(name)
            if not pts:
                continue
            arr = np.asarray(pts, dtype=np.float32)
            if arr.shape == (expected, 3):
                if name == "pose":
                    pose[i] = arr
                elif name == "left_hand":
                    left[i] = arr
                else:
                    right[i] = arr
        if face_arr is not None and frame.get("face"):
            arr = np.asarray(frame["face"], dtype=np.float32)
            if arr.shape == (face_arr.shape[1], 3):
                face_arr[i] = arr

    return LandmarkSequence(pose=pose, left_hand=left, right_hand=right, face=face_arr)


def _read_manifest(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" in row:
            rows[row["id"]] = row
    return rows


def _write_manifest(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample_id in sorted(rows):
            fh.write(json.dumps(rows[sample_id], ensure_ascii=False) + "\n")


def _presence(seq: LandmarkSequence) -> dict[str, float]:
    presence = {
        name: round(float(seq.presence(name).mean()), 4)
        for name in ("pose", "left_hand", "right_hand")
    }
    if seq.face is not None:
        presence["face"] = round(float(seq.presence("face").mean()), 4)
    return presence


def import_collected_clips(
    input_dir: str | Path,
    isolated_output: str | Path = "data/processed",
    continuous_output: str | Path = "data/continuous",
) -> dict:
    """Importe tous les ``*.json`` de ``input_dir`` vers les datasets isolé / continu.

    Les manifests existants sont fusionnés (mise à jour par ``id``).
    """
    input_dir = Path(input_dir)
    isolated_output = Path(isolated_output)
    continuous_output = Path(continuous_output)

    iso_manifest = isolated_output / "manifest.jsonl"
    cont_manifest = continuous_output / "manifest.jsonl"
    iso_rows = _read_manifest(iso_manifest)
    cont_rows = _read_manifest(cont_manifest)

    counts = {"isolated": 0, "continuous": 0, "skipped": 0}
    files = sorted(input_dir.rglob("*.json")) if input_dir.is_dir() else []

    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            counts["skipped"] += 1
            continue

        frames = payload.get("frames")
        if not isinstance(frames, list) or not frames:
            counts["skipped"] += 1
            continue

        seq = normalize(_frames_to_sequence(frames, bool(payload.get("include_face", False))))
        if seq.n_frames == 0:
            counts["skipped"] += 1
            continue

        kind = payload.get("kind")
        stem = path.stem

        if kind == "continuous" or ("glosses" in payload and "gloss" not in payload):
            glosses = [str(g).strip().upper() for g in payload.get("glosses", []) if str(g).strip()]
            if not glosses:
                counts["skipped"] += 1
                continue
            rel = f"landmarks/{stem}.npz"
            seq.save(continuous_output / rel)
            cont_rows[stem] = {
                "id": stem,
                "glosses": glosses,
                "source": "collect",
                "landmarks": rel,
                "n_frames": seq.n_frames,
                "has_face": seq.face is not None,
                "presence": _presence(seq),
            }
            counts["continuous"] += 1
        else:
            gloss = str(payload.get("gloss") or "").strip().upper().replace(" ", "-")
            if not gloss:
                counts["skipped"] += 1
                continue
            rel = f"landmarks/{gloss}/{stem}.npz"
            seq.save(isolated_output / rel)
            iso_rows[f"{gloss}/{stem}"] = {
                "id": f"{gloss}/{stem}",
                "gloss": gloss,
                "video": "",
                "source": "collect",
                "landmarks": rel,
                "n_frames": seq.n_frames,
                "has_face": seq.face is not None,
                "presence": _presence(seq),
            }
            counts["isolated"] += 1

    if counts["isolated"]:
        _write_manifest(iso_manifest, iso_rows)
    if counts["continuous"]:
        _write_manifest(cont_manifest, cont_rows)

    counts["files"] = len(files)
    return counts
