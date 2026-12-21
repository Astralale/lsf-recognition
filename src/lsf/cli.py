"""Interface en ligne de commande du projet LSF."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from tqdm import tqdm

from .normalize import normalize
from .vocabulary import load_vocabulary

logger = logging.getLogger("lsf")


def _presence_ratio(seq, name: str) -> float:
    return round(float(seq.presence(name).mean()), 4)


def cmd_extract(args: argparse.Namespace) -> int:
    # Import local : garde les commandes légères (ex. `vocab`) utilisables
    # même sans MediaPipe installé.
    from .extract import create_landmarker, discover_videos, ensure_model, extract_video

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    landmarks_dir = output_dir / "landmarks"
    manifest_path = output_dir / "manifest.jsonl"

    videos = list(discover_videos(input_dir))
    if not videos:
        print(
            f"Aucune vidéo trouvée dans {input_dir}. "
            "Structure attendue : <GLOSS>/*.mp4"
        )
        return 1

    landmarker = create_landmarker(ensure_model(args.model))

    rows: dict[str, dict] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in row:
                rows[row["id"]] = row

    failed = 0
    try:
        for gloss, video in tqdm(videos, desc="Extraction landmarks", unit="vidéo"):
            sample_id = f"{gloss}/{video.stem}"
            out_path = landmarks_dir / gloss / f"{video.stem}.npz"
            if out_path.exists() and not args.overwrite:
                continue
            try:
                seq = extract_video(
                    video,
                    landmarker,
                    include_face=args.face,
                    max_frames=args.max_frames,
                )
                seq = normalize(seq)
                seq.save(out_path)
                row = {
                    "id": sample_id,
                    "gloss": gloss,
                    "video": str(video),
                    "landmarks": str(out_path.relative_to(output_dir)).replace("\\", "/"),
                    "n_frames": seq.n_frames,
                    "has_face": seq.face is not None,
                    "presence": {
                        "pose": _presence_ratio(seq, "pose"),
                        "left_hand": _presence_ratio(seq, "left_hand"),
                        "right_hand": _presence_ratio(seq, "right_hand"),
                    },
                }
                if seq.face is not None:
                    row["presence"]["face"] = _presence_ratio(seq, "face")
                rows[sample_id] = row
            except Exception as exc:  # noqa: BLE001
                failed += 1
                logger.warning("Échec %s : %s", video, exc)
    finally:
        close = getattr(landmarker, "close", None)
        if close is not None:
            close()

    output_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fh:
        for sample_id in sorted(rows):
            fh.write(json.dumps(rows[sample_id], ensure_ascii=False) + "\n")

    msg = f"{len(rows)} échantillon(s) dans {manifest_path}"
    if failed:
        msg += f" — {failed} échec(s)"
    print(msg)
    return 1 if failed else 0


def cmd_vocab(args: argparse.Namespace) -> int:
    signs = load_vocabulary(args.path)
    if args.json:
        payload = [
            {"gloss": s.gloss, "fr": s.fr, "category": s.category} for s in signs
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    current = None
    for sign in signs:
        if sign.category != current:
            current = sign.category
            print(f"\n[{current}]")
        print(f"  {sign.gloss:<20} {sign.fr}")
    print(f"\n{len(signs)} signes.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lsf",
        description="Outils de reconnaissance de la Langue des Signes Française (LSF).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser(
        "extract",
        help="Extrait les landmarks MediaPipe des vidéos brutes (structure <GLOSS>/*.mp4).",
    )
    p_ext.add_argument("--input", default="data/raw", help="Dossier des vidéos brutes.")
    p_ext.add_argument(
        "--output", default="data/processed", help="Dossier de sortie (landmarks + manifest)."
    )
    p_ext.add_argument(
        "--model", default="models/holistic_landmarker.task", help="Chemin du modèle .task."
    )
    p_ext.add_argument(
        "--face", action="store_true", help="Inclure les 468 landmarks du visage."
    )
    p_ext.add_argument(
        "--max-frames", type=int, default=None, help="Limiter le nombre de frames par vidéo."
    )
    p_ext.add_argument(
        "--overwrite", action="store_true", help="Ré-extraire même si le .npz existe déjà."
    )
    p_ext.set_defaults(func=cmd_extract)

    p_voc = sub.add_parser("vocab", help="Affiche le vocabulaire de référence.")
    p_voc.add_argument("--path", default=None, help="Chemin d'un vocabulaire YAML alternatif.")
    p_voc.add_argument("--json", action="store_true", help="Sortie JSON.")
    p_voc.set_defaults(func=cmd_vocab)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
