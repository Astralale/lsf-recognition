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
    next_start_ms = 0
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
                    start_timestamp_ms=next_start_ms,
                )
                next_start_ms = int(getattr(seq, "last_timestamp_ms", next_start_ms)) + 1000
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
                # L'horloge du landmarker a pu avancer avant l'échec : on repart
                # largement au-delà pour rester strictement croissant.
                next_start_ms += 60_000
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


def cmd_synthetic(args: argparse.Namespace) -> int:
    from .synthetic import SYNTHETIC_SIGNS, generate_synthetic_dataset

    signs = tuple(args.signs.split(",")) if args.signs else SYNTHETIC_SIGNS
    rows = generate_synthetic_dataset(
        args.output,
        signs=signs,
        samples_per_sign=args.samples,
        seed=args.seed,
    )
    print(f"{len(rows)} échantillons synthétiques écrits dans {args.output}")
    return 0


def cmd_synthetic_continuous(args: argparse.Namespace) -> int:
    from .synthetic import SYNTHETIC_SIGNS, generate_synthetic_continuous_dataset

    signs = tuple(args.signs.split(",")) if args.signs else SYNTHETIC_SIGNS
    rows = generate_synthetic_continuous_dataset(
        args.output,
        signs=signs,
        n_phrases=args.phrases,
        min_signs=args.min_signs,
        max_signs=args.max_signs,
        seed=args.seed,
    )
    print(f"{len(rows)} phrases synthétiques écrites dans {args.output}")
    return 0


def cmd_train_ctc(args: argparse.Namespace) -> int:
    from .ctc_train import CtcTrainConfig, train_ctc
    from .export import export_ctc_onnx

    config = CtcTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_frames=args.max_frames,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        val_fraction=args.val_fraction,
        seed=args.seed,
        noise_std=args.noise_std,
        use_face=args.use_face,
        eval_every=args.eval_every,
        val_by_signer=args.val_by_signer,
    )

    result = train_ctc(args.input, config, args.output)
    print(f"\nCheckpoint       : {result['checkpoint']}")
    print(f"Classes ({len(result['classes'])})    : {', '.join(result['classes'])}")
    print(f"Phrases train/val: {result['n_train']}/{result['n_val']}")
    if result["val_phrase_acc"] is not None:
        print(f"Val phrase acc   : {result['val_phrase_acc']:.3f}")
        print(f"Val gloss error  : {result['val_gloss_error_rate']:.3f}")
        for example in result["val_examples"][:3]:
            print(f"  cible {' '.join(example['target']):<28} -> predit {' '.join(example['pred'])}")

    summary_path = Path(args.output).with_suffix(".metrics.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {k: v for k, v in result.items() if k != "history"},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.onnx:
        export_ctc_onnx(args.output, args.onnx, args.labels)
        print(f"ONNX exporté     : {args.onnx}")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from .collect import import_collected_clips

    result = import_collected_clips(
        args.input,
        isolated_output=args.isolated_output,
        continuous_output=args.continuous_output,
    )
    msg = (
        f"{result['isolated']} signe(s) isolé(s) et {result['continuous']} phrase(s) "
        f"continue(s) importés"
    )
    if result["skipped"]:
        msg += f" — {result['skipped']} fichier(s) ignoré(s)"
    print(msg)
    if result["isolated"]:
        print(f"  -> {Path(args.isolated_output) / 'manifest.jsonl'}")
    if result["continuous"]:
        print(f"  -> {Path(args.continuous_output) / 'manifest.jsonl'}")
    return 0


def cmd_import_lsfb(args: argparse.Namespace) -> int:
    from .lsfb import convert_lsfb
    from .vocabulary import gloss_to_french

    result = convert_lsfb(
        args.input,
        set(gloss_to_french()),
        isolated_output=args.isolated_output,
        continuous_output=None if args.isolated_only else args.continuous_output,
        min_count=args.min_count,
        isolated_min_count=args.isolated_min_count,
        max_per_gloss=args.max_per_gloss,
        max_gap_ms=args.max_gap_ms,
    )
    print(
        f"{result['recordings']} enregistrements, {result['signers']} signeurs (LSFB, CC BY-NC-SA 4.0)\n"
        f"  isolé   : {result['isolated']} clips, {result['isolated_glosses']} glosses -> {args.isolated_output}\n"
        f"  continu : {result['continuous']} phrases, {result['continuous_glosses']} glosses -> {args.continuous_output}\n"
        f"  {result['skipped']} extrait(s) écarté(s) (durée)"
    )
    return 0


def cmd_export_ctc(args: argparse.Namespace) -> int:
    from .export import export_ctc_onnx

    onnx_path = export_ctc_onnx(args.checkpoint, args.onnx, args.labels)
    print(f"ONNX CTC exporté : {onnx_path}")
    return 0


def cmd_predict_ctc(args: argparse.Namespace) -> int:
    from .predict import predict_ctc_npz

    glosses, phrase = predict_ctc_npz(args.checkpoint, args.input)
    print(f"Glosses : {' '.join(glosses)}")
    print(f"Français: {phrase}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .export import export_onnx
    from .train import TrainConfig, train_model

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        n_frames=args.n_frames,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        val_fraction=args.val_fraction,
        seed=args.seed,
        noise_std=args.noise_std,
        use_face=args.use_face,
        label_smoothing=args.label_smoothing,
        trim=not args.no_trim,
        min_samples=args.min_samples,
        min_hand_presence=args.min_hand_presence,
        val_by_signer=args.val_by_signer,
        harmonize=args.harmonize,
        init_from=args.init_from,
        glosses=(
            tuple(json.loads(Path(args.glosses_from).read_text(encoding="utf-8"))["classes"])
            if args.glosses_from
            else None
        ),
    )

    result = train_model(args.input, config, args.output)
    print(f"\nCheckpoint : {result['checkpoint']}")
    print(f"Classes    : {len(result['classes'])} — {', '.join(result['classes'])}")
    print(f"Train/Val  : {result['n_train']}/{result['n_val']} échantillons")
    print(f"Train acc  : {result['train_acc']:.3f}")
    if result["final_val_acc"] is not None:
        print(f"Val acc    : {result['final_val_acc']:.3f}")

    summary_path = Path(args.output).with_suffix(".metrics.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({k: v for k, v in result.items() if k != "history"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.onnx:
        export_onnx(args.output, args.onnx, args.labels)
        print(f"ONNX exporté : {args.onnx}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .export import export_onnx

    onnx_path = export_onnx(args.checkpoint, args.onnx, args.labels)
    print(f"ONNX exporté : {onnx_path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .predict import predict_npz

    results = predict_npz(args.checkpoint, args.input, top_k=args.top_k)
    for gloss, fr, prob in results:
        print(f"{gloss:<20} {prob:6.2%}  {fr}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lsf",
        description="Outils de reconnaissance de la Langue des Signes Française (LSF).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- extract ---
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
        "--face", action="store_true", help="Inclure les landmarks du visage."
    )
    p_ext.add_argument(
        "--max-frames", type=int, default=None, help="Limiter le nombre de frames par vidéo."
    )
    p_ext.add_argument(
        "--overwrite", action="store_true", help="Ré-extraire même si le .npz existe déjà."
    )
    p_ext.set_defaults(func=cmd_extract)

    # --- vocab ---
    p_voc = sub.add_parser("vocab", help="Affiche le vocabulaire de référence.")
    p_voc.add_argument("--path", default=None, help="Chemin d'un vocabulaire YAML alternatif.")
    p_voc.add_argument("--json", action="store_true", help="Sortie JSON.")
    p_voc.set_defaults(func=cmd_vocab)

    # --- synthetic ---
    p_syn = sub.add_parser(
        "synthetic", help="Génère un dataset synthétique de landmarks (validation du pipeline)."
    )
    p_syn.add_argument("--output", default="data/synthetic", help="Dossier de sortie.")
    p_syn.add_argument("--signs", default=None, help="Glosses séparées par des virgules.")
    p_syn.add_argument("--samples", type=int, default=12, help="Échantillons par signe.")
    p_syn.add_argument("--seed", type=int, default=0)
    p_syn.set_defaults(func=cmd_synthetic)

    # --- import ---
    p_imp = sub.add_parser(
        "import",
        help="Importe les clips JSON collectés dans le navigateur vers les datasets isolé / continu.",
    )
    p_imp.add_argument("--input", default="data/collected", help="Dossier des clips JSON téléchargés.")
    p_imp.add_argument(
        "--isolated-output", default="data/processed", help="Dataset isolé (manifest avec gloss)."
    )
    p_imp.add_argument(
        "--continuous-output", default="data/continuous", help="Dataset continu (manifest avec glosses)."
    )
    p_imp.set_defaults(func=cmd_import)

    # --- import-lsfb ---
    p_lsfb = sub.add_parser(
        "import-lsfb",
        help="Convertit LSFB-CONT (Belgique, CC BY-NC-SA) en datasets isolé / continu séparés.",
    )
    p_lsfb.add_argument("--input", default="data/external/lsfb-cont")
    p_lsfb.add_argument("--isolated-output", default="data/processed_nc")
    p_lsfb.add_argument("--continuous-output", default="data/continuous_nc")
    p_lsfb.add_argument(
        "--min-count", type=int, default=50, help="Occurrences minimales d'une glose des phrases."
    )
    p_lsfb.add_argument("--max-per-gloss", type=int, default=60, help="Clips isolés max par glose.")
    p_lsfb.add_argument("--max-gap-ms", type=int, default=500, help="Pause maximale entre deux signes.")
    p_lsfb.add_argument(
        "--isolated-min-count", type=int, default=None,
        help="Ajouter aux signes isolés toute glose vue au moins N fois (pré-entraînement).",
    )
    p_lsfb.add_argument("--isolated-only", action="store_true", help="Ne pas produire de phrases.")
    p_lsfb.set_defaults(func=cmd_import_lsfb)

    # --- synthetic-continuous ---
    p_syc = sub.add_parser(
        "synthetic-continuous",
        help="Génère un dataset synthétique continu (phrases de signes) pour valider CTC.",
    )
    p_syc.add_argument("--output", default="data/synthetic_continuous", help="Dossier de sortie.")
    p_syc.add_argument("--signs", default=None, help="Glosses séparées par des virgules.")
    p_syc.add_argument("--phrases", type=int, default=200, help="Nombre de phrases.")
    p_syc.add_argument("--min-signs", type=int, default=2, help="Signes minimum par phrase.")
    p_syc.add_argument("--max-signs", type=int, default=4, help="Signes maximum par phrase.")
    p_syc.add_argument("--seed", type=int, default=0)
    p_syc.set_defaults(func=cmd_synthetic_continuous)

    # --- train-ctc ---
    p_ctc = sub.add_parser(
        "train-ctc", help="Entraîne le modèle continu (Transformer + CTC) sur des phrases."
    )
    p_ctc.add_argument(
        "--input", default="data/synthetic_continuous", help="Dossier continu (manifest avec 'glosses')."
    )
    p_ctc.add_argument(
        "--output", default="models/ctc_classifier.pt", help="Chemin du checkpoint PyTorch."
    )
    p_ctc.add_argument("--onnx", default=None, help="Exporter aussi en ONNX vers ce chemin.")
    p_ctc.add_argument("--labels", default=None, help="Chemin du ctc_labels.json (défaut : à côté de l'ONNX).")
    p_ctc.add_argument("--use-face", action="store_true")
    p_ctc.add_argument("--epochs", type=int, default=150)
    p_ctc.add_argument("--batch-size", type=int, default=16)
    p_ctc.add_argument("--lr", type=float, default=2e-3)
    p_ctc.add_argument("--weight-decay", type=float, default=1e-4)
    p_ctc.add_argument("--max-frames", type=int, default=320)
    p_ctc.add_argument("--d-model", type=int, default=128)
    p_ctc.add_argument("--n-heads", type=int, default=4)
    p_ctc.add_argument("--n-layers", type=int, default=2)
    p_ctc.add_argument("--dim-feedforward", type=int, default=256)
    p_ctc.add_argument("--dropout", type=float, default=0.1)
    p_ctc.add_argument("--val-fraction", type=float, default=0.2)
    p_ctc.add_argument("--seed", type=int, default=42)
    p_ctc.add_argument("--noise-std", type=float, default=0.0)
    p_ctc.add_argument("--eval-every", type=int, default=5, help="Évaluer la validation tous les N epochs.")
    p_ctc.add_argument(
        "--val-by-signer", action="store_true",
        help="Valider sur des signeurs absents de l'entraînement (champ signer du manifest).",
    )
    p_ctc.set_defaults(func=cmd_train_ctc)

    # --- export-ctc ---
    p_exc = sub.add_parser("export-ctc", help="Exporte un checkpoint CTC PyTorch en ONNX.")
    p_exc.add_argument("--checkpoint", default="models/ctc_classifier.pt")
    p_exc.add_argument("--onnx", default="models/ctc_classifier.onnx")
    p_exc.add_argument("--labels", default=None)
    p_exc.set_defaults(func=cmd_export_ctc)

    # --- predict-ctc ---
    p_pc = sub.add_parser(
        "predict-ctc", help="Décode une séquence .npz complète avec un modèle CTC."
    )
    p_pc.add_argument("--checkpoint", default="models/ctc_classifier.pt")
    p_pc.add_argument("--input", required=True, help="Fichier .npz de landmarks.")
    p_pc.set_defaults(func=cmd_predict_ctc)

    # --- train ---
    p_tr = sub.add_parser("train", help="Entraîne le classifieur de signes isolés.")
    p_tr.add_argument("--input", default="data/processed", help="Dossier traité (manifest.jsonl).")
    p_tr.add_argument(
        "--output", default="models/sign_classifier.pt", help="Chemin du checkpoint PyTorch."
    )
    p_tr.add_argument("--onnx", default=None, help="Exporter aussi en ONNX vers ce chemin.")
    p_tr.add_argument("--labels", default=None, help="Chemin du labels.json (défaut : à côté de l'ONNX).")
    p_tr.add_argument("--use-face", action="store_true", help="Utiliser les landmarks du visage.")
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--weight-decay", type=float, default=1e-4)
    p_tr.add_argument("--n-frames", type=int, default=32)
    p_tr.add_argument("--d-model", type=int, default=128)
    p_tr.add_argument("--n-heads", type=int, default=4)
    p_tr.add_argument("--n-layers", type=int, default=2)
    p_tr.add_argument("--dim-feedforward", type=int, default=256)
    p_tr.add_argument("--dropout", type=float, default=0.1)
    p_tr.add_argument("--val-fraction", type=float, default=0.2)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--noise-std", type=float, default=0.01)
    p_tr.add_argument("--label-smoothing", type=float, default=0.0)
    p_tr.add_argument(
        "--min-samples", type=int, default=1,
        help="Ignorer les glosses ayant moins de N échantillons (défaut : 1 = toutes).",
    )
    p_tr.add_argument(
        "--min-hand-presence", type=float, default=0.0,
        help="Écarter les clips dont la meilleure main est détectée sur moins de cette "
        "fraction de frames (ex. 0.15 ; défaut : 0 = tout garder).",
    )
    p_tr.add_argument(
        "--no-trim",
        action="store_true",
        help="Ne pas recadrer les clips sur les frames où une main est détectée.",
    )
    p_tr.add_argument(
        "--val-by-signer", action="store_true",
        help="Valider sur des signeurs absents de l'entraînement (champ signer du manifest).",
    )
    p_tr.add_argument(
        "--harmonize", action="store_true",
        help="Aligner les landmarks entre corpus (jambes à 0, mains interpolées).",
    )
    p_tr.add_argument(
        "--init-from", default=None, help="Checkpoint isolé pré-entraîné (tête non reprise)."
    )
    p_tr.add_argument(
        "--glosses-from", default=None, help="Limiter aux classes d'un labels.json existant."
    )
    p_tr.set_defaults(func=cmd_train)

    # --- export ---
    p_ex = sub.add_parser("export", help="Exporte un checkpoint PyTorch en ONNX.")
    p_ex.add_argument("--checkpoint", default="models/sign_classifier.pt")
    p_ex.add_argument("--onnx", default="models/sign_classifier.onnx")
    p_ex.add_argument("--labels", default=None)
    p_ex.set_defaults(func=cmd_export)

    # --- predict ---
    p_pr = sub.add_parser("predict", help="Prédit le signe d'un fichier .npz de landmarks.")
    p_pr.add_argument("--checkpoint", default="models/sign_classifier.pt")
    p_pr.add_argument("--input", required=True, help="Fichier .npz de landmarks.")
    p_pr.add_argument("--top-k", type=int, default=5)
    p_pr.set_defaults(func=cmd_predict)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
