"""Compare des entraînements sur les signes LSF réels, avec ou sans pré-entraînement.

Pour chaque graine, toutes les conditions partagent le même découpage train/val et les
mêmes hyperparamètres (ceux du modèle de la démo web). Deux époques sont rapportées :
la meilleure sur la validation (convention du projet, optimiste) et la dernière.

    python scripts/compare_pretraining.py brut aligne lsfb=models_nc/pre.pt --seeds 10
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def run(job: tuple[str, int, str, str]) -> dict:
    import torch

    from lsf.dataset import filter_min_samples, load_samples, split_samples
    from lsf.model import load_checkpoint
    from lsf.predict import predict_features
    from lsf.train import TrainConfig, train_model

    torch.set_num_threads(1)
    condition, seed, data, labels = job
    name, _, init = condition.partition("=")
    glosses = tuple(json.loads(Path(labels).read_text(encoding="utf-8"))["classes"])
    config = TrainConfig(
        epochs=70, batch_size=8, d_model=64, dropout=0.2, noise_std=0.02, label_smoothing=0.1,
        min_samples=2, min_hand_presence=0.15, seed=seed, glosses=glosses,
        harmonize=name != "brut", init_from=init or None,
    )
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        result = train_model(data, config, Path(tmp) / "m.pt")
        model, payload = load_checkpoint(Path(tmp) / "m.pt")
    samples = [s for s in load_samples(data, min_hand_presence=0.15) if s.gloss in glosses]
    _, val = split_samples(filter_min_samples(samples, 2), config.val_fraction, seed)
    top5 = np.mean(
        [s.gloss in [p[0] for p in predict_features(model, payload, s.features)] for s in val]
    )
    return {
        "condition": name, "seed": seed, "n_val": len(val), "best_top1": result["final_val_acc"],
        "best_top5": float(top5), "last_top1": result["history"][-1]["val_acc"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("conditions", nargs="+", help="brut, aligne ou <nom>=<checkpoint>")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--labels", default="web/public/models/labels.json")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="models_nc/compare.json")
    args = parser.parse_args()

    output = Path(args.output)
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    names = {c.partition("=")[0] for c in args.conditions}
    rows = [r for r in rows if r["condition"] not in names]
    jobs = [(c, s, args.data, args.labels) for c in args.conditions for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows += list(pool.map(run, jobs))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    reference = {r["seed"]: r for r in rows if r["condition"] == "brut"}
    for name in dict.fromkeys(r["condition"] for r in rows):
        group = [r for r in rows if r["condition"] == name]
        text = "  ".join(
            f"{k} {np.mean([r[k] for r in group]):.3f}±{np.std([r[k] for r in group]):.3f}"
            for k in ("best_top1", "best_top5", "last_top1")
        )
        paired = [(r, reference[r["seed"]]) for r in group if r["seed"] in reference]
        wins = sum(r["last_top1"] > b["last_top1"] for r, b in paired)
        losses = sum(r["last_top1"] < b["last_top1"] for r, b in paired)
        print(f"{name:<14} n={len(group)}  {text}  vs brut (dernière) : +{wins} / -{losses}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
