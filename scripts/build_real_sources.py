"""Complète ``config/real_sources.json`` à partir de l'inventaire Commons.

Entrée : ``data/commons_inventory.json`` (``scripts/discover_lsf_commons.py``).
Les entrées existantes de ``real_sources.json`` sont conservées telles quelles
(mêmes noms de fichiers) ; seules de nouvelles vidéos sont ajoutées.

Glosses retenues :
- les glosses déjà présentes (on ajoute les vidéos restantes) ;
- les glosses de ``config/vocabulary.yaml`` (même avec une seule vidéo :
  utile pour l'entraînement et les futures collectes) ;
- les nouvelles glosses disponibles chez au moins ``--min-speakers`` signeurs
  distincts (multi-signeurs, exploitables en validation).

Dédoublonnage : un signeur peut fournir plusieurs prises d'un même mot (titres
distincts), sauf Laura Jauvert dont les clips « Mot.webm » et
« LL-Q33302 (fsl)-Laura Jauvert-Mot.webm » proviennent du même montage : une seule
vidéo par gloss pour elle.

Usage :
    python scripts/build_real_sources.py            # écrit config/real_sources.json
    python scripts/build_real_sources.py --dry-run  # résumé sans écrire
puis : python scripts/fetch_lsf_dataset.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "config" / "real_sources.json"
INVENTORY = ROOT / "data" / "commons_inventory.json"
VOCAB = ROOT / "config" / "vocabulary.yaml"
REAL_LABELS = ROOT / "config" / "real_labels.yaml"

# Variantes orthographiques / synonymes vers une gloss du vocabulaire.
ALIASES = {
    "INSTITUTEUR,-PROFESSEUR": "PROFESSEUR",
}
# Glosses écartées : pluriels d'une gloss existante (même signe, mêmes signeurs).
EXCLUDE = {"CRABES"}


def to_gloss(word: str) -> str | None:
    """Mot français → gloss (MAJUSCULES ASCII, tirets). ``None`` si ambigu."""
    w = word.strip()
    w = re.sub(r"\s*\(\d+\)\s*$", "", w)          # « Histoire (2) » → prise n°2
    if "(" in w:                                    # qualifieur de sens : on écarte
        return None
    w = w.replace("’", "'").rstrip(" ?!.").strip()
    w = unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode()
    w = w.upper()
    w = re.sub(r"\s+", "-", w)
    w = ALIASES.get(w, w)
    if not w or "," in w or not re.fullmatch(r"[A-Z0-9'\-]+", w):
        return None
    return w


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", text) or "x"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", default=str(INVENTORY))
    parser.add_argument("--sources", default=str(SOURCES))
    parser.add_argument("--min-speakers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    existing = payload["samples"]
    inventory = json.loads(Path(args.inventory).read_text(encoding="utf-8"))["items"]
    vocab = yaml.safe_load(VOCAB.read_text(encoding="utf-8"))
    vocab_glosses = {s["gloss"]: s["fr"] for c in vocab["categories"] for s in c["signs"]}

    used_titles = {s["title"] for s in existing}
    have_glosses = {s["gloss"] for s in existing}
    jauvert_glosses = {s["gloss"] for s in existing if s["speaker"] == "Laura Jauvert"}

    candidates: dict[str, list[dict]] = defaultdict(list)
    for item in inventory:
        gloss = to_gloss(item["word"])
        if gloss and gloss not in EXCLUDE:
            candidates[gloss].append(item)

    def speakers(items: list[dict]) -> set[str]:
        return {i["speaker"] for i in items}

    targets = set(have_glosses) | set(vocab_glosses)
    for gloss, items in candidates.items():
        all_speakers = speakers(items) | {s["speaker"] for s in existing if s["gloss"] == gloss}
        if len(all_speakers) >= args.min_speakers:
            targets.add(gloss)

    next_index = Counter()
    for s in existing:
        m = re.search(r"_(\d+)\.\w+$", s["filename"])
        if m:
            next_index[s["gloss"]] = max(next_index[s["gloss"]], int(m.group(1)) + 1)

    added: list[dict] = []
    for gloss in sorted(targets):
        items = sorted(candidates.get(gloss, []), key=lambda i: (i["source"] != "lingualibre", i["title"]))
        for item in items:
            if item["title"] in used_titles:
                continue
            if item["speaker"] == "Laura Jauvert":
                if gloss in jauvert_glosses:
                    continue
                jauvert_glosses.add(gloss)
            ext = item["title"].rsplit(".", 1)[-1].lower()
            idx = next_index[gloss]
            next_index[gloss] += 1
            sample = {
                "gloss": gloss,
                "word": item["word"],
                "filename": f"{item['source']}_{slug(item['speaker'])}_{idx:02d}.{ext}",
                "source": item["source"],
                "speaker": item["speaker"],
                "title": item["title"],
                "license": item["license"],
                "license_url": item["license_url"],
                "artist": item["artist"],
                "credit": item["credit"],
                "source_page": (item["source_page"] or "").split("?", 1)[0],
                "url": item["url"].split("?", 1)[0],  # sans paramètres utm_*
                "size": item["size"],
            }
            added.append(sample)
            used_titles.add(item["title"])

    samples = existing + added
    by_gloss = Counter(s["gloss"] for s in samples)
    spk = defaultdict(set)
    for s in samples:
        spk[s["gloss"]].add(s["speaker"])
    new_glosses = sorted({s["gloss"] for s in added} - have_glosses)
    print(f"Vidéos ajoutées : {len(added)} (total {len(samples)})")
    print(f"Glosses : {len(have_glosses)} → {len(by_gloss)} (+{len(new_glosses)})")
    print(f"Signeurs distincts (vidéos ajoutées) : {len(speakers(added))}")
    print("Répartition vidéos/gloss :", sorted(Counter(by_gloss.values()).items()))
    missing = sorted(g for g in vocab_glosses if g not in by_gloss)
    print(f"Glosses du vocabulaire sans aucune vidéo libre ({len(missing)}) : {', '.join(missing)}")

    # Traductions des nouvelles glosses hors vocabulaire.
    labels = yaml.safe_load(REAL_LABELS.read_text(encoding="utf-8")) or {}
    new_labels = {}
    for s in added:
        g = s["gloss"]
        if g not in vocab_glosses and g not in labels and g not in new_labels:
            new_labels[g] = re.sub(r"\s*\(\d+\)\s*$", "", s["word"]).rstrip(" ?!").strip().lower()

    if args.dry_run:
        print("(dry-run : rien n'est écrit)")
        return 0

    payload["samples"] = samples
    payload["word_count"] = len(by_gloss)
    payload["video_count"] = len(samples)
    payload["generated_by"] = "scripts/discover_lsf_commons.py + scripts/build_real_sources.py"
    Path(args.sources).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if new_labels:
        with REAL_LABELS.open("a", encoding="utf-8") as fh:
            fh.write("# Ajouts scripts/build_real_sources.py\n")
            for g in sorted(new_labels):
                fh.write(f"{json.dumps(g, ensure_ascii=False)}: {json.dumps(new_labels[g], ensure_ascii=False)}\n")
    print(f"→ {args.sources} ; {len(new_labels)} traductions ajoutées à {REAL_LABELS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
