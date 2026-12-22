"""Télécharge le dataset de vidéos LSF réelles (Wikimedia Commons).

Lit la sélection curatée ``config/real_sources.json`` (134 signes, 261 vidéos),
télécharge chaque vidéo dans ``data/raw/<GLOSS>/`` avec un débit limité
(Wikimedia renvoie HTTP 429 si les requêtes sont trop rapides), puis écrit :

- ``docs/CREDITS_LSF_WIKIMEDIA.md`` : attribution (titre, auteur, licence, lien)
- ``data/raw/ATTRIBUTION.json`` : copie locale complète des métadonnées

Usage :
    python scripts/fetch_lsf_dataset.py
    python scripts/fetch_lsf_dataset.py --delay 2.0 --skip-existing

Les vidéos ne sont PAS versionnées (``data/raw/`` est ignoré par git).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = ROOT / "config" / "real_sources.json"
DEFAULT_OUTPUT = ROOT / "data" / "raw"
DEFAULT_CREDITS = ROOT / "docs" / "CREDITS_LSF_WIKIMEDIA.md"
# User-Agent générique par défaut ; pour fournir un contact à Wikimedia,
# définir la variable d'environnement LSF_USER_AGENT.
USER_AGENT = os.environ.get(
    "LSF_USER_AGENT",
    "lsf-recognition-dataset/0.2 (open-data research; python-urllib)",
)


def download(url: str, dest: Path, *, retries: int = 4, backoff: float = 8.0) -> int:
    """Télécharge ``url`` vers ``dest`` ; réessaie sur HTTP 429 / erreur réseau."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(dest)
            return dest.stat().st_size
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = backoff * attempt
                print(f"    HTTP {exc.code} — attente {wait:.0f}s puis nouvel essai ({attempt}/{retries})", flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                wait = backoff * attempt
                print(f"    erreur réseau ({exc}) — attente {wait:.0f}s puis nouvel essai", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Échec du téléchargement : {url}")


def write_credits(samples: list[dict], path: Path) -> None:
    """Écrit le fichier d'attribution Markdown."""
    by_gloss: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        by_gloss[sample["gloss"]].append(sample)

    lines = [
        "# Crédits — vidéos LSF réelles (Wikimedia Commons)",
        "",
        "Dataset de reconnaissance de signes isolés constitué de vidéos réelles de",
        "Langue des Signes Française issues de Wikimedia Commons (catégorie",
        "[French Sign Language](https://commons.wikimedia.org/wiki/Category:French_Sign_Language)",
        "et sous-catégorie [Elix](https://commons.wikimedia.org/wiki/Category:Elix)).",
        "",
        "Les vidéos sont téléchargées localement dans `data/raw/<GLOSS>/` par",
        "`scripts/fetch_lsf_dataset.py` et ne sont pas versionnées.",
        "",
        "**Licences** : les vidéos restent soumises à leur licence d'origine (CC0, CC BY 3.0,",
        "CC BY-SA 2.0/4.0). Toute réutilisation des vidéos ou des données dérivées",
        "(landmarks, modèle entraîné) doit respecter ces licences : attribution des auteurs",
        "et partage dans les mêmes conditions pour les contenus CC BY-SA.",
        "",
        "| Gloss | Fichier local | Œuvre | Auteur / source | Licence |",
        "|---|---|---|---|---|",
    ]
    for gloss in sorted(by_gloss):
        for sample in sorted(by_gloss[gloss], key=lambda s: s["filename"]):
            title = sample["title"].removeprefix("File:")
            page = sample.get("source_page") or ""
            work = f"[{title}]({page})" if page else title
            artist = (sample.get("artist") or sample.get("credit") or sample.get("speaker") or "").strip()
            artist = artist.replace("|", "/").replace("\n", " ")[:140]
            lic = sample.get("license") or "?"
            lic_url = sample.get("license_url") or ""
            lic_cell = f"[{lic}]({lic_url})" if lic_url else lic
            lines.append(f"| {gloss} | `{sample['filename']}` | {work} | {artist} | {lic_cell} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", default=str(DEFAULT_SOURCES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--credits", default=str(DEFAULT_CREDITS))
    parser.add_argument("--delay", type=float, default=2.0, help="Pause (s) entre deux téléchargements.")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retries", type=int, default=4, help="Tentatives par vidéo (HTTP 429…).")
    parser.add_argument("--backoff", type=float, default=8.0, help="Attente (s) × n° de tentative après un échec.")
    parser.add_argument("--limit", type=int, default=None, help="Limiter le nombre de vidéos (debug).")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    samples = payload["samples"]
    if args.limit:
        samples = samples[: args.limit]
    output = Path(args.output)

    downloaded = skipped = failed = 0
    for index, sample in enumerate(samples, start=1):
        dest = output / sample["gloss"] / sample["filename"]
        if dest.exists() and dest.stat().st_size > 0 and not args.overwrite:
            skipped += 1
            continue
        print(f"[{index:3d}/{len(samples)}] {sample['gloss']:<14} {sample['filename']} ({sample['license']})", flush=True)
        try:
            size = download(sample["url"], dest, retries=args.retries, backoff=args.backoff)
            downloaded += 1
            print(f"          -> {size / 1024:.0f} Ko", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"          ECHEC : {exc}", flush=True)
        time.sleep(args.delay)

    # Crédits (sur la sélection complète, pas seulement --limit)
    write_credits(payload["samples"], Path(args.credits))
    (output / "ATTRIBUTION.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\nTéléchargées : {downloaded} | déjà présentes : {skipped} | échecs : {failed}\n"
        f"Crédits : {args.credits}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
