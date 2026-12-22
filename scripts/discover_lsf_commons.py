"""Inventorie les vidéos LSF disponibles sur Wikimedia Commons (licences libres).

Parcourt :
- tous les fichiers Lingua Libre en LSF (préfixe ``LL-Q33302 (fsl)-``) ;
- récursivement les catégories ``Videos of French Sign Language``, ``French Sign
  Language`` et ``Files supported by Wikimedia France - Elix``.

Pour chaque vidéo : mot signé (déduit du titre), signeur, source, licence, auteur,
URL. Écrit un inventaire JSON (non versionné par défaut, dans ``data/``) qui sert
d'entrée à ``scripts/build_real_sources.py``.

Usage :
    python scripts/discover_lsf_commons.py --output data/commons_inventory.json
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://commons.wikimedia.org/w/api.php"
# User-Agent générique (pas de données personnelles dans les requêtes).
USER_AGENT = "lsf-recognition-dataset/0.2 (open-data research; python-urllib)"
VIDEO_EXT = (".webm", ".ogv", ".mp4", ".mov", ".mpg", ".mpeg")
FREE_LICENSES = ("CC0", "CC BY", "CC-BY", "PUBLIC DOMAIN", "PD")
ROOT_CATEGORIES = [
    "Category:Videos of French Sign Language",
    "Category:French Sign Language",
    "Category:Files supported by Wikimedia France - Elix",
    "Category:Lingua Libre pronunciation-fsl",
]


def api(params: dict, *, retries: int = 5) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise
            wait = 5.0 * attempt
            print(f"  API erreur ({exc}) — nouvel essai dans {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def iter_query(params: dict, key: str):
    cont: dict = {}
    while True:
        data = api({**params, **cont})
        yield from data.get("query", {}).get(key, [])
        if "continue" not in data:
            return
        cont = data["continue"]
        time.sleep(0.3)


def crawl_categories(roots: list[str], max_depth: int = 4) -> set[str]:
    files: set[str] = set()
    seen: set[str] = set()
    frontier = [(c, 0) for c in roots]
    while frontier:
        cat, depth = frontier.pop()
        if cat in seen:
            continue
        seen.add(cat)
        n = 0
        for m in iter_query(
            {"action": "query", "list": "categorymembers", "cmtitle": cat,
             "cmlimit": "500", "cmprop": "title|type", "cmtype": "file|subcat"},
            "categorymembers",
        ):
            if m["type"] == "subcat" and depth < max_depth:
                frontier.append((m["title"], depth + 1))
            elif m["type"] == "file" and m["title"].lower().endswith(VIDEO_EXT):
                files.add(m["title"])
                n += 1
        print(f"  {cat} (prof. {depth}) : {n} vidéos", flush=True)
    return files


def lingualibre_files() -> set[str]:
    out = set()
    for img in iter_query(
        {"action": "query", "list": "allimages", "aiprefix": "LL-Q33302_(fsl)", "ailimit": "500"},
        "allimages",
    ):
        out.add("File:" + img["name"].replace("_", " "))
    print(f"  Lingua Libre (préfixe) : {len(out)} fichiers", flush=True)
    return out


def strip_html(text: str | None) -> str:
    if not text:
        return ""
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def fetch_metadata(titles: list[str]) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i : i + 50]
        data = api({
            "action": "query", "titles": "|".join(chunk), "prop": "imageinfo",
            "iiprop": "url|size|extmetadata|mime", "iiextmetadatafilter":
            "LicenseShortName|LicenseUrl|Artist|Credit|ImageDescription|Categories",
        })
        for page in data.get("query", {}).get("pages", []):
            info = (page.get("imageinfo") or [{}])[0]
            ext = info.get("extmetadata", {})
            meta[page["title"]] = {
                "url": info.get("url"),
                "size": info.get("size"),
                "mime": info.get("mime"),
                "source_page": info.get("descriptionurl"),
                "license": strip_html(ext.get("LicenseShortName", {}).get("value")),
                "license_url": strip_html(ext.get("LicenseUrl", {}).get("value")),
                "artist": strip_html(ext.get("Artist", {}).get("value")),
                "credit": strip_html(ext.get("Credit", {}).get("value")),
                "description": strip_html(ext.get("ImageDescription", {}).get("value"))[:300],
            }
        print(f"  métadonnées {min(i + 50, len(titles))}/{len(titles)}", flush=True)
        time.sleep(0.5)
    return meta


LL_RE = re.compile(r"^File:LL-Q33302 \(fsl\)-(?P<speaker>.+?)-(?P<word>[^-][^/]*?)\.(webm|ogv|mp4)$", re.I)
ELIX_RE = re.compile(r"^File:(?P<word>.+?) (?:Nm|Nf|N|V|Adj|Adv|Pr|Interj|Loc|Conj|Prép|Prep|Dét|Det|Pron|Mf|M|F)\b.*- Elix\.(webm|ogv|mp4)$", re.I)
ELIX_LOOSE_RE = re.compile(r"^File:(?P<word>.+?)\s+[\w.]+(?:\s+\d+)+\s+-\s+Elix\.(webm|ogv|mp4)$", re.I)
VOCAB_RE = re.compile(r"^File:LSF Vocab (?P<word>.+?)\.(ogv|webm)$", re.I)


SKIP_WORD_RE = re.compile(r"(cam |light |spots|\bsun\b)", re.I)


def parse_title(title: str, info: dict | None = None) -> dict | None:
    """Déduit (source, signeur, mot) du titre ; ``None`` si non exploitable."""
    if title.startswith("File:LL-Q33302 (fsl)-"):
        # Les noms de signeurs ne contiennent pas de tiret, les mots si
        # (« Grand-père ») : on coupe sur le PREMIER tiret.
        body = title[len("File:LL-Q33302 (fsl)-"):].rsplit(".", 1)[0]
        speaker, _, word = body.partition("-")
        if not word or SKIP_WORD_RE.search(word):
            return None  # ex. variantes d'éclairage sans mot dans le titre
        return {"source": "lingualibre", "speaker": speaker.strip(), "word": word.strip()}
    m = ELIX_RE.match(title) or ELIX_LOOSE_RE.match(title)
    if m:
        return {"source": "elix", "speaker": "Elix", "word": m.group("word").strip()}
    m = VOCAB_RE.match(title)
    if m:
        return {"source": "lsf-vocab", "speaker": "collectif", "word": m.group("word").strip()}
    # Clips courts « Mot.webm » de la série « Apprendre 300 mots du quotidien en LSF ».
    artist = (info or {}).get("artist", "")
    stem = title[5:].rsplit(".", 1)[0]
    if "Jauvert" in artist and len(stem) <= 40 and "Apprendre" not in stem:
        return {"source": "jauvert", "speaker": "Laura Jauvert", "word": stem.strip()}
    return None


def is_free(lic: str) -> bool:
    up = lic.upper()
    return any(up.startswith(p) for p in FREE_LICENSES) and "NC" not in up and "ND" not in up


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(ROOT / "data" / "commons_inventory.json"))
    parser.add_argument("--max-depth", type=int, default=4)
    args = parser.parse_args(argv)

    print("Recherche des fichiers…", flush=True)
    titles = lingualibre_files() | crawl_categories(ROOT_CATEGORIES, args.max_depth)
    print(f"Total vidéos candidates : {len(titles)}", flush=True)
    meta = fetch_metadata(sorted(titles))

    items, unparsed, nonfree = [], [], []
    for title in sorted(titles):
        info = meta.get(title)
        if not info or not info.get("url"):
            continue
        parsed = parse_title(title, info)
        if not parsed:
            unparsed.append(title)
            continue
        if not is_free(info["license"]):
            nonfree.append((title, info["license"]))
            continue
        items.append({"title": title, **parsed, **info})

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"items": items, "unparsed": unparsed, "nonfree": nonfree},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    words = {i["word"].lower() for i in items}
    print(f"\nVidéos exploitables : {len(items)} | mots distincts : {len(words)} | "
          f"non reconnues : {len(unparsed)} | licence non libre : {len(nonfree)}\n→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
