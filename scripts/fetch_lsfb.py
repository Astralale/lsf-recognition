"""Télécharge des archives annotées de LSFB-CONT (langue des signes de Belgique francophone).

Source : https://huggingface.co/datasets/ppoitier/lsfb-cont — licence CC BY-NC-SA 4.0
(attribution, pas d'utilisation commerciale, partage à l'identique).
Voir docs/CREDITS_LSFB_NC.md.

Les archives sont lues en flux : seuls la posture, les mains, les annotations et
l'identifiant du signeur sont écrits sur disque (environ 40 % du volume), dans
``data/external/lsfb-cont/shards/annotated/<shard>/`` (arborescence d'origine).

    python scripts/fetch_lsfb.py --shards 1 2 3
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

BASE_URL = "https://huggingface.co/datasets/ppoitier/lsfb-cont/resolve/main"
KEEP_SUFFIXES = (
    ".pose.upper_pose.npy",
    ".pose.left_hand.npy",
    ".pose.right_hand.npy",
    ".annotations.left_hand.json",
    ".annotations.right_hand.json",
    ".annotations.both_hands.json",
    ".annotations.translation.json",
    ".signer.txt",
)
N_SHARDS = 8


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    return urllib.request.urlopen(request, timeout=120)  # noqa: S310 (URL https constante)


def fetch_shard(index: int, output: Path) -> int:
    """Extrait les fichiers utiles d'une archive ; retourne leur nombre."""
    name = f"shard_{index:06d}"
    target = output / "shards" / "annotated" / name
    done = target / ".complete"
    if done.exists():
        print(f"{name} : déjà présent")
        return 0
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with _open(f"{BASE_URL}/shards/annotated/{name}.tar") as response:
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                # Nom de base uniquement : aucun chemin de l'archive n'est suivi.
                filename = PurePosixPath(member.name).name
                if not member.isfile() or not filename.endswith(KEEP_SUFFIXES):
                    continue
                source = archive.extractfile(member)
                assert source is not None
                with (target / filename).open("wb") as fh:
                    shutil.copyfileobj(source, fh)
                count += 1
    done.touch()
    print(f"{name} : {count} fichiers", flush=True)
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="data/external/lsfb-cont")
    parser.add_argument("--shards", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    if any(not 0 <= i < N_SHARDS for i in args.shards):
        parser.error(f"--shards attend des indices entre 0 et {N_SHARDS - 1}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with _open(f"{BASE_URL}/README.md") as response:
        (output / "README.md").write_bytes(response.read())
    for index in args.shards:
        fetch_shard(index, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
