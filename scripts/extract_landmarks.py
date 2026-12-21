"""Point d'entrée autonome pour l'extraction des landmarks.

Usage (sans installation du package) :
    python scripts/extract_landmarks.py extract --input data/raw --output data/processed
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lsf.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
