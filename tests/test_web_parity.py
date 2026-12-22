"""Parité entre les features Python (entraînement) et TypeScript (démo web)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lsf.collect import _frames_to_sequence
from lsf.features import harmonize_features, resample_features, sequence_to_features, trim_to_active
from lsf.normalize import normalize

NODE = shutil.which("node")
SCRIPT = Path(__file__).with_name("web_parity.mjs")


def _node_supports_typescript() -> bool:
    if NODE is None:
        return False
    version = subprocess.run([NODE, "--version"], capture_output=True, text=True).stdout
    major, minor = map(int, re.match(r"v(\d+)\.(\d+)", version).groups())
    return (major, minor) >= (22, 6)


pytestmark = pytest.mark.skipif(not _node_supports_typescript(), reason="Node.js >= 22.6 requis")


def _frames(n, left, right):
    rng = np.random.default_rng(n)

    def points(count, present=True):
        return rng.uniform(0.2, 0.8, (count, 3)).tolist() if present else []

    return [
        {"pose": points(33), "left_hand": points(21, i in left), "right_hand": points(21, i in right)}
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("n", "left", "right"),
    [
        (64, set(range(20, 40)) - {25, 26}, {30, 35, 50}),  # trous, bords, recadrage
        (32, set(), set(range(32))),  # une main jamais vue, l'autre toujours
        (16, {7}, set()),  # une seule détection
        (20, set(), set()),  # aucune main
        (64, set(range(10, 13)), set()),  # recadrage de 11 frames, sur-échantillonné
    ],
)
def test_browser_preprocessing_matches_python(n, left, right):
    frames = _frames(n, left, right)
    proc = subprocess.run(
        [NODE, "--experimental-strip-types", "--no-warnings", str(SCRIPT)],
        input=json.dumps({"frames": frames, "n_frames": 32}),
        capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    web = json.loads(proc.stdout)

    features = trim_to_active(sequence_to_features(normalize(_frames_to_sequence(frames, False))))
    expected = {"raw": features, "harmonized": harmonize_features(features)}
    for name, value in expected.items():
        actual = np.array(web[name], dtype=np.float32).reshape(32, 228)
        np.testing.assert_allclose(actual, resample_features(value, 32), atol=1e-5, err_msg=name)
