"""Extraction des landmarks MediaPipe Holistic (visage, posture, mains) d'une vidéo.

Utilise l'API MediaPipe Tasks (``HolisticLandmarker``) en mode vidéo. Le modèle
``.task`` est téléchargé automatiquement s'il est absent.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterator
from urllib.request import urlretrieve

# Réduit les logs verbeux des bibliothèques natives (avant l'import MediaPipe).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

from .schema import FACE_COUNT, HAND_COUNT, POSE_COUNT, LandmarkSequence  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models") / "holistic_landmarker.task"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".ogv", ".mpg", ".mpeg"}


def ensure_model(path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Télécharge le modèle MediaPipe Holistic s'il n'existe pas déjà."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Téléchargement du modèle MediaPipe Holistic → %s", path)
        urlretrieve(MODEL_URL, path)
    return path


def create_landmarker(model_path: str | Path) -> "vision.HolisticLandmarker":
    """Instancie un ``HolisticLandmarker`` MediaPipe en mode vidéo."""
    options = vision.HolisticLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_face_blendshapes=False,
        output_pose_segmentation_masks=False,
    )
    return vision.HolisticLandmarker.create_from_options(options)


def _as_landmarks(value) -> list | None:
    """Extrait la liste de landmarks de la première détection, si elle existe.

    Les résultats MediaPipe Tasks sont des listes de détections (une par
    personne détectée) ; on ne traite que la première.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return None
    first = value[0]
    if hasattr(first, "x"):  # liste de NormalizedLandmark
        return list(value)
    if isinstance(first, (list, tuple)) and len(first) > 0 and hasattr(first[0], "x"):
        return list(first)
    return None


def _to_array(landmarks: list | None) -> np.ndarray | None:
    """Convertit une liste de landmarks en ``(K, 3)`` float32, ou ``None``."""
    if landmarks is None:
        return None
    return np.array([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float32)


def _stack(frames: list[np.ndarray | None], expected_count: int) -> np.ndarray:
    """Empile des frames en ``(T, K, 3)`` ; les frames absentes valent NaN.

    ``K`` est déduit de la première frame détectée (ou ``expected_count`` si
    aucune), ce qui s'adapte aux différentes versions de MediaPipe.
    """
    count = expected_count
    for arr in frames:
        if arr is not None:
            count = arr.shape[0]
            break
    out = np.full((len(frames), count, 3), np.nan, dtype=np.float32)
    for i, arr in enumerate(frames):
        if arr is not None and arr.shape[0] == count:
            out[i] = arr
    return out


def extract_video(
    video_path: str | Path,
    landmarker: "vision.HolisticLandmarker",
    include_face: bool = False,
    max_frames: int | None = None,
    start_timestamp_ms: int = 0,
) -> LandmarkSequence:
    """Extrait les landmarks bruts d'une vidéo.

    MediaPipe (mode VIDEO) exige des timestamps strictement croissants sur toute
    la durée de vie du ``landmarker``. Pour traiter plusieurs vidéos avec la
    même instance, passer ``start_timestamp_ms`` supérieur au dernier timestamp
    utilisé (la séquence retournée expose ``last_timestamp_ms`` et ``fps``).

    Args:
        video_path: chemin de la vidéo.
        landmarker: instance ``HolisticLandmarker`` (mode VIDEO).
        include_face: inclure les landmarks du visage.
        max_frames: limiter le nombre de frames traitées (utile pour les tests).
        start_timestamp_ms: horloge de départ (ms) pour ``detect_for_video``.

    Returns:
        Une ``LandmarkSequence`` non normalisée.
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    # Certains WebM exposent un fps aberrant (ex. 1000) : on retombe sur 30.
    if not fps or not np.isfinite(fps) or fps <= 0 or fps > 240:
        fps = 30.0

    pose_frames: list[np.ndarray | None] = []
    left_frames: list[np.ndarray | None] = []
    right_frames: list[np.ndarray | None] = []
    face_frames: list[np.ndarray | None] = []

    idx = 0
    timestamp_ms = int(start_timestamp_ms)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and idx >= max_frames:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            # Timestamp strictement croissant requis par detect_for_video.
            ts = int(start_timestamp_ms) + int(round(idx * 1000.0 / fps))
            timestamp_ms = ts if idx == 0 else max(ts, timestamp_ms + 1)
            result = landmarker.detect_for_video(image, timestamp_ms)

            pose_frames.append(_to_array(_as_landmarks(result.pose_landmarks)))
            left_frames.append(_to_array(_as_landmarks(result.left_hand_landmarks)))
            right_frames.append(_to_array(_as_landmarks(result.right_hand_landmarks)))
            if include_face:
                face_frames.append(_to_array(_as_landmarks(result.face_landmarks)))
            idx += 1
    finally:
        cap.release()

    if idx == 0:
        raise ValueError(f"Vidéo vide ou illisible : {video_path}")

    seq = LandmarkSequence(
        pose=_stack(pose_frames, POSE_COUNT),
        left_hand=_stack(left_frames, HAND_COUNT),
        right_hand=_stack(right_frames, HAND_COUNT),
        face=_stack(face_frames, FACE_COUNT) if include_face else None,
    )
    # Horloge / cadence utiles pour enchaîner plusieurs vidéos avec le même landmarker.
    seq.fps = float(fps)
    seq.last_timestamp_ms = int(timestamp_ms)
    return seq


def discover_videos(raw_dir: str | Path) -> Iterator[tuple[str, Path]]:
    """Parcourt ``raw_dir/<GLOSS>/*.mp4`` et produit ``(gloss, chemin)``."""
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        return
    for gloss_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for video in sorted(gloss_dir.rglob("*")):
            if video.is_file() and video.suffix.lower() in VIDEO_EXTENSIONS:
                yield gloss_dir.name, video
