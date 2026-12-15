"""MediaPipe Pose Landmarker on CPU in VIDEO mode."""

from __future__ import annotations

import hashlib
import math
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from ..config import PoseConfig
from ..schemas.pose import Vec
from ..video_processing.video_loader import VideoFrame
from .estimator import FramePose, PoseEstimator

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def default_model_path(model: str) -> Path:
    return MODELS_DIR / f"pose_landmarker_{model}.task"


def next_timestamp_ms(timestamp_s: float, previous_ms: int) -> int:
    """Integer milliseconds for MediaPipe, which requires strictly increasing values.

    Only the tracker sees this rounded value; stored times stay in exact seconds.
    """
    return max(int(round(timestamp_s * 1000)), previous_ms + 1)


def _num(v: Optional[float]) -> Optional[float]:
    """Shortest decimal that identifies the float32 the model produced; non-finite -> None."""
    if v is None or not math.isfinite(v):
        return None
    return float(str(np.float32(v)))


class MediaPipeEstimator(PoseEstimator):
    name = "mediapipe_pose_landmarker"

    def __init__(self, cfg: PoseConfig, model_path: Optional[Path] = None, max_people: int = 1) -> None:
        path = model_path or default_model_path(cfg.model)
        if not path.is_file():
            raise FileNotFoundError(f"pose model not found: {path}. Run scripts/download_models.sh")
        self.version = importlib_metadata.version("mediapipe")
        self.model_name = path.stem
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self._last_ms = -1
        self._landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_people,
            min_pose_detection_confidence=cfg.min_pose_detection_confidence,
            min_pose_presence_confidence=cfg.min_pose_presence_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        ))

    def process(self, frame: VideoFrame) -> Optional[FramePose]:
        people = self.process_people(frame)
        return people[0] if people else None

    def process_people(self, frame: VideoFrame) -> list[FramePose]:
        """Everyone found, at most ``max_people``. The order is arbitrary and changes between frames."""
        self._last_ms = next_timestamp_ms(frame.timestamp_s, self._last_ms)
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._last_ms)

        def xyz(landmarks) -> list[Vec]:
            return [[_num(p.x), _num(p.y), _num(p.z)] for p in landmarks]

        return [FramePose(image=xyz(image), world=xyz(world),
                          visibility=[_num(p.visibility) for p in image],
                          presence=[_num(p.presence) for p in image])
                for image, world in zip(result.pose_landmarks, result.pose_world_landmarks)]

    def close(self) -> None:
        self._landmarker.close()
