"""Estimator-independent pose interface and the streaming loop that uses it."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from ..schemas.pose import N_LANDMARKS, PoseSequence, RawPose, ThrowerSelection, Vec
from ..video_processing.video_loader import VideoFrame, VideoReader

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePose:
    """One person in one frame, in LANDMARK_NAMES order. None marks a missing value."""

    image: list[Vec]
    world: list[Vec]
    visibility: list[Optional[float]]
    presence: list[Optional[float]]


class PoseEstimator(ABC):
    """Stateful single-person estimator. Feed frames of one video in temporal order."""

    name: str
    version: str
    model_name: str
    model_sha256: Optional[str] = None

    @abstractmethod
    def process(self, frame: VideoFrame) -> Optional[FramePose]:
        """Return the pose, or None if no person was detected."""

    def process_people(self, frame: VideoFrame) -> list[FramePose]:
        """Everyone found in the frame, in arbitrary order. Estimators for one person return at most one."""
        pose = self.process(frame)
        return [pose] if pose else []

    def close(self) -> None:
        """Release resources."""

    def __enter__(self) -> "PoseEstimator":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def run_pose_estimation(reader: VideoReader, estimator: PoseEstimator, config_sha256: str) -> RawPose:
    """Stream the video through the estimator. Every timeline frame gets an entry."""
    return build_raw_pose(reader, estimator, config_sha256, {fr.index: estimator.process(fr) for fr in reader})


def build_raw_pose(reader: VideoReader, estimator: PoseEstimator, config_sha256: str,
                   poses: dict[int, Optional[FramePose]], thrower: Optional[ThrowerSelection] = None) -> RawPose:
    """``poses`` has one entry per decoded frame; frames that are not in it were not decoded."""
    ts = reader.timeline.timestamps_s
    not_decoded = [i for i in range(len(ts)) if i not in poses]
    if not_decoded:
        log.warning("%s: %d timeline frames were not decoded", reader.path.name, len(not_decoded))
    ordered = [poses.get(i) for i in range(len(ts))]
    missing: list[Vec] = [None] * N_LANDMARKS

    def sequence(space: str) -> PoseSequence:
        attr = "image" if space == "image_normalized" else "world"
        return PoseSequence(
            estimator=estimator.name,
            estimator_version=estimator.version,
            model_name=estimator.model_name,
            coordinate_space=space,
            frame_indices=list(range(len(ts))),
            timestamps_s=list(ts),
            detected=[p is not None for p in ordered],
            coords=[getattr(p, attr) if p else list(missing) for p in ordered],
            visibility=[p.visibility if p else None for p in ordered],
            presence=[p.presence if p else None for p in ordered],
            image_width=reader.metadata.display_width,
            image_height=reader.metadata.display_height,
        )

    return RawPose(
        source_video_sha256=reader.metadata.sha256,
        model_sha256=estimator.model_sha256,
        config_sha256=config_sha256,
        image=sequence("image_normalized"),
        world=sequence("world_estimated_m"),
        thrower=thrower,
        frames_not_decoded=not_decoded,
    )
