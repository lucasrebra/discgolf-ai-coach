"""Pose sequences stored column-wise (frame x landmark x channel).

Missing values are None (JSON null), never 0, so absence cannot be mistaken
for a coordinate at the image origin.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import Field, model_validator

from .common import SCHEMA_VERSION, StrictModel, ValidityStatus

# MediaPipe Pose Landmarker topology (33 landmarks). Index = position in list.
LANDMARK_NAMES: tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)
N_LANDMARKS = len(LANDMARK_NAMES)
LANDMARK_INDEX = {n: i for i, n in enumerate(LANDMARK_NAMES)}

Vec = Optional[list[Optional[float]]]


class PoseSequence(StrictModel):
    """Raw or processed pose track for a single person.

    Arrays are indexed [frame][landmark][channel]. A frame without a detection
    has ``detected[f] == False`` and None entries.

    coordinate_space describes what the numbers mean, e.g.
      - "image_normalized": x,y in [0,1] of display frame; z relative depth (MediaPipe)
      - "world_estimated_m": MediaPipe hip-centred world coords, metres, *unvalidated*
    """

    schema_version: str = SCHEMA_VERSION
    estimator: str                        # e.g. "mediapipe_pose_landmarker"
    estimator_version: str
    model_name: str                       # e.g. "pose_landmarker_full"
    coordinate_space: str
    landmark_names: list[str] = Field(default_factory=lambda: list(LANDMARK_NAMES))
    frame_indices: list[int]
    timestamps_s: list[float]
    detected: list[bool]
    coords: list[list[Vec]]               # [F][L] -> [x, y, z] or None
    visibility: list[Optional[list[Optional[float]]]]  # [F][L]
    presence: list[Optional[list[Optional[float]]]]    # [F][L]
    image_width: Optional[int] = None
    image_height: Optional[int] = None

    @model_validator(mode="after")
    def _shapes(self) -> "PoseSequence":
        n = len(self.frame_indices)
        for name in ("timestamps_s", "detected", "coords", "visibility", "presence"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} has length {len(getattr(self, name))}, expected {n}")
        n_lm = len(self.landmark_names)
        for f, row in enumerate(self.coords):
            if row is not None and len(row) != n_lm:
                raise ValueError(f"frame {f}: {len(row)} landmarks, expected {n_lm}")
            if not self.detected[f] and row is not None and any(v is not None for v in row):
                raise ValueError(f"frame {f}: coordinates present but detected=False")
        return self


class PersonSummary(StrictModel):
    """One person followed through the clip. ``arm_movement`` is a 2D proxy, in torso lengths."""

    frame_range: tuple[int, int]
    n_frames: int
    arm_movement: float
    pelvis_first: list[float] = Field(description="normalised x, y of the pelvis when first seen")


class ThrowerSelection(StrictModel):
    """Whose pose is stored. An estimate: the person whose arms move most, listed first."""

    source: Literal["single_person_tracker", "cropped_to_thrower", "multi_person_tracker"]
    people: list[PersonSummary]
    tracker_agreement: Optional[float] = Field(
        default=None, description="share of the first person's frames where the stored track is on them")
    crop_px: Optional[tuple[int, int, int, int]] = Field(
        default=None, description="x0, y0, x1, y1 of the image area the stored track was computed on")


class RawPose(StrictModel):
    """Unfiltered estimator output for one throw (raw_pose.json). Written once.

    ``image`` x,y are observed and its z is estimated (relative depth).
    ``world`` is entirely estimated and unvalidated.
    """

    schema_version: str = SCHEMA_VERSION
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_video_sha256: str
    model_sha256: Optional[str] = None
    config_sha256: str
    image: PoseSequence
    world: PoseSequence
    thrower: Optional[ThrowerSelection] = None  # None: nobody else was looked for
    frames_not_decoded: list[int] = Field(
        default_factory=list, description="timeline frames the decoder did not deliver; stored as undetected"
    )

    @model_validator(mode="after")
    def _aligned(self) -> "RawPose":
        for name in ("frame_indices", "timestamps_s", "detected"):
            if getattr(self.image, name) != getattr(self.world, name):
                raise ValueError(f"image and world sequences disagree on {name}")
        return self


class PoseCorrection(StrictModel):
    """One change made to the raw track. Corrections are heuristic guesses, not facts."""

    kind: Literal["swap_corrected", "spike_removed", "implausible_step"]
    landmarks: list[str]
    frame_range: tuple[int, int]  # inclusive; for implausible_step: the frames on each side


class FilteredPose(StrictModel):
    """Cleaned and smoothed copy of RawPose (filtered_pose.json). The raw file is untouched."""

    schema_version: str = SCHEMA_VERSION
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_video_sha256: str
    config_sha256: str
    filter_method: str
    image: PoseSequence
    world: PoseSequence
    validity: list[list[ValidityStatus]]  # [F][L], shared by image and world
    corrections: list[PoseCorrection] = Field(default_factory=list)


class NormalizedPose(StrictModel):
    """Scaled 2D coordinates in torso lengths, y down (normalized_pose.json).

    If ``mirrored`` is None the throw direction is unknown and x keeps the image direction.
    """

    schema_version: str = SCHEMA_VERSION
    source_video_sha256: str
    config_sha256: str
    torso_length_px: float
    throw_direction: Literal["image_left", "image_right", "unknown"]
    throw_direction_source: Literal["user", "estimated_from_stance", "none"]
    throw_direction_agreement: Optional[float] = None
    mirrored: Optional[bool] = None
    throwing_side: Literal["left", "right", "unknown"]
    reference_frame: int = Field(description="frame whose pelvis is the origin of global_body_scaled")
    landmark_names: list[str]
    timestamps_s: list[float]
    global_body_scaled: list[list[Vec]]  # [F][L] -> [x, y]; assumes a static camera
    body_relative: list[list[Vec]]       # [F][L] -> [x, y], origin at the pelvis midpoint
