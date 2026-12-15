"""Typed, versioned processing configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import Field

from .schemas.common import StrictModel

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class IngestionConfig(StrictModel):
    vfr_interval_cv_threshold: float = 0.05
    frame_count_tolerance: int = 2


class BlurConfig(StrictModel):
    analysis_width: int = 640
    n_samples: int = 30
    low_sharpness_threshold: float = 50.0


class PoseQualityConfig(StrictModel):
    """Heuristic, untuned thresholds for pose-based recording checks."""

    min_detection_rate: float = 0.9
    critical_detection_rate: float = 0.5
    max_detection_gap_s: float = 0.1
    low_visibility: float = 0.5
    max_low_visibility_fraction: float = 0.2
    max_out_of_frame_fraction: float = 0.05
    min_body_height_px: float = 200.0
    swap_cost_ratio: float = 0.5
    swap_min_separation_torso: float = 0.25
    max_pelvis_speed_torso_s: float = 20.0
    max_pair_interval_s: float = 0.1


class ThrowerConfig(StrictModel):
    """Who is throwing when several people are in view. Heuristic, untuned. Lengths in torso lengths."""

    max_people: int = Field(4, ge=1)  # 1: only the single-person tracker, as before
    max_lost_s: float = 0.5
    max_step_torso: float = 0.6
    max_drift_torso_s: float = 4.0
    min_presence_s: float = 0.3
    activity_window_s: float = 0.6
    duplicate_torso: float = 0.3
    same_person_torso: float = 0.6
    crop_margin_torso: float = 1.0
    min_agreement: float = 0.9
    min_arm_movement: float = 1.0
    max_rival_share: float = 0.7


class PoseConfig(StrictModel):
    model: Literal["lite", "full", "heavy"] = "full"
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    thrower: ThrowerConfig = Field(default_factory=ThrowerConfig)


class CleaningConfig(StrictModel):
    """Heuristic, untuned. Distances in torso lengths, relative to the pelvis."""

    correct_swaps: bool = True
    swapped_label_cost_per_s: float = 1.5
    spike_min_deviation: float = 0.35
    max_landmark_speed: float = 45.0
    doubt_after_wrist_step_s: float = 0.3
    max_pair_interval_s: float = 0.1
    low_visibility: float = 0.5


class FilterConfig(StrictModel):
    method: Literal["none", "moving_average", "savgol", "one_euro"] = "savgol"
    max_gap_s: float = 0.1
    window_s: float = 0.12
    min_window_samples: int = 5
    polyorder: int = 2
    one_euro_min_cutoff_hz: float = 2.0
    one_euro_beta: float = 1.0


class FeatureConfig(StrictModel):
    min_segment_length: float = 0.2


class NormalizationConfig(StrictModel):
    direction_window_s: float = 0.2
    min_stance_width: float = 0.25
    min_direction_agreement: float = 0.75


class SegmentationConfig(StrictModel):
    """Heuristic, untuned. Seconds, torso lengths or degrees; never frames."""

    min_prominence: float = 0.02
    min_shoulder_opening: float = 0.3
    opening_window_s: float = 0.2
    re_extension_window_s: float = 0.6
    reach_back_to_release_s: tuple[float, float] = (0.07, 1.0)
    min_reach_back_depth: float = 0.2
    reach_back_search_s: float = 1.0
    onset_fraction: float = 0.1
    plant_search_s: float = 0.8
    plant_advance_fraction: float = 0.95
    min_stance_growth: float = 0.25
    min_cross_step: float = 0.1
    x_step_search_s: float = 1.5
    min_elbow_flexion_deg: float = 20.0
    min_pull_speed: float = 3.0
    acceleration_fraction: float = 0.25
    peak_after_release_s: float = 0.15
    follow_through_search_s: float = 1.0
    min_follow_through: float = 0.3
    quiet_activity_fraction: float = 0.1
    quiet_duration_s: float = 0.15
    min_detected_confidence: float = 0.4
    other_hand_min_score: float = 7.0
    other_hand_margin: float = 1.0


class QualityConfig(StrictModel):
    min_fps_critical: float = 24.0
    min_fps_recommended: float = 60.0
    min_short_side_px: int = 480
    min_duration_s: float = 1.0
    max_duration_s: float = 60.0
    repeated_frame_ratio: float = 0.25
    min_visible_change: float = 1.0
    repeated_frame_window_s: float = 0.1
    max_repeated_share: float = 0.1
    blur: BlurConfig = Field(default_factory=BlurConfig)
    pose: PoseQualityConfig = Field(default_factory=PoseQualityConfig)


class ProcessingConfig(StrictModel):
    config_version: str = "0.7.0"
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    pose: PoseConfig = Field(default_factory=PoseConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    filtering: FilterConfig = Field(default_factory=FilterConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)

    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[Path] = None, overrides: Optional[dict[str, Any]] = None) -> ProcessingConfig:
    """Load the default config, optionally layered with a user file and dict overrides."""
    data: dict[str, Any] = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()) or {}
    if path is not None:
        data = _deep_merge(data, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        data = _deep_merge(data, overrides)
    return ProcessingConfig.model_validate(data)
