"""Computation shared by the CLI commands and the reproducibility check. No file output."""

from __future__ import annotations

from typing import Optional

from .biomechanics import compute_features
from .config import ProcessingConfig
from .pose.normalization import Direction, normalize
from .pose.processing import process_pose
from .schemas.features import FeatureSeries
from .schemas.pose import FilteredPose, NormalizedPose, RawPose
from .schemas.provenance import ThrowContext


def features_from_pose(raw: RawPose, context: ThrowContext, cfg: ProcessingConfig,
                       direction: Optional[Direction] = None) -> tuple[FilteredPose, NormalizedPose, list[FeatureSeries]]:
    """Clean, filter, normalize and measure. ``direction`` overrides the stance-based estimate."""
    filtered, track = process_pose(raw, cfg)
    norm, body = normalize(track, context.handedness, context.throw_type, raw.source_video_sha256, cfg, direction)
    return filtered, norm, compute_features(track, norm, body, cfg.features)
