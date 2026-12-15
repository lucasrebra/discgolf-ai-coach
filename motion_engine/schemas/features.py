"""Biomechanical feature time series with full provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import Field, model_validator

from .common import SCHEMA_VERSION, MeasurementKind, StrictModel, ValidityStatus


class FeatureSpec(StrictModel):
    name: str                         # e.g. "throwing_elbow_flexion"
    unit: str                         # "deg", "torso_lengths", "torso_lengths/s"
    coordinate_system: str            # e.g. "image_2d", "body_relative_2d", "world_estimated"
    kind: MeasurementKind
    required_landmarks: list[str]
    description: str
    caveats: list[str] = Field(default_factory=list)


class FeatureSeries(StrictModel):
    spec: FeatureSpec
    timestamps_s: list[float]
    values: list[Optional[float]]
    confidence: list[Optional[float]]  # 0..1, derived from landmark visibility/presence
    validity: list[ValidityStatus]

    @model_validator(mode="after")
    def _lengths(self) -> "FeatureSeries":
        n = len(self.timestamps_s)
        if not (len(self.values) == len(self.confidence) == len(self.validity) == n):
            raise ValueError("timestamps, values, confidence and validity must have equal length")
        return self


class ScalarFeature(StrictModel):
    """A single derived value, e.g. a peak or a phase summary."""

    name: str
    value: Optional[float]
    unit: str
    kind: MeasurementKind
    time_s: Optional[float] = None
    confidence: Optional[float] = None
    source_series: Optional[str] = None
    phase: Optional[str] = None
    validity: ValidityStatus = ValidityStatus.VALID


class FeatureSet(StrictModel):
    """All feature series of one throw (features.json)."""

    schema_version: str = SCHEMA_VERSION
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_video_sha256: str
    config_sha256: str
    series: list[FeatureSeries]
