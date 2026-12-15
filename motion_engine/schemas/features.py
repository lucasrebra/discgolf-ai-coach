"""Biomechanical feature time series with full provenance."""

from __future__ import annotations

from typing import Optional

from pydantic import Field, model_validator

from .common import MeasurementKind, StrictModel, ValidityStatus


class FeatureSpec(StrictModel):
    name: str                         # e.g. "throwing_elbow_flexion"
    unit: str                         # "deg", "deg/s", "body_lengths", "body_lengths/s", "px", "s"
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
