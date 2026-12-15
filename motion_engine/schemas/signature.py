"""Motion Signature: the reusable, comparable representation of one throw.

Draft for Stage 5; fields may be extended (minor schema bump) as features land.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import Field

from .common import SCHEMA_VERSION, StrictModel
from .features import FeatureSeries, ScalarFeature
from .provenance import ThrowContext
from .quality import QualityReport
from .segmentation import Event, Phase
from .video import VideoMetadata


class ProcessingMetadata(StrictModel):
    engine_version: str
    schema_version: str = SCHEMA_VERSION
    config_version: str
    config_sha256: str
    pose_model: Optional[str] = None
    segmenter: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    environment: dict[str, str] = Field(default_factory=dict)  # python, package versions, platform


class TemporalRelationship(StrictModel):
    """Signed time difference between two events: t(to) - t(from)."""

    from_event: str
    to_event: str
    delta_s: Optional[float]
    delta_window_s: Optional[tuple[float, float]] = None  # range allowed by both event windows
    confidence: float
    note: Optional[str] = None


class MotionSignature(StrictModel):
    schema_version: str = SCHEMA_VERSION
    context: ThrowContext
    video: VideoMetadata
    phases: list[Phase] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    temporal_relationships: list[TemporalRelationship] = Field(default_factory=list)
    time_series: dict[str, FeatureSeries] = Field(default_factory=dict)
    scalar_features: list[ScalarFeature] = Field(default_factory=list)
    quality: Optional[QualityReport] = None
    processing: ProcessingMetadata
    extra: dict[str, Any] = Field(default_factory=dict)
