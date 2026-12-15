"""Recording quality assessment results."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import Field

from .common import SCHEMA_VERSION, Severity, StrictModel


class QualityWarning(StrictModel):
    code: str                       # stable machine-readable id, e.g. "low_frame_rate"
    severity: Severity
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None
    frame_range: Optional[tuple[int, int]] = None  # inclusive frame indices, if localized


class BlurStats(StrictModel):
    """Variance-of-Laplacian sharpness on sampled frames at a fixed analysis width.

    Scene-dependent (texture, lighting) so it is an indicator, not a measurement.
    """

    analysis_width: int
    n_sampled: int
    median: float
    p10: float
    min: float
    sampled_frame_indices: list[int]
    values: list[float]


class QualityReport(StrictModel):
    schema_version: str = SCHEMA_VERSION
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    stages_assessed: list[str] = Field(
        default_factory=list, description="e.g. ['video'] before pose, ['video','pose'] after"
    )
    blur: Optional[BlurStats] = None
    pose_metrics: dict[str, float] = Field(default_factory=dict)  # filled in Stage 2
    warnings: list[QualityWarning] = Field(default_factory=list)

    @property
    def worst_severity(self) -> Optional[Severity]:
        order = [Severity.INFO, Severity.WARNING, Severity.CRITICAL]
        if not self.warnings:
            return None
        return max((w.severity for w in self.warnings), key=order.index)
