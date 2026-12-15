"""Manual annotations. Stored separately from predictions; never overwrite them."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import Field

from .common import SCHEMA_VERSION, AnnotationStatus, StrictModel
from .segmentation import EventName, PhaseName


class AnnotatedEvent(StrictModel):
    name: EventName
    time_s: Optional[float] = None    # None + absent=True => annotator confirms event is not present
    absent: bool = False
    uncertain: bool = False
    note: Optional[str] = None


class AnnotatedPhase(StrictModel):
    name: PhaseName
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    absent: bool = False
    uncertain: bool = False
    note: Optional[str] = None


class ManualAnnotation(StrictModel):
    schema_version: str = SCHEMA_VERSION
    throw_id: str
    annotator_id: str
    status: AnnotationStatus = AnnotationStatus.IN_PROGRESS
    based_on_prediction: Optional[str] = None  # hash/version of the prediction file shown to annotator
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    events: list[AnnotatedEvent] = Field(default_factory=list)
    phases: list[AnnotatedPhase] = Field(default_factory=list)
    notes: Optional[str] = None
