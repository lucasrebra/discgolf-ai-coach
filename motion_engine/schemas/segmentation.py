"""Phases (intervals) and events (instants) are distinct entities.

Every detection carries confidence, an uncertainty window, the method that
produced it, and the alternative candidates that were considered.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import Field, model_validator

from .common import SCHEMA_VERSION, DetectionStatus, Handedness, MeasurementKind, StrictModel


class PhaseName(str, Enum):
    SETUP = "setup"
    RUN_UP = "run_up"
    X_STEP = "x_step"
    REACH_BACK = "reach_back"
    PLANT = "plant"
    PULL_THROUGH = "pull_through"
    ACCELERATION = "acceleration"
    FOLLOW_THROUGH = "follow_through"
    RECOVERY = "recovery"


class EventName(str, Enum):
    MOVEMENT_START = "movement_start"
    REACH_BACK_START = "reach_back_start"
    MAX_REACH_BACK = "max_reach_back"
    PLANT_FOOT_CONTACT = "plant_foot_contact"
    HIP_ROTATION_ONSET = "hip_rotation_onset"
    SHOULDER_ROTATION_ONSET = "shoulder_rotation_onset"
    POWER_POCKET = "power_pocket"
    PEAK_WRIST_SPEED = "peak_wrist_speed"
    RELEASE_ESTIMATED = "release_estimated"
    MAX_FOLLOW_THROUGH = "max_follow_through"
    MOVEMENT_END = "movement_end"


class EventCandidate(StrictModel):
    time_s: float
    frame_index: int
    score: float = Field(ge=0.0, le=1.0)
    method: str
    evidence: dict[str, Any] = Field(default_factory=dict)  # signal values that triggered it


class Event(StrictModel):
    name: EventName
    status: DetectionStatus
    time_s: Optional[float] = None
    frame_index: Optional[int] = None
    window_s: Optional[tuple[float, float]] = None  # plausible interval containing the event
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    kind: MeasurementKind = MeasurementKind.ESTIMATED
    method: Optional[str] = None
    candidates: list[EventCandidate] = Field(default_factory=list)
    constraint_violations: list[str] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistency(self) -> "Event":
        located = self.status in (DetectionStatus.DETECTED, DetectionStatus.LOW_CONFIDENCE)
        if located and self.time_s is None:
            raise ValueError(f"{self.name}: status {self.status} requires time_s")
        if self.window_s and self.time_s is not None:
            lo, hi = self.window_s
            if not lo <= self.time_s <= hi:
                raise ValueError(f"{self.name}: time_s outside window_s")
        return self


class Phase(StrictModel):
    name: PhaseName
    status: DetectionStatus
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    start_window_s: Optional[tuple[float, float]] = None
    end_window_s: Optional[tuple[float, float]] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    method: Optional[str] = None
    bounding_events: list[EventName] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _interval(self) -> "Phase":
        if self.start_s is not None and self.end_s is not None and self.end_s < self.start_s:
            raise ValueError(f"{self.name}: end_s < start_s")
        return self

    @property
    def duration_s(self) -> Optional[float]:
        if self.start_s is None or self.end_s is None:
            return None
        return self.end_s - self.start_s


class SegmentationResult(StrictModel):
    segmenter: str                    # e.g. "heuristic_v0"
    segmenter_version: str
    events: list[Event]
    phases: list[Phase]
    failure_reason: Optional[str] = None  # set when segmentation as a whole could not run
    debug: dict[str, Any] = Field(default_factory=dict)


class _Prediction(StrictModel):
    schema_version: str = SCHEMA_VERSION
    source_video_sha256: str
    config_sha256: str
    segmenter: str
    segmenter_version: str
    failure_reason: Optional[str] = None


class HandednessCheck(StrictModel):
    """How well the event sequence fits each hand (uncalibrated scores; None: no throw found with that hand)."""

    given: Handedness
    score_given: Optional[float]
    score_other: Optional[float]
    doubtful: bool = Field(description="the other hand fits clearly better; a hint, the given hand was used anyway")

    @property
    def message(self) -> str:
        other = "left" if self.given == Handedness.RIGHT else "right"
        return (f"this may be a {other}-handed throw, but it was analysed as {self.given.value}-handed. Check the "
                f"video; if so, analyse it again into a new directory with --handedness {other}")


class PredictedEvents(_Prediction):
    """predicted_events.json. Written once; corrections go to manual_annotations.json."""

    events: list[Event]
    debug: dict[str, Any] = Field(default_factory=dict)
    handedness_check: Optional[HandednessCheck] = None


class PredictedPhases(_Prediction):
    """predicted_phases.json. Written once. Phases may overlap or be absent."""

    phases: list[Phase]
