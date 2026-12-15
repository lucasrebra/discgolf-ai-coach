"""Shared enums, version constants and the base model for all schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict

# Bump MAJOR on breaking field changes, MINOR on additive changes.
SCHEMA_VERSION = "0.7.0"


class StrictModel(BaseModel):
    """Base model: reject unknown fields so typos never silently disappear."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Handedness(str, Enum):
    RIGHT = "right"
    LEFT = "left"
    UNKNOWN = "unknown"


class CameraView(str, Enum):
    """Camera position relative to the thrower and the target line."""

    SIDE = "side"            # perpendicular to the throwing line
    OBLIQUE = "oblique"      # roughly 30-60 degrees off the side view
    FRONT = "front"          # future scope
    BEHIND = "behind"        # future scope
    UNKNOWN = "unknown"


class ThrowType(str, Enum):
    BACKHAND = "backhand"
    FOREHAND = "forehand"    # future scope
    PUTT = "putt"            # future scope


class ThrowSubtype(str, Enum):
    DRIVE = "drive"
    APPROACH = "approach"
    UNKNOWN = "unknown"


class Approach(str, Enum):
    """How the thrower moves before the throw. Determines which phases may exist."""

    STANDSTILL = "standstill"
    X_STEP = "x_step"
    RUN_UP = "run_up"        # run-up that includes an X-step
    UNKNOWN = "unknown"


class ValidityStatus(str, Enum):
    VALID = "valid"
    INTERPOLATED = "interpolated"      # filled from neighbours; explicitly flagged
    LOW_CONFIDENCE = "low_confidence"
    MISSING = "missing"


class MeasurementKind(str, Enum):
    """Epistemic status of a quantity. Never present a proxy as a measurement."""

    OBSERVED = "observed"    # directly visible in image space (e.g. wrist pixel position)
    ESTIMATED = "estimated"  # model-inferred (e.g. MediaPipe world z, release time)
    PROXY = "proxy"          # stand-in for an unobservable quantity (e.g. 2D shoulder-line angle for rotation)


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"    # analysis results are likely unreliable


class DetectionStatus(str, Enum):
    DETECTED = "detected"
    LOW_CONFIDENCE = "low_confidence"
    NOT_APPLICABLE = "not_applicable"  # e.g. X-step in a standstill throw
    MISSING = "missing"                # expected but not found
    FAILED = "failed"                  # detector could not run (e.g. missing landmarks)


class AnnotationStatus(str, Enum):
    NONE = "none"
    IN_PROGRESS = "in_progress"
    COMPLETE = "complete"
    REVIEWED = "reviewed"
