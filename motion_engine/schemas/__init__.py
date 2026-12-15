"""Pydantic data contracts shared by every stage of the pipeline."""

from .annotation import AnnotatedEvent, AnnotatedPhase, ManualAnnotation
from .common import (
    SCHEMA_VERSION,
    AnnotationStatus,
    Approach,
    CameraView,
    DetectionStatus,
    Handedness,
    MeasurementKind,
    Severity,
    StrictModel,
    ThrowSubtype,
    ThrowType,
    ValidityStatus,
)
from .features import FeatureSeries, FeatureSet, FeatureSpec, ScalarFeature
from .pose import LANDMARK_INDEX, LANDMARK_NAMES, N_LANDMARKS, FilteredPose, NormalizedPose, PoseCorrection, PoseSequence, RawPose
from .provenance import Provenance, RecordingConditions, ThrowContext
from .quality import BlurStats, QualityReport, QualityWarning
from .segmentation import (
    Event,
    EventCandidate,
    EventName,
    Phase,
    PhaseName,
    PredictedEvents,
    PredictedPhases,
    SegmentationResult,
)
from .signature import MotionSignature, ProcessingMetadata, TemporalRelationship
from .video import FrameRateStats, FrameTimeline, VideoMetadata

__all__ = [name for name in dir() if not name.startswith("_")]
