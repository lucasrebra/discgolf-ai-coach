"""Assemble the Motion Signature of one throw from existing artifacts. Adds no new detection."""

from __future__ import annotations

from typing import Optional

from ..schemas.common import DetectionStatus, MeasurementKind, ValidityStatus
from ..schemas.features import FeatureSeries, FeatureSet, ScalarFeature
from ..schemas.provenance import ThrowContext
from ..schemas.quality import QualityReport
from ..schemas.segmentation import Event, EventName as E, Phase, PredictedEvents, PredictedPhases
from ..schemas.signature import MotionSignature, ProcessingMetadata, TemporalRelationship
from ..schemas.video import VideoMetadata

# Hip-to-shoulder timing is left out on purpose: both onsets are late 2D proxies.
RELATIONSHIPS: tuple[tuple[E, E], ...] = (
    (E.REACH_BACK_START, E.MAX_REACH_BACK), (E.MAX_REACH_BACK, E.RELEASE_ESTIMATED),
    (E.MAX_REACH_BACK, E.PLANT_FOOT_CONTACT), (E.PLANT_FOOT_CONTACT, E.RELEASE_ESTIMATED),
    (E.PEAK_WRIST_SPEED, E.RELEASE_ESTIMATED), (E.RELEASE_ESTIMATED, E.MAX_FOLLOW_THROUGH),
)
# Feature values read at the moment of an event.
SNAPSHOTS: tuple[tuple[E, str], ...] = (
    (E.MAX_REACH_BACK, "throwing_wrist_forward"), (E.MAX_REACH_BACK, "shoulder_line_forward"),
    (E.MAX_REACH_BACK, "trunk_lean_2d"), (E.PLANT_FOOT_CONTACT, "foot_lead_forward"),
    (E.POWER_POCKET, "throwing_elbow_angle_2d"), (E.PEAK_WRIST_SPEED, "throwing_wrist_speed"),
    (E.RELEASE_ESTIMATED, "throwing_wrist_height"), (E.RELEASE_ESTIMATED, "trunk_lean_2d"),
    (E.MAX_FOLLOW_THROUGH, "throwing_wrist_forward"),
)


def _relationship(a: Event, b: Event) -> TemporalRelationship:
    if a.time_s is None or b.time_s is None:
        absent = ", ".join(e.name.value for e in (a, b) if e.time_s is None)
        return TemporalRelationship(from_event=a.name.value, to_event=b.name.value, delta_s=None, confidence=0.0,
                                    note=f"not available: {absent}")
    window = None
    if a.window_s and b.window_s:
        window = (b.window_s[0] - a.window_s[1], b.window_s[1] - a.window_s[0])
    return TemporalRelationship(from_event=a.name.value, to_event=b.name.value, delta_s=b.time_s - a.time_s,
                                delta_window_s=window, confidence=min(a.confidence, b.confidence))


def _snapshot(event: Event, series: FeatureSeries) -> ScalarFeature:
    """The value is never better than its weakest source: time, confidence and validity are combined."""
    i = event.frame_index
    value = None if i is None else series.values[i]
    validity = ValidityStatus.MISSING if i is None or value is None else series.validity[i]
    if validity == ValidityStatus.VALID and event.status == DetectionStatus.LOW_CONFIDENCE:
        validity = ValidityStatus.LOW_CONFIDENCE
    landmark = None if i is None else series.confidence[i]
    # A value read at an estimated time is itself an estimate, unless it is already a proxy.
    kind = MeasurementKind.PROXY if series.spec.kind == MeasurementKind.PROXY else MeasurementKind.ESTIMATED
    return ScalarFeature(
        name=f"{series.spec.name}@{event.name.value}", value=value, unit=series.spec.unit, kind=kind,
        time_s=event.time_s, confidence=None if value is None or landmark is None else min(event.confidence, landmark),
        source_series=series.spec.name, validity=validity)


def _duration(p: Phase) -> ScalarFeature:
    validity = {DetectionStatus.DETECTED: ValidityStatus.VALID,
                DetectionStatus.LOW_CONFIDENCE: ValidityStatus.LOW_CONFIDENCE}.get(p.status, ValidityStatus.MISSING)
    return ScalarFeature(name=f"duration@{p.name.value}", value=p.duration_s, unit="s", kind=MeasurementKind.ESTIMATED,
                         confidence=None if p.duration_s is None else p.confidence, phase=p.name.value, validity=validity)


def build_signature(context: ThrowContext, video: VideoMetadata, features: FeatureSet, events: PredictedEvents,
                    phases: PredictedPhases, quality: Optional[QualityReport],
                    processing: ProcessingMetadata) -> MotionSignature:
    sources = {features.source_video_sha256, events.source_video_sha256, phases.source_video_sha256, video.sha256}
    if len(sources) != 1:
        raise ValueError("artifacts come from different videos")
    if len({features.config_sha256, events.config_sha256, phases.config_sha256, processing.config_sha256}) != 1:
        raise ValueError("features and predictions were made with different configurations; "
                         "run features and segment again in a new directory")
    by_event = {e.name: e for e in events.events}
    by_series = {s.spec.name: s for s in features.series}
    return MotionSignature(
        context=context, video=video, phases=phases.phases, events=events.events,
        temporal_relationships=[_relationship(by_event[a], by_event[b]) for a, b in RELATIONSHIPS],
        time_series=by_series,
        scalar_features=[_snapshot(by_event[e], by_series[n]) for e, n in SNAPSHOTS if n in by_series]
        + [_duration(p) for p in phases.phases],
        quality=quality, processing=processing,
        extra={"segmentation_failure": events.failure_reason} if events.failure_reason else {})
