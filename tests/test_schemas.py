from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from motion_engine.config import load_config
from motion_engine.schemas import (
    LANDMARK_NAMES, N_LANDMARKS, DetectionStatus, Event, EventName, FeatureSeries, FeatureSpec,
    FrameTimeline, ManualAnnotation, MeasurementKind, Phase, PhaseName, PoseSequence, ThrowContext,
    ValidityStatus,
)


def _pose(n_frames=3, detected=(True, False, True)):
    lm = [[0.5, 0.5, 0.0]] * N_LANDMARKS
    vis = [0.9] * N_LANDMARKS
    return dict(
        estimator="test", estimator_version="0", model_name="none", coordinate_space="image_normalized",
        frame_indices=list(range(n_frames)), timestamps_s=[i / 30 for i in range(n_frames)],
        detected=list(detected),
        coords=[lm if d else [None] * N_LANDMARKS for d in detected],
        visibility=[vis if d else None for d in detected],
        presence=[vis if d else None for d in detected],
    )


def test_landmark_topology():
    assert N_LANDMARKS == 33 and len(set(LANDMARK_NAMES)) == 33
    assert LANDMARK_NAMES[15] == "left_wrist" and LANDMARK_NAMES[16] == "right_wrist"


def test_pose_sequence_roundtrip_with_missing_frames():
    seq = PoseSequence(**_pose())
    again = PoseSequence.model_validate_json(seq.model_dump_json())
    assert again == seq
    assert json.loads(seq.model_dump_json())["coords"][1][0] is None  # missing stays null, not 0


def test_pose_sequence_rejects_length_mismatch():
    bad = _pose()
    bad["timestamps_s"] = bad["timestamps_s"][:2]
    with pytest.raises(ValidationError):
        PoseSequence(**bad)


def test_pose_sequence_rejects_coords_on_undetected_frame():
    bad = _pose()
    bad["coords"][1] = [[0.1, 0.1, 0.0]] * N_LANDMARKS
    with pytest.raises(ValidationError, match="detected=False"):
        PoseSequence(**bad)


def test_timeline_must_increase():
    with pytest.raises(ValidationError):
        FrameTimeline(timestamps_s=[0.0, 0.1, 0.1], source="ffprobe_packets")


def test_detected_event_requires_time():
    with pytest.raises(ValidationError):
        Event(name=EventName.PEAK_WRIST_SPEED, status=DetectionStatus.DETECTED)
    Event(name=EventName.PLANT_FOOT_CONTACT, status=DetectionStatus.MISSING)  # missing needs no time


def test_event_time_inside_window():
    with pytest.raises(ValidationError):
        Event(name=EventName.RELEASE_ESTIMATED, status=DetectionStatus.DETECTED, time_s=1.0,
              window_s=(1.1, 1.2))
    ev = Event(name=EventName.RELEASE_ESTIMATED, status=DetectionStatus.LOW_CONFIDENCE, time_s=1.15,
               window_s=(1.1, 1.2), confidence=0.3)
    assert ev.kind == MeasurementKind.ESTIMATED


def test_phase_interval_and_duration():
    p = Phase(name=PhaseName.REACH_BACK, status=DetectionStatus.DETECTED, start_s=0.5, end_s=0.8)
    assert p.duration_s == pytest.approx(0.3)
    with pytest.raises(ValidationError):
        Phase(name=PhaseName.PLANT, status=DetectionStatus.DETECTED, start_s=1.0, end_s=0.9)


def test_feature_series_lengths():
    spec = FeatureSpec(name="elbow", unit="deg", coordinate_system="image_2d", kind=MeasurementKind.OBSERVED,
                       required_landmarks=["right_shoulder", "right_elbow", "right_wrist"], description="")
    FeatureSeries(spec=spec, timestamps_s=[0, 1], values=[1.0, None], confidence=[0.9, None],
                  validity=[ValidityStatus.VALID, ValidityStatus.MISSING])
    with pytest.raises(ValidationError):
        FeatureSeries(spec=spec, timestamps_s=[0, 1], values=[1.0], confidence=[0.9], validity=["valid"])


def test_unknown_fields_rejected():
    with pytest.raises(ValidationError):
        ThrowContext(throw_id="t", handedness="right", hand="right")


def test_context_defaults_unknown():
    c = ThrowContext(throw_id="t")
    assert c.handedness.value == "unknown" and c.provenance.consent_obtained is None


def test_annotation_roundtrip():
    a = ManualAnnotation(throw_id="t", annotator_id="a1",
                         events=[{"name": "plant_foot_contact", "time_s": 1.2, "uncertain": True}])
    assert ManualAnnotation.model_validate_json(a.model_dump_json()) == a


def test_config_hash_stable_and_sensitive():
    a, b = load_config(), load_config()
    assert a.sha256() == b.sha256()
    c = load_config(overrides={"quality": {"min_fps_recommended": 120}})
    assert c.sha256() != a.sha256()
    assert c.quality.min_fps_critical == a.quality.min_fps_critical  # deep merge kept siblings
