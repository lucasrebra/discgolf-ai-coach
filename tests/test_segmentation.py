"""Segmentation logic on an invented throw with known event times. Not evidence of real accuracy."""

from __future__ import annotations

import json

import numpy as np
import pytest

import app
from motion_engine.config import SegmentationConfig
from motion_engine.io import write_json
from motion_engine.schemas import (
    Approach, DetectionStatus, EventName as E, FeatureSeries, FeatureSet, FeatureSpec, MeasurementKind, PhaseName as P,
    PredictedEvents, PredictedPhases, SegmentationResult, ThrowContext, ThrowType, ValidityStatus,
)
from motion_engine.segmentation import HeuristicSegmenter
from motion_engine.visualization import phase_captions
from test_features import swings
from test_pose import raw_from

BACK, RELEASE, FOLLOW, PLANT = 1.5, 1.8, 2.0, 1.6


def throw(fps: float = 60, x_step: bool = True, t0: float = 0.0, validity=ValidityStatus.VALID,
          drop: tuple[str, ...] = ()) -> FeatureSet:
    """Piecewise-linear signals: still until 0.5 s, feet cross at 0.8-1.2 s, then the throw, still from 2.6 s."""
    t = np.arange(round((3.0 - t0) * fps)) / fps + t0
    fwd = np.interp(t, [0, 1.0, BACK, RELEASE, FOLLOW, 2.5], [0.2, 0.2, -1.0, 1.2, -1.0, -0.2])
    lead = np.interp(t, [0, 0.7, 1.0, 1.2, PLANT, 2.2], [0.5, 1.0, -0.5 if x_step else 0.4, 0.2, 2.0, 2.0])
    signals = {
        "throwing_wrist_forward": fwd, "throwing_wrist_speed": np.abs(np.gradient(fwd, t)),
        "shoulder_line_forward": np.interp(t, [0, 1.7, 1.95], [0.7, 0.7, -0.6]),
        "hip_line_forward": np.interp(t, [0, 1.65, 1.95], [0.4, 0.4, -0.3]),
        "foot_lead_forward": lead,
        "throwing_ankle_forward": np.interp(t, [0, 0.7, 1.0, 1.2, PLANT, 2.2], [0.2, 0.5, -0.2, 0.1, 1.0, 0.0]),
        "throwing_elbow_angle_2d": np.interp(t, [0, BACK, 1.7, RELEASE], [150, 160, 70, 170]),
        "body_activity": np.where((t > 0.5) & (t < 2.6), 5.0, 0.05),
    }
    series = [FeatureSeries(
        spec=FeatureSpec(name=k, unit="", coordinate_system="", kind=MeasurementKind.OBSERVED, required_landmarks=[],
                         description=""),
        timestamps_s=(t - t0).tolist(), values=v.tolist(), confidence=[1.0] * len(t), validity=[validity] * len(t))
        for k, v in signals.items() if k not in drop]
    return FeatureSet(source_video_sha256="x", config_sha256="y", series=series)


def run(features: FeatureSet, **context) -> tuple[SegmentationResult, dict, dict]:
    r = HeuristicSegmenter(SegmentationConfig()).segment(features, ThrowContext(throw_id="t", **context))
    assert [e.name for e in r.events] == list(E) and [p.name for p in r.phases] == list(P)  # always complete
    return r, {e.name: e for e in r.events}, {p.name: p for p in r.phases}


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_known_events_are_found_at_any_frame_rate(fps):
    _, ev, _ = run(throw(fps))
    for name, t in {E.MAX_REACH_BACK: BACK, E.RELEASE_ESTIMATED: RELEASE, E.MAX_FOLLOW_THROUGH: FOLLOW,
                    E.PLANT_FOOT_CONTACT: PLANT, E.POWER_POCKET: 1.7, E.MOVEMENT_START: 0.5, E.MOVEMENT_END: 2.6,
                    E.SHOULDER_ROTATION_ONSET: 1.72}.items():
        assert ev[name].time_s == pytest.approx(t, abs=0.04), name
        lo, hi = ev[name].window_s
        assert lo <= t + 0.04 and hi >= t - 0.04 and hi - lo >= 1 / fps - 1e-6


def test_release_is_estimated_with_a_window_and_rotation_is_a_proxy():
    _, ev, _ = run(throw())
    rel = ev[E.RELEASE_ESTIMATED]
    assert rel.kind == MeasurementKind.ESTIMATED and rel.window_s[0] < rel.time_s < rel.window_s[1]
    assert ev[E.SHOULDER_ROTATION_ONSET].kind == ev[E.HIP_ROTATION_ONSET].kind == MeasurementKind.PROXY


def test_phases_follow_events_and_overlap():
    _, ev, ph = run(throw())
    assert (ph[P.REACH_BACK].end_s, ph[P.PULL_THROUGH].start_s) == (ev[E.MAX_REACH_BACK].time_s,) * 2
    assert ph[P.PLANT].start_s < ph[P.PULL_THROUGH].end_s  # overlap is allowed
    assert ph[P.X_STEP].start_s < 1.0 < ph[P.X_STEP].end_s
    assert ph[P.RUN_UP].end_s == ph[P.X_STEP].start_s
    assert ph[P.ACCELERATION].end_s == ev[E.RELEASE_ESTIMATED].time_s


def test_absent_x_step_is_missing_or_not_applicable():
    assert run(throw(x_step=False))[2][P.X_STEP].status == DetectionStatus.MISSING
    still = run(throw(x_step=False), approach=Approach.STANDSTILL)[2]
    assert still[P.X_STEP].status == still[P.RUN_UP].status == DetectionStatus.NOT_APPLICABLE


def test_events_before_the_clip_are_missing_not_invented():
    _, ev, ph = run(throw(t0=1.6))  # starts after max reach-back
    for name in (E.MAX_REACH_BACK, E.REACH_BACK_START, E.MOVEMENT_START):
        assert ev[name].status == DetectionStatus.MISSING and ev[name].time_s is None
    assert ph[P.REACH_BACK].status == ph[P.PULL_THROUGH].status == DetectionStatus.MISSING
    assert ev[E.RELEASE_ESTIMATED].time_s == pytest.approx(RELEASE - 1.6, abs=0.02)


def test_untrusted_signals_and_low_frame_rate_lower_confidence():
    good = run(throw())[1][E.RELEASE_ESTIMATED]
    doubtful = run(throw(validity=ValidityStatus.LOW_CONFIDENCE))[1][E.RELEASE_ESTIMATED]
    slow = run(throw(fps=30))[1][E.RELEASE_ESTIMATED]
    assert good.status == DetectionStatus.DETECTED and doubtful.status == DetectionStatus.LOW_CONFIDENCE
    assert doubtful.confidence < slow.confidence < good.confidence


def test_faster_follow_through_is_recorded_as_violation():
    f = throw()
    speed = next(s for s in f.series if s.spec.name == "throwing_wrist_speed")
    speed.values = [30.0 if abs(t - 1.9) < 0.01 else v for t, v in zip(speed.timestamps_s, speed.values)]
    peak = run(f)[1][E.PEAK_WRIST_SPEED]
    assert peak.time_s == pytest.approx(1.9, abs=0.01) and "after release_estimated" in peak.constraint_violations[0]


def series(f: FeatureSet, name: str) -> FeatureSeries:
    return next(s for s in f.series if s.spec.name == name)


@pytest.mark.parametrize("second, expected", [(1.1, RELEASE), (2.5, 2.2)])
def test_second_stretch_after_release_is_not_the_release(second, expected):
    """The clip starts after the reach back, the arm folds at 2.0 s and stretches again at 2.2 s.
    The second stretch has more events around it, so it scores higher. It is only discarded
    when it is no bigger than the first."""
    start = 1.6
    f = throw(t0=start)
    t = np.array(series(f, "throwing_wrist_forward").timestamps_s) + start
    series(f, "throwing_wrist_forward").values = np.interp(
        t, [BACK, RELEASE, FOLLOW, 2.2, 2.4], [-1.0, 1.2, -0.3, second, -1.2]).tolist()
    series(f, "shoulder_line_forward").values = np.interp(
        t, [0, 1.75, 1.9, 2.1, 2.35], [0.7, 0.7, 0.5, 0.5, -1.0]).tolist()
    r, ev, _ = run(f)
    first, again = r.debug["release_candidates"]  # both stay visible
    assert again["hypothesis_score"] > first["hypothesis_score"]
    assert not first["re_extension"] and again["re_extension"] == (expected == RELEASE)
    assert ev[E.RELEASE_ESTIMATED].time_s == pytest.approx(expected - start, abs=0.02)


def test_plant_is_not_delayed_by_a_stance_that_keeps_widening():
    f = throw()
    t = np.array(series(f, "foot_lead_forward").timestamps_s)
    series(f, "foot_lead_forward").values = np.interp(t, [0, 0.7, 1.0, 1.2, PLANT - 0.1, RELEASE],
                                                      [0.5, 1.0, -0.5, 0.2, 1.5, 2.2]).tolist()
    series(f, "throwing_ankle_forward").values = np.interp(t, [0, 1.2, PLANT - 0.1, 2.2], [0.1, 0.1, 1.0, 0.2]).tolist()
    plant = run(f)[1][E.PLANT_FOOT_CONTACT]
    assert plant.time_s == pytest.approx(PLANT - 0.1, abs=0.03)


def test_failures_are_explained():
    for features, context, text in ((throw(drop=("foot_lead_forward",)), {}, "foot_lead_forward"),
                                    (throw(), {"throw_type": ThrowType.FOREHAND}, "backhand")):
        r, ev, _ = run(features, **context)
        assert text in r.failure_reason and ev[E.RELEASE_ESTIMATED].status == DetectionStatus.FAILED


def test_no_throw_is_not_forced():
    f = throw()
    for s in f.series:
        s.values = [0.5 + 0.001 * np.sin(i) for i in range(len(s.values))]
    assert run(f)[0].failure_reason


def test_captions():
    r, _, ph = run(throw())
    captions = phase_captions(r.phases, [0.1, 1.3, RELEASE - 0.01])
    assert captions[0] == "Setup" and "Reach back" in captions[1] and " + " in captions[2]


def test_cli_segment_never_overwrites(video_dir, tmp_path):
    out = tmp_path / "t"
    assert app.main(["ingest", "--video", str(video_dir / "cfr30.mp4"), "--output", str(out), "--handedness", "right"]) == 0
    assert app.main(["segment", "--output", str(out)]) == 2  # no features yet
    sha = json.loads((out / "metadata.json").read_text())["video"]["sha256"]
    raw = raw_from(swings(), dt=1 / 30)
    raw.source_video_sha256 = sha
    write_json(out / "raw_pose.json", raw)
    assert app.main(["features", "--output", str(out)]) == 0
    stored = json.loads((out / "features.json").read_text())
    synthetic = throw(fps=20)  # 60 samples, placed on the 60 video frames
    for s in synthetic.series:
        s.timestamps_s = stored["series"][0]["timestamps_s"]
    synthetic.source_video_sha256, synthetic.config_sha256 = sha, stored["config_sha256"]
    write_json(out / "features.json", synthetic)
    assert app.main(["segment", "--output", str(out)]) == 0
    before = (out / "predicted_events.json").read_bytes()
    assert app.main(["segment", "--output", str(out)]) == 2
    assert app.main(["segment", "--output", str(out), "--tag", "again"]) == 0
    assert (out / "predicted_events.json").read_bytes() == before
    PredictedEvents.model_validate_json(before)
    PredictedPhases.model_validate_json((out / "segmentations/again/predicted_phases.json").read_text())
    assert (out / "plots/timeline.png").stat().st_size and (out / "segmented_video.mp4").stat().st_size
