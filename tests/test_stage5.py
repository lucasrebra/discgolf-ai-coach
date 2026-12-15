"""Signature, annotation, evaluation and reproducibility. Labels here are invented."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app
from motion_engine.annotation import AnnotationConflict, load_annotation, new_annotation, save_annotation
from motion_engine.annotation.store import DEFINITIONS, NAMES, order_problems, put_event, put_phase, unlabelled
from motion_engine.evaluation import EvaluationConfig, ThrowPair, evaluate
from motion_engine.evaluation.metrics import interval_iou
from motion_engine.io import read_json, write_json
from motion_engine.pose import default_model_path
from motion_engine.reproducibility import is_reproducible
from motion_engine.schemas import (
    AnnotatedEvent, AnnotatedPhase, AnnotationStatus, EventName as E, ManualAnnotation, MotionSignature, PhaseName as P,
    PredictedEvents, PredictedPhases, ProcessingMetadata, QualityReport, ThrowContext, VideoMetadata,
)
from motion_engine.signature import build_signature
from test_features import swings
from test_pose import raw_from
from test_segmentation import run, throw

ROOT = Path(__file__).resolve().parents[1]
TOOL = str(ROOT / "motion_engine/annotation/app.py")
CFG = EvaluationConfig(tolerances_s=[0.034, 0.067])


def predictions(features=None) -> tuple[PredictedEvents, PredictedPhases]:
    r, *_ = run(features or throw())
    common = dict(source_video_sha256="x", config_sha256="y", segmenter=r.segmenter, segmenter_version=r.segmenter_version)
    return PredictedEvents(events=r.events, **common), PredictedPhases(phases=r.phases, **common)


def pair(events: list[AnnotatedEvent], phases=(), features=None, **ann) -> ThrowPair:
    ev, ph = predictions(features)
    return ThrowPair("t", 1 / 60, ManualAnnotation(throw_id="t", annotator_id="a", events=events, phases=list(phases), **ann), ev, ph)


# ---- evaluation ---------------------------------------------------------------------------------

def test_errors_and_counts():
    truth = {e.name: e.time_s for e in predictions()[0].events}
    p = pair([AnnotatedEvent(name=E.RELEASE_ESTIMATED, time_s=truth[E.RELEASE_ESTIMATED] + 0.05),
              AnnotatedEvent(name=E.MAX_REACH_BACK, time_s=truth[E.MAX_REACH_BACK], uncertain=True),
              AnnotatedEvent(name=E.POWER_POCKET, absent=True)])
    ev = evaluate([p], CFG)["new_videos"]["events"]
    rel = ev["release_estimated"]
    assert rel["found"] == 1 and rel["median_error_s"] == pytest.approx(-0.05)  # predicted too early
    assert rel["within_tolerance"] == {"0.034": 0, "0.067": 1}
    assert ev["max_reach_back"]["uncertain_label"] == 1 and "median_error_s" not in ev["max_reach_back"]
    assert ev["power_pocket"]["false_alarm"] == 1 and ev["movement_end"]["not_labelled"] == 1


def test_missed_and_correctly_absent():
    late = throw(t0=1.6)  # reach-back happened before the clip
    ev = evaluate([pair([AnnotatedEvent(name=E.MAX_REACH_BACK, time_s=0.0), AnnotatedEvent(name=E.MOVEMENT_START, absent=True)],
                        features=late)], CFG)["new_videos"]["events"]
    assert ev["max_reach_back"]["missed"] == 1 and ev["movement_start"]["correctly_absent"] == 1


def test_development_videos_are_never_mixed_with_new_ones():
    p = pair([AnnotatedEvent(name=E.RELEASE_ESTIMATED, time_s=1.8)], based_on_prediction="abc")
    r = evaluate([p], CFG.model_copy(update={"development_videos_sha256": ["x"]}))
    assert r["new_videos"] is None and r["development_videos"]["n_throws"] == 1
    assert r["development_videos"]["n_labelled_after_seeing_predictions"] == 1


def test_phases_use_direct_labels_or_event_bounds():
    ev, ph = predictions()
    t = {e.name: e.time_s for e in ev.events}
    x = next(q for q in ph.phases if q.name == P.X_STEP)
    labels = [AnnotatedEvent(name=n, time_s=t[n]) for n in (E.MAX_REACH_BACK, E.RELEASE_ESTIMATED)]
    r = evaluate([pair(labels, [AnnotatedPhase(name=P.X_STEP, start_s=x.start_s, end_s=x.end_s)])], CFG)["new_videos"]["phases"]
    assert r["pull_through"]["mean_iou"] == r["x_step"]["mean_iou"] == pytest.approx(1)
    assert r["reach_back"]["not_labelled"] == 1
    assert interval_iou((0, 2), (1, 3)) == pytest.approx(1 / 3) and interval_iou((0, 1), (2, 3)) == 0


# ---- signature ----------------------------------------------------------------------------------

def _video() -> VideoMetadata:
    return VideoMetadata(path="v", file_name="v", file_size_bytes=1, sha256="x", coded_width=1, coded_height=1, display_width=1,
                         display_height=1, frame_count=1, duration_s=1, frame_rate={}, probe_backend="ffprobe")


def test_signature_combines_uncertainty_and_keeps_missing():
    features = throw(t0=1.6)
    ev, ph = predictions(features)
    meta = ProcessingMetadata(engine_version="0", config_version="0", config_sha256="y")
    sig = build_signature(ThrowContext(throw_id="t"), _video(), features, ev, ph, QualityReport(), meta)
    assert MotionSignature.model_validate_json(sig.model_dump_json()) == sig
    rel = {(r.from_event, r.to_event): r for r in sig.temporal_relationships}
    lost = rel["max_reach_back", "release_estimated"]
    assert lost.delta_s is None and lost.confidence == 0 and "max_reach_back" in lost.note
    kept = rel["release_estimated", "max_follow_through"]
    assert kept.delta_window_s[0] < kept.delta_s < kept.delta_window_s[1] and kept.delta_s == pytest.approx(0.2, abs=0.03)
    values = {s.name: s for s in sig.scalar_features}
    assert values["throwing_wrist_forward@max_reach_back"].value is None
    assert values["duration@reach_back"].validity.value == "missing"
    with pytest.raises(ValueError, match="different configurations"):
        build_signature(ThrowContext(throw_id="t"), _video(), features, ev, ph, None, meta.model_copy(update={"config_sha256": "z"}))


# ---- analyze ------------------------------------------------------------------------------------

def _analyze(monkeypatch, video: Path, out: Path, track, *extra: str) -> int:
    """Real pipeline on a test pattern, with a synthetic track in place of the pose model."""
    import motion_engine.pose as pose

    class NoModel:
        def __init__(self, cfg): ...
        def __enter__(self): return self
        def __exit__(self, *exc): ...

    def fake(reader, estimator, config_sha256):
        raw = raw_from(track, dt=1 / 30, detected=None if track.any() else [False] * len(track))
        raw.source_video_sha256, raw.config_sha256 = reader.metadata.sha256, config_sha256
        return raw

    monkeypatch.setattr(pose, "MediaPipeEstimator", NoModel)
    monkeypatch.setattr(pose, "run_pose_estimation", fake)
    return app.main(["analyze", "--video", str(video), "--output", str(out), "--handedness", "right", *extra])


def test_analyze_gives_the_same_as_the_single_steps(video_dir, tmp_path, monkeypatch, outputs):
    out = tmp_path / "a"
    code = _analyze(monkeypatch, video_dir / "cfr30.mp4", out, swings())
    single = outputs / "t1"
    for name, key in (("features.json", "series"), ("predicted_events.json", "events"), ("predicted_phases.json", "phases")):
        assert read_json(out / name)[key] == read_json(single / name)[key]
    assert code == (1 if read_json(out / "predicted_events.json")["failure_reason"] else 0)
    MotionSignature.model_validate(read_json(out / "motion_signature.json"))
    assert (out / "annotated_video.mp4").is_file() and (out / "filtered_video.mp4").is_file()


def test_analyze_never_touches_an_existing_directory(video_dir, tmp_path, monkeypatch, capsys):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "notes.txt").write_text("mine")
    assert _analyze(monkeypatch, video_dir / "cfr30.mp4", tmp_path / "a", swings()) == 2
    assert "not empty" in capsys.readouterr().err and [p.name for p in (tmp_path / "a").iterdir()] == ["notes.txt"]


def test_analyze_stops_with_a_reason_when_nobody_is_visible(video_dir, tmp_path, monkeypatch, capsys):
    out = tmp_path / "a"
    assert _analyze(monkeypatch, video_dir / "cfr30.mp4", out, swings() * 0) == 2
    assert "features: no person was detected" in capsys.readouterr().err
    assert (out / "raw_pose.json").is_file() and not (out / "features.json").exists()


# ---- annotation ---------------------------------------------------------------------------------

@pytest.fixture
def outputs(video_dir, tmp_path, monkeypatch) -> Path:
    """One ingested throw with predictions, in the layout the tools expect."""
    d = tmp_path / "outputs" / "t1"
    video = tmp_path / "v.mp4"
    shutil.copy(video_dir / "cfr30.mp4", video)
    assert app.main(["ingest", "--video", str(video), "--output", str(d), "--handedness", "right"]) == 0
    raw = raw_from(swings(), dt=1 / 30)
    raw.source_video_sha256 = read_json(d / "metadata.json")["video"]["sha256"]
    write_json(d / "raw_pose.json", raw)
    assert app.main(["features", "--output", str(d)]) == 0
    app.main(["segment", "--output", str(d)])
    monkeypatch.setenv("MOTION_ENGINE_OUTPUTS", str(d.parent))
    return d.parent


def test_store_protects_other_work(outputs):
    d = outputs / "t1"
    first = save_annotation(d, new_annotation(d, "ana"))
    with pytest.raises(AnnotationConflict, match="ana"):
        save_annotation(d, new_annotation(d, "bob"))
    save_annotation(d, first)
    with pytest.raises(AnnotationConflict, match="ha cambiado"):
        save_annotation(d, first)  # stale copy


def test_completeness_and_order():
    ann = ManualAnnotation(throw_id="t", annotator_id="a", status=AnnotationStatus.COMPLETE)
    ann = put_event(ann, AnnotatedEvent(name=E.RELEASE_ESTIMATED, time_s=1.0))
    assert ann.status == AnnotationStatus.IN_PROGRESS  # edits reopen it
    ann = put_event(ann, AnnotatedEvent(name=E.MAX_REACH_BACK, time_s=1.5))
    assert order_problems(ann) == ["«Reach back máximo» está después de «Suelta del disco (release)»"]
    ann = put_phase(ann, AnnotatedPhase(name=P.X_STEP, start_s=0.1))
    assert "x_step" in unlabelled(ann) and "release_estimated" not in unlabelled(ann)


def test_annotation_tool_end_to_end(outputs, capsys):
    d = outputs / "t1"
    before = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    at = AppTest.from_file(TOOL, default_timeout=60).run()
    assert not at.exception and not (d / "manual_annotations.json").exists()
    at.text_input(key="annotator").set_value("ana").run()
    assert not at.exception
    assert not any("predicho" in m.value for m in at.markdown)  # blind by default
    at.slider(key="frame").set_value(50).run()  # second chunk
    at.button(key="step1").click().run()
    at.button(key="set_release_estimated").click().run()
    ann = load_annotation(d)
    assert ann.events[0].time_s == pytest.approx(51 / 30) and ann.based_on_prediction is None
    at.button(key="unsure_release_estimated").click().run()
    assert load_annotation(d).events[0].uncertain
    at.button(key="unsure_release_estimated").click().run()
    for ev in E:
        if ev != E.RELEASE_ESTIMATED:
            at.button(key=f"absent_{ev.value}").click().run()
    for ph in (P.RUN_UP, P.X_STEP):
        at.button(key=f"absent_{ph.value}").click().run()
    assert app.main(["evaluate", "--outputs", str(outputs)]) == 2  # not complete yet
    next(b for b in at.button if b.label == "Marcar como completo").click().run()
    assert not at.exception and load_annotation(d).status == AnnotationStatus.COMPLETE
    at.toggle(key="show_predictions").set_value(True).run()
    assert not at.exception and load_annotation(d).based_on_prediction
    assert at.toggle(key="show_predictions").value and set(NAMES) == set(DEFINITIONS) >= set(E)
    assert {p: p.read_bytes() for p in before} == before  # nothing else was touched

    capsys.readouterr()
    report = outputs / "report.json"
    assert app.main(["evaluate", "--outputs", str(outputs), "--report", str(report)]) == 0
    assert "NEW VIDEOS: 1 throw(s), 1 labelled after seeing predictions" in capsys.readouterr().out
    assert json.loads(report.read_text())["development_videos"] is None


def test_tool_refuses_other_annotator(outputs):
    d = outputs / "t1"
    save_annotation(d, new_annotation(d, "ana"))
    at = AppTest.from_file(TOOL, default_timeout=60).run()
    at.text_input(key="annotator").set_value("bob").run()
    assert not at.exception and "ana" in at.error[0].value


# ---- reproducibility ----------------------------------------------------------------------------

def test_is_reproducible_is_strict():
    assert is_reproducible({"a": True, "b": 0.0, "c": {"x": 0.0}})
    for bad in ({"a": False}, {"b": 1e-9}, {"c": {"x": 0.0, "y": float("inf")}}):
        assert not is_reproducible(bad)


@pytest.mark.skipif(not default_model_path("full").is_file(), reason="pose models not downloaded")
def test_verify_detects_changes(outputs, video_dir, tmp_path):
    out = tmp_path / "real"
    assert app.main(["ingest", "--video", str(video_dir / "cfr30.mp4"), "--output", str(out)]) == 0
    assert app.main(["pose", "--output", str(out), "--no-overlay"]) == 0
    assert app.main(["verify", "--output", str(out)]) == 0
    assert app.main(["verify", "--output", str(outputs / "t1")]) == 1  # its raw pose did not come from the video


def test_review_report_shows_labels_and_who_made_them(outputs, monkeypatch):
    import runpy
    import sys

    d, script = outputs / "t1", str(ROOT / "scripts/review_report.py")
    monkeypatch.setattr(sys, "argv", [script, "--labels", str(outputs), "--results", str(outputs)])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(script, run_name="__main__")
    assert e.value.code == 2  # nothing annotated yet
    ann = new_annotation(d, "ia_x").model_copy(update={"status": AnnotationStatus.COMPLETE})
    save_annotation(d, ann.model_copy(update={"events": [AnnotatedEvent(name=E.RELEASE_ESTIMATED, time_s=1.0)]}))
    with pytest.raises(SystemExit) as e:
        runpy.run_path(script, run_name="__main__")
    page = (outputs / "informe.html").read_text()
    assert e.value.code == 0 and "las ha hecho una IA" in page and "<title>Marca: 1.000 s</title>" in page
