"""Pose mechanics on synthetic data. These say nothing about landmark accuracy."""

from __future__ import annotations

import json

import numpy as np
import pytest

import app
from motion_engine.config import PoseConfig, PoseQualityConfig
from motion_engine.io import write_json
from motion_engine.pose import (
    FramePose, MediaPipeEstimator, PoseEstimator, assess_pose_quality, default_model_path, run_pose_estimation,
)
from motion_engine.pose.mediapipe_estimator import next_timestamp_ms
from motion_engine.schemas import LANDMARK_INDEX, LANDMARK_NAMES, N_LANDMARKS, PoseSequence, QualityReport, RawPose
from motion_engine.video_processing import VideoReader
from motion_engine.visualization import write_overlay_video

needs_model = pytest.mark.skipif(not default_model_path("lite").is_file(), reason="pose models not downloaded")
W, H = 640, 480
_Y = {"shoulder": 120, "elbow": 170, "wrist": 220, "hip": 220, "knee": 310, "ankle": 400}


def standing() -> np.ndarray:
    """[L, 2] pixels of a person facing the camera; left landmarks at larger x."""
    pts = np.full((N_LANDMARKS, 2), (320.0, 100.0))
    for name, i in LANDMARK_INDEX.items():
        side, _, part = name.partition("_")
        if part in _Y:
            pts[i] = 320 + (40 if side == "left" else -40), _Y[part]
    return pts


def raw_from(px: np.ndarray, detected=None, visibility=None, dt=1 / 60) -> RawPose:
    n = len(px)
    det = [True] * n if detected is None else list(detected)
    vis = np.full((n, N_LANDMARKS), 0.9) if visibility is None else visibility
    common = dict(
        estimator="fake", estimator_version="0", model_name="fake", frame_indices=list(range(n)),
        timestamps_s=[i * dt for i in range(n)], detected=det,
        coords=[[[x / W, y / H, 0.0] for x, y in px[f]] if det[f] else [None] * N_LANDMARKS for f in range(n)],
        visibility=[vis[f].tolist() if det[f] else None for f in range(n)],
        presence=[vis[f].tolist() if det[f] else None for f in range(n)], image_width=W, image_height=H,
    )
    return RawPose(source_video_sha256="x", config_sha256="y",
                   image=PoseSequence(coordinate_space="image_normalized", **common),
                   world=PoseSequence(coordinate_space="world_estimated_m", **common))


def assess(raw: RawPose) -> QualityReport:
    return assess_pose_quality(QualityReport(stages_assessed=["video"]), raw, PoseQualityConfig())


def codes(report: QualityReport) -> set[str]:
    return {w.code for w in report.warnings}


class FakeEstimator(PoseEstimator):
    name, version, model_name = "fake", "0", "fake"

    def __init__(self, missing=()):
        self.missing, self.seen = set(missing), []

    def process(self, frame):
        self.seen.append(frame.timestamp_s)
        if frame.index in self.missing:
            return None
        pts = [[x / W, y / H, 0.0] for x, y in standing()]
        return FramePose(image=pts, world=pts, visibility=[0.9] * N_LANDMARKS, presence=[0.9] * N_LANDMARKS)


def test_run_uses_container_timestamps_and_keeps_missing_null(video_dir):
    reader, est = VideoReader(video_dir / "vfr.mp4"), FakeEstimator(missing=[3])
    raw = run_pose_estimation(reader, est, "cfg")
    assert raw.image.timestamps_s == reader.timeline.timestamps_s == est.seen
    assert raw.image.detected.count(False) == 1 and raw.image.coords[3] == [None] * N_LANDMARKS
    assert raw.image.visibility[3] is None and raw.frames_not_decoded == []
    assert RawPose.model_validate_json(raw.model_dump_json()) == raw


def test_undecoded_frames_are_recorded(video_dir):
    reader = VideoReader(video_dir / "cfr30.mp4")
    ts = reader.timeline.timestamps_s
    reader.timeline = reader.timeline.model_copy(update={"timestamps_s": ts + [ts[-1] + 1 / 30]})
    raw = run_pose_estimation(reader, FakeEstimator(), "cfg")
    assert raw.frames_not_decoded == [len(ts)] and raw.image.detected[-1] is False
    assert "frames_not_decoded" in codes(assess(raw))


def test_timestamp_ms_strictly_increasing():
    out, last = [], -1
    for t in (0.0, 0.0004, 0.0008, 0.0333):
        last = next_timestamp_ms(t, last)
        out.append(last)
    assert out == [0, 1, 2, 33]


def test_protected_file_is_not_overwritten(tmp_path):
    write_json(tmp_path / "raw_pose.json", {"a": 1})
    with pytest.raises(FileExistsError):
        write_json(tmp_path / "raw_pose.json", {"a": 2})
    assert json.loads((tmp_path / "raw_pose.json").read_text()) == {"a": 1}


def test_clean_track_has_no_pose_warnings():
    report = assess(raw_from(np.repeat(standing()[None], 30, axis=0)))
    assert report.warnings == [] and report.stages_assessed == ["video", "pose"]
    assert report.pose_metrics["torso_length_px"] == pytest.approx(100)
    assert report.pose_metrics["median_body_height_px"] == pytest.approx(280)


def test_detection_gap_and_rate():
    det = [not 10 <= i < 20 for i in range(60)]
    report = assess(raw_from(np.repeat(standing()[None], 60, axis=0), det))
    gap = next(w for w in report.warnings if w.code == "detection_gap")
    assert gap.frame_range == (10, 19) and gap.value == pytest.approx(11 / 60)
    assert "low_detection_rate" in codes(report)


def test_no_person_is_critical():
    report = assess(raw_from(np.repeat(standing()[None], 5, axis=0), [False] * 5))
    assert report.worst_severity.value == "critical" and report.pose_metrics["detection_rate"] == 0


def test_visibility_framing_and_size():
    px = np.repeat(standing()[None], 20, axis=0)
    vis = np.full((20, N_LANDMARKS), 0.9)
    vis[:10, LANDMARK_INDEX["left_wrist"]] = 0.1
    px[:5, LANDMARK_INDEX["right_ankle"], 1] = H + 30
    low = [w for w in assess(raw_from(px, visibility=vis)).warnings]
    assert {w.code for w in low} == {"low_landmark_visibility", "body_out_of_frame"}
    assert "left_wrist" in next(w.message for w in low if w.code == "low_landmark_visibility")
    assert "small_person" in codes(assess(raw_from(px[10:] * 0.5)))


def _swap(px: np.ndarray) -> np.ndarray:
    order = [LANDMARK_INDEX[n.replace("left", "#").replace("right", "left").replace("#", "right")]
             for n in LANDMARK_NAMES]
    return px[order]


def test_swap_detected_but_smooth_rotation_is_not():
    px = np.repeat(standing()[None], 20, axis=0)
    px[10:] = _swap(px[10])
    report = assess(raw_from(px))
    assert report.pose_metrics["suspected_left_right_swap_count"] == 1
    # The body turning 180 degrees over 0.5 s moves left and right through each other continuously.
    turn = np.repeat(standing()[None], 30, axis=0)
    turn[..., 0] = 320 + (turn[..., 0] - 320) * np.cos(np.linspace(0, np.pi, 30))[:, None]
    assert "suspected_left_right_swap" not in codes(assess(raw_from(turn)))


def test_tracking_jump():
    px = np.repeat(standing()[None], 20, axis=0)
    px[10:, :, 0] += 150
    report = assess(raw_from(px))
    assert next(w for w in report.warnings if w.code == "suspected_tracking_jump").frame_range == (10, 10)


@pytest.mark.parametrize("name,duration", [("cfr30.mp4", 2.0), ("vfr.mp4", 2.0)])
def test_overlay_preserves_duration(video_dir, tmp_path, name, duration):
    reader = VideoReader(video_dir / name)
    raw = run_pose_estimation(reader, FakeEstimator(missing=[0]), "cfg")
    write_overlay_video(reader, raw.image, tmp_path / "o.mp4")
    out = VideoReader(tmp_path / "o.mp4")
    assert (out.metadata.display_width, out.metadata.display_height) == (W, H)
    assert out.metadata.duration_s == pytest.approx(duration, abs=0.04)
    assert [p.name for p in tmp_path.iterdir()] == ["o.mp4"]


@needs_model
def test_cli_pose_on_video_without_person(video_dir, tmp_path, capsys):
    out = str(tmp_path / "t")
    assert app.main(["pose", "--output", out]) == 2  # not ingested
    assert app.main(["ingest", "--video", str(video_dir / "cfr30.mp4"), "--output", out]) == 0
    assert app.main(["pose", "--output", out]) == 0
    raw = RawPose.model_validate_json((tmp_path / "t/raw_pose.json").read_text())
    report = QualityReport.model_validate_json((tmp_path / "t/quality_report.json").read_text())
    assert len(raw.image.detected) == 60 and raw.model_sha256
    assert report.stages_assessed == ["video", "pose"]
    before = (tmp_path / "t/raw_pose.json").read_bytes()
    assert app.main(["pose", "--output", out]) == 2
    assert app.main(["ingest", "--video", str(video_dir / "cfr30.mp4"), "--output", out]) == 2
    assert (tmp_path / "t/raw_pose.json").read_bytes() == before


@needs_model
def test_mediapipe_returns_none_without_person(video_dir):
    frame = next(iter(VideoReader(video_dir / "cfr30.mp4")))
    frame.image[:] = 127
    with MediaPipeEstimator(PoseConfig(model="lite")) as est:
        assert est.process(frame) is None
