"""Choosing the thrower among several people, on synthetic bodies. Mechanics only."""

from __future__ import annotations

import numpy as np
import pytest

from motion_engine.config import PoseQualityConfig, ThrowerConfig
from motion_engine.pose import FramePose, PoseEstimator, assess_pose_quality, estimate_thrower_pose
from motion_engine.pose.people import rank_people, uncrop
from motion_engine.schemas import LANDMARK_INDEX, N_LANDMARKS, QualityReport
from motion_engine.video_processing import VideoReader
from test_pose import standing

CFG = ThrowerConfig()


def person(x: float, width: int, height: int, swing: float = 0.0, scale: float = 0.2) -> FramePose:
    """Someone at pixel ``x``; ``swing`` moves both wrists sideways, in torso lengths (100 px * scale)."""
    px = (standing() - (320, 240)) * scale + (x, height / 2)
    for side in ("left", "right"):
        px[LANDMARK_INDEX[f"{side}_wrist"], 0] += swing * 100 * scale
    pts = [[a / width, b / height, 0.1] for a, b in px]
    return FramePose(image=pts, world=pts, visibility=[0.9] * N_LANDMARKS, presence=[0.9] * N_LANDMARKS)


def swing(t: float) -> float:
    return 1.5 * float(np.sin(2 * np.pi * t))


class Scene(PoseEstimator):
    """A still bystander at 25 % of the width and a thrower at 75 %. One-person mode returns the bystander
    unless the image is cropped, as happened on a real clip."""

    name, version, model_name = "fake", "0", "fake"

    def __init__(self, n: int, full: int, thrower_moves=True, crop_works=True, follows="bystander"):
        self.n, self.full, self.moves, self.crop_works, self.follows = n, full, thrower_moves, crop_works, follows

    def people(self, frame):
        h, w = frame.image.shape[:2]
        move = swing(frame.timestamp_s) if self.moves else 0.0
        return person(0.25 * w, w, h), person(0.75 * w, w, h, move)

    def process(self, frame):
        h, w = frame.image.shape[:2]
        if w < self.full:
            return person(w / 2, w, h, swing(frame.timestamp_s)) if self.crop_works else None
        return self.people(frame)[0 if self.follows == "bystander" else 1]

    def process_people(self, frame):
        a, b = self.people(frame)
        return [a, b] if frame.index % 2 else [b, a]  # the order carries no information


def run(video_dir, cfg=CFG, **scene):
    reader = VideoReader(video_dir / "cfr30.mp4")
    full = reader.metadata.display_width
    return estimate_thrower_pose(reader, lambda n: Scene(n, full, **scene), cfg, "cfg")


def warned(raw) -> set[str]:
    report = assess_pose_quality(QualityReport(stages_assessed=["video"]), raw, PoseQualityConfig(), CFG)
    return {w.code for w in report.warnings}


def pelvis_x(raw) -> np.ndarray:
    hips = [LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"]]
    return np.array([np.mean([row[i][0] for i in hips]) for row in raw.image.coords])


def test_track_on_a_bystander_is_replaced_by_the_thrower(video_dir):
    raw = run(video_dir)
    assert raw.thrower.source == "cropped_to_thrower" and all(raw.image.detected)
    assert pelvis_x(raw) == pytest.approx(0.75, abs=0.05)
    assert raw.thrower.people[0].arm_movement > 1 > raw.thrower.people[1].arm_movement
    assert "thrower_selected" in warned(raw)


def test_track_already_on_the_thrower_is_left_untouched(video_dir):
    raw, alone = run(video_dir, follows="thrower"), run(video_dir, ThrowerConfig(max_people=1), follows="thrower")
    assert raw.thrower.source == "single_person_tracker" and alone.thrower is None
    assert raw.image == alone.image and raw.world == alone.world
    assert "thrower_selected" not in warned(raw)


def test_falls_back_to_the_detector_when_the_crop_fails(video_dir):
    raw = run(video_dir, crop_works=False)
    assert raw.thrower.source == "multi_person_tracker" and raw.thrower.crop_px is None
    assert pelvis_x(raw) == pytest.approx(0.75, abs=0.01)


def test_warns_when_nobody_moves(video_dir):
    assert "no_clear_throw_movement" in warned(run(video_dir, thrower_moves=False))


def test_two_active_people_are_reported():
    ts = np.arange(60) / 30
    frames = [[person(160, 640, 480, swing(t)), person(480, 640, 480, 0.9 * swing(t))] for t in ts]
    ranked = rank_people(frames, ts, 640, 480, CFG)
    assert len(ranked) == 2 and ranked[1][0] / ranked[0][0] == pytest.approx(0.9, abs=0.02)


def test_walking_and_camera_pan_do_not_count_as_arm_movement():
    ts = np.arange(60) / 30
    ranked = rank_people([[person(100 + 150 * t, 640, 480)] for t in ts], ts, 640, 480, CFG)
    assert len(ranked) == 1 and ranked[0][0] == pytest.approx(0, abs=1e-6)


def test_same_person_found_twice_counts_once():
    ts = np.arange(60) / 30
    frames = [[person(300, 640, 480, swing(t)), person(303, 640, 480, swing(t))] for t in ts]
    assert len(rank_people(frames, ts, 640, 480, CFG)) == 1


def test_uncrop_maps_back_to_the_full_image():
    inside = person(50, 200, 100)
    full = uncrop(inside, (300, 40, 500, 140), 800, 400)
    i = LANDMARK_INDEX["left_hip"]
    assert full.image[i][0] * 800 == pytest.approx(300 + inside.image[i][0] * 200)
    assert full.image[i][1] * 400 == pytest.approx(40 + inside.image[i][1] * 100)
    assert full.image[i][2] == pytest.approx(0.1 * 200 / 800) and full.world == inside.world
