"""Cleaning, filtering, normalization and features on synthetic motion with known answers."""

from __future__ import annotations

import json

import numpy as np
import pytest

import app
from motion_engine.biomechanics import compute_features, features_table
from motion_engine.biomechanics.features import joint_angle
from motion_engine.config import CleaningConfig, FilterConfig, load_config
from motion_engine.io import write_json
from motion_engine.pose import normalize, process_pose
from motion_engine.pose.cleaning import find_spikes
from motion_engine.pose.processing import INTERPOLATED, LOW_CONFIDENCE, MISSING, VALID
from motion_engine.pose.temporal_filtering import derivative, fill_short_gaps, smooth
from motion_engine.schemas import LANDMARK_INDEX, FeatureSet, FilteredPose, Handedness, NormalizedPose, ThrowType
from test_pose import _swap, raw_from, standing

METHODS = ["none", "moving_average", "savgol", "one_euro"]
IRREGULAR = np.cumsum(np.r_[0, np.tile([1 / 60, 1 / 60, 1 / 30], 20)])


def clip(n: int = 60) -> np.ndarray:
    return np.repeat(standing()[None], n, axis=0)


def run(raw, side=Handedness.RIGHT, direction=None):
    cfg = load_config()
    filtered, track = process_pose(raw, cfg)
    norm, body = normalize(track, side, ThrowType.BACKHAND, "x", cfg, direction)
    return filtered, track, norm, {s.spec.name: s for s in compute_features(track, norm, body, cfg.features)}


def swings() -> np.ndarray:
    """Right wrist oscillates, so left/right carry different motion."""
    px = clip()
    px[:, LANDMARK_INDEX["right_wrist"], 0] -= 60 * np.sin(np.linspace(0, 2 * np.pi, 60))
    return px


@pytest.mark.parametrize("method", METHODS)
def test_filters_keep_constants_and_have_no_lag(method):
    cfg = FilterConfig(method=method)
    assert smooth(IRREGULAR, np.full((61, 2), 3.0), cfg) == pytest.approx(np.full((61, 2), 3.0))
    bump = np.exp(-((IRREGULAR - IRREGULAR[30]) / 0.1) ** 2)[:, None]
    assert abs(int(smooth(IRREGULAR, bump, cfg)[:, 0].argmax()) - 30) <= 1


def test_savgol_is_exact_for_quadratics_on_irregular_times():
    x = (3 * IRREGULAR ** 2 - IRREGULAR + 1)[:, None]
    assert smooth(IRREGULAR, x, FilterConfig(method="savgol")) == pytest.approx(x)


@pytest.mark.parametrize("method", METHODS[1:])
def test_filters_reduce_noise(method):
    noise = np.random.default_rng(0).normal(0, 0.02, (61, 1))
    assert smooth(IRREGULAR, noise, FilterConfig(method=method)).std() < 0.9 * noise.std()


def test_derivative_uses_real_time_and_stops_at_breaks():
    x = (2 * IRREGULAR)[:, None]
    none = np.zeros(61, dtype=bool)
    assert derivative(IRREGULAR, x, none) == pytest.approx(np.full((61, 1), 2.0))
    cut = none.copy()
    cut[30] = True
    jump = x + 100 * (np.arange(61) >= 30)[:, None]
    assert derivative(IRREGULAR, jump, cut) == pytest.approx(np.full((61, 1), 2.0))
    x[10] = np.nan
    assert np.isnan(derivative(IRREGULAR, x, none)[:, 0]).sum() == 1


def test_only_short_gaps_are_filled():
    t = np.arange(20) / 60
    x = np.c_[t, t].copy()
    x[3:5] = x[10:18] = np.nan
    out, filled = fill_short_gaps(t, x, 0.1)
    assert np.flatnonzero(filled).tolist() == [3, 4]
    assert out[3:5] == pytest.approx(np.c_[t, t][3:5]) and np.isnan(out[10:18]).all()


def test_gap_validity_end_to_end():
    det = [i not in (10, 11) and not 30 <= i < 45 for i in range(60)]
    filtered, track, _, feats = run(raw_from(clip(), det))
    w = LANDMARK_INDEX["right_wrist"]
    assert (track.validity[[10, 11], w] == INTERPOLATED).all() and (track.validity[30:45, w] == MISSING).all()
    assert track.validity[20, w] == VALID
    assert filtered.image.coords[35][w] is None
    s = feats["throwing_wrist_speed"]
    assert s.values[35] is None and s.validity[35].value == "missing" and s.validity[10].value == "interpolated"
    assert s.validity[20].value == "valid"


def test_swap_is_undone_and_flagged():
    px = swings()
    px[20:26] = [_swap(p) for p in px[20:26]]
    filtered, track, *_ = run(raw_from(px))
    swaps = [c for c in filtered.corrections if c.kind == "swap_corrected"]
    assert [c.frame_range for c in swaps] == [(20, 25), (20, 25)]  # arms and legs
    _, clean, *_ = run(raw_from(swings()))
    assert track.px == pytest.approx(clean.px)
    assert (track.validity[20:26, LANDMARK_INDEX["left_wrist"]] == LOW_CONFIDENCE).all()


def test_visible_turn_is_not_undone():
    px = clip()
    px[..., 0] = 320 + (px[..., 0] - 320) * np.cos(np.linspace(0, np.pi, 60))[:, None]
    filtered, *_ = run(raw_from(px))
    assert filtered.corrections == []


def test_single_frame_spike_is_removed_but_reversal_is_kept():
    t = np.arange(30) / 60
    track = np.c_[np.abs(t - 0.25) * 10, np.zeros(30)]  # sharp real reversal
    assert find_spikes(track, t, CleaningConfig()) == []
    track[12, 1] += 1.0
    assert find_spikes(track, t, CleaningConfig()) == [12]


def test_implausible_wrist_step_is_not_differentiated():
    px = clip()
    px[30:, LANDMARK_INDEX["right_wrist"], 0] += 150
    filtered, track, _, feats = run(raw_from(px))
    assert {c.kind for c in filtered.corrections} == {"implausible_step"}
    assert max(v for v in feats["throwing_wrist_speed"].values if v is not None) == pytest.approx(0, abs=1e-6)
    assert track.validity[40, LANDMARK_INDEX["left_wrist"]] == LOW_CONFIDENCE  # which arm it is, is unknown


def test_joint_angle():
    o = np.zeros(2)
    assert joint_angle(np.array([1, 0]), o, np.array([0, 1])) == pytest.approx(90)
    assert joint_angle(np.array([1, 0]), o, np.array([-2, 0])) == pytest.approx(180)


def test_foreshortened_segment_marks_angle_low_confidence():
    px = clip()
    px[20:, LANDMARK_INDEX["right_wrist"]] = px[20:, LANDMARK_INDEX["right_elbow"]] + (0, 5)
    s = run(raw_from(px))[3]["throwing_elbow_angle_2d"]
    assert s.validity[5].value == "valid" and s.validity[50].value == "low_confidence"


def test_direction_and_handedness_mirroring():
    px = swings()
    right = run(raw_from(px))
    assert right[2].throw_direction == "image_left" and right[2].mirrored is True
    mirrored = _mirror(px)
    left = run(raw_from(mirrored), Handedness.LEFT)
    assert left[2].throw_direction == "image_right" and left[2].mirrored is False
    for name in ("throwing_wrist_forward", "throwing_wrist_speed", "shoulder_line_forward", "trunk_lean_2d"):
        assert left[3][name].values == pytest.approx(right[3][name].values, abs=1e-4)
    assert run(raw_from(px), direction="image_right")[2].throw_direction_source == "user"


def _mirror(px: np.ndarray) -> np.ndarray:
    """What a left-handed mirror image looks like: flip x and exchange the labels."""
    out = np.array([_swap(p) for p in px])
    out[..., 0] = 640 - out[..., 0]
    return out


def test_unknown_handedness_stays_unknown():
    _, _, norm, feats = run(raw_from(clip()), Handedness.UNKNOWN)
    assert norm.throw_direction == "unknown" and norm.mirrored is None and norm.throwing_side == "unknown"
    assert "left_wrist_speed" in feats and not any("throwing" in n or "forward" in n for n in feats)


def test_pelvis_relative_features_ignore_camera_pan():
    still = run(raw_from(swings()))[3]["throwing_wrist_speed"].values
    panned = swings()
    panned[..., 0] += np.linspace(0, 100, 60)[:, None]
    assert run(raw_from(panned))[3]["throwing_wrist_speed"].values == pytest.approx(still, abs=1e-4)


def test_cli_features(video_dir, tmp_path):
    out = tmp_path / "t"
    assert app.main(["ingest", "--video", str(video_dir / "cfr30.mp4"), "--output", str(out), "--handedness", "right"]) == 0
    assert app.main(["features", "--output", str(out)]) == 2  # no pose yet
    raw = raw_from(swings(), dt=1 / 30)
    raw.source_video_sha256 = json.loads((out / "metadata.json").read_text())["video"]["sha256"]
    write_json(out / "raw_pose.json", raw)
    before = (out / "raw_pose.json").read_bytes()
    for _ in range(2):  # derived outputs may be recomputed
        assert app.main(["features", "--output", str(out)]) == 0
    assert (out / "raw_pose.json").read_bytes() == before
    features = FeatureSet.model_validate_json((out / "features.json").read_text())
    FilteredPose.model_validate_json((out / "filtered_pose.json").read_text())
    NormalizedPose.model_validate_json((out / "normalized_pose.json").read_text())
    assert len(features_table(features.series)) == 60
    for name in ("features.csv", "features_config.yaml", "plots/features.png", "filtered_video.mp4"):
        assert (out / name).stat().st_size > 0
