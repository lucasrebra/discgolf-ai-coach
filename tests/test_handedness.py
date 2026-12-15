"""Warning about a possibly wrong hand, on a synthetic throw. Mechanics only."""

from __future__ import annotations

import numpy as np
import pytest

import app
from motion_engine.config import ProcessingConfig
from motion_engine.io import read_json, write_json
from motion_engine.pipeline import features_from_pose
from motion_engine.schemas import LANDMARK_INDEX, FeatureSet, Handedness, RawPose, ThrowContext
from motion_engine.segmentation import HeuristicSegmenter
from motion_engine.segmentation.handedness import check_handedness, is_doubtful
from test_pose import raw_from, standing
from test_segmentation import throw

CFG = ProcessingConfig()


def thrower(side: str, fps: float = 30) -> RawPose:
    """A body (torso 100 px) that throws with ``side`` towards the right of the image."""
    s = {x.spec.name: np.array(x.values) * 100 for x in throw(fps).series}
    other = "left" if side == "right" else "right"
    px = np.repeat(standing()[None], len(s["foot_lead_forward"]), axis=0)

    def put(part: str, x: np.ndarray) -> None:
        px[:, LANDMARK_INDEX[part], 0] = 320 + x

    put(f"{side}_wrist", s["throwing_wrist_forward"])
    put(f"{side}_shoulder", s["shoulder_line_forward"] / 2)
    put(f"{other}_shoulder", -s["shoulder_line_forward"] / 2)
    put(f"{side}_ankle", s["throwing_ankle_forward"])
    put(f"{other}_ankle", s["throwing_ankle_forward"] - s["foot_lead_forward"])
    return raw_from(px, dt=1 / fps)


def check(raw: RawPose, hand: str):
    context = ThrowContext(throw_id="t", handedness=hand)
    series = features_from_pose(raw, context, CFG, "image_right")[2]
    result = HeuristicSegmenter(CFG.segmentation).segment(
        FeatureSet(source_video_sha256="x", config_sha256="y", series=series), context)
    before = result.model_copy(deep=True)
    out = check_handedness(raw, context, result, CFG, "image_right")
    assert result == before
    return out


@pytest.mark.parametrize("side,wrong", [("right", "left"), ("left", "right")])
def test_only_the_wrong_hand_is_doubted(side, wrong):
    good, bad = check(thrower(side), side), check(thrower(side), wrong)
    assert not good.doubtful and bad.doubtful
    assert f"--handedness {side}" in bad.message
    assert (good.score_given, good.score_other) == (bad.score_other, bad.score_given)


def test_unknown_hand_is_not_checked():
    raw = thrower("right")
    result = HeuristicSegmenter(CFG.segmentation).segment(throw(), ThrowContext(throw_id="t"))
    assert check_handedness(raw, ThrowContext(throw_id="t", handedness=Handedness.UNKNOWN), result, CFG) is None


@pytest.mark.parametrize("given,other,doubtful", [
    (8.0, 8.5, False), (7.0, 8.0, True), (5.0, 6.9, False), (None, 7.5, True), (None, 6.0, False), (None, None, False),
    (8.0, None, False)])
def test_doubt_needs_a_good_and_clearly_better_score(given, other, doubtful):
    assert is_doubtful(given, other, 7.0, 1.0) is doubtful


def test_segment_stores_and_prints_the_doubt(video_dir, tmp_path, capsys):
    d = tmp_path / "t"
    assert app.main(["ingest", "--video", str(video_dir / "cfr30.mp4"), "--output", str(d), "--handedness", "left"]) == 0
    raw = thrower("right")
    raw.source_video_sha256 = read_json(d / "metadata.json")["video"]["sha256"]
    write_json(d / "raw_pose.json", raw)
    assert app.main(["features", "--output", str(d), "--throw-direction", "right"]) == 0
    capsys.readouterr()
    app.main(["segment", "--output", str(d)])
    assert "handedness_doubtful" in capsys.readouterr().out
    assert read_json(d / "predicted_events.json")["handedness_check"]["doubtful"] is True
