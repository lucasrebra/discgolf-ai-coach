"""Coach logic on synthetic signatures: verdict limits and silence when unsure. Says nothing about good advice."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from coach.advice import Verdict as V, blocked, comment_on, load_rules
from motion_engine.schemas import LANDMARK_INDEX, N_LANDMARKS, EventName as E
from motion_engine.schemas.common import CameraView, Handedness, ValidityStatus as S
from motion_engine.schemas.segmentation import HandednessCheck

RULES, N, FPS = load_rules(), 60, 30


def event(name, frame, conf=0.8, margin=0.03):
    t = frame / FPS
    return SimpleNamespace(name=name, frame_index=frame, time_s=t, window_s=(t - margin, t + margin), confidence=conf)


def verdicts(reach=20, plant=20, release=26, follow=32, view=CameraView.SIDE, shoulders=0.0, end=-1.0, hand_seen=True,
             foot_height=0.0, conf=0.8):
    hand = [end if i == follow else 0.0 for i in range(N)]
    seen = [S.VALID if hand_seen or not reach < i < release else S.LOW_CONFIDENCE for i in range(N)]
    series = {"throwing_wrist_forward": SimpleNamespace(values=hand, validity=seen),
              "shoulder_line_forward": SimpleNamespace(values=[shoulders] * N, validity=[S.VALID] * N)}
    events = [event(n, f, conf) for n, f in ((E.MAX_REACH_BACK, reach), (E.PLANT_FOOT_CONTACT, plant),
                                             (E.RELEASE_ESTIMATED, release), (E.MAX_FOLLOW_THROUGH, follow)) if f is not None]
    sig = SimpleNamespace(events=events, time_series=series, context=SimpleNamespace(camera_view=view), quality=None)
    row = [[0.0, 0.0]] * N_LANDMARKS
    row[LANDMARK_INDEX["left_ankle"]], row[LANDMARK_INDEX["right_ankle"]] = [0.0, 2.0], [1.0, 2.0 - foot_height]
    pose = SimpleNamespace(throwing_side="right", body_relative=[row] * N)
    out = comment_on(sig, pose, RULES)
    assert all((c.advice is not None) == (c.verdict == V.IMPROVE) and c.sources for c in out)
    return {c.rule: c.verdict for c in out}


def test_everything_in_place_is_good():
    assert set(verdicts().values()) == {V.GOOD}


@pytest.mark.parametrize("plant,expected", [(20, V.GOOD), (25, V.UNSURE), (27, V.UNSURE), (36, V.IMPROVE)])
def test_release_is_judged_only_outside_the_uncertainty(plant, expected):
    assert verdicts(plant=plant)["release_after_plant"] == expected


@pytest.mark.parametrize("reach,expected", [(20, V.GOOD), (17, V.GOOD), (16, V.UNSURE), (10, V.IMPROVE), (24, V.UNSURE), (26, V.IMPROVE)])
def test_reach_peak_against_plant(reach, expected):
    assert verdicts(reach=reach)["reach_peak_at_plant"] == expected


@pytest.mark.parametrize("value,view,expected", [
    (0.1, CameraView.SIDE, V.GOOD), (0.4, CameraView.SIDE, V.UNSURE), (0.65, CameraView.SIDE, V.IMPROVE),
    (0.65, CameraView.OBLIQUE, V.UNSURE)])
def test_shoulders_need_a_side_view(value, view, expected):
    assert verdicts(shoulders=value, view=view)["shoulder_turn"] == expected


def test_a_floating_front_foot_silences_the_plant_rules():
    v = verdicts(plant=36, foot_height=0.8)
    assert v["release_after_plant"] == v["reach_peak_at_plant"] == V.UNSURE


def test_a_hand_lost_in_the_pull_silences_the_reach_rules():
    v = verdicts(reach=10, shoulders=0.65, hand_seen=False)
    assert v["reach_peak_at_plant"] == v["shoulder_turn"] == V.UNSURE


def test_short_follow_through_is_not_called_a_fault():
    assert verdicts(end=0.5)["follow_through"] == verdicts(end=-0.1)["follow_through"] == V.UNSURE


def test_missing_or_uncertain_events_give_no_advice():
    assert V.IMPROVE not in verdicts(plant=None, reach=None).values()
    assert set(verdicts(conf=0.2).values()) == {V.UNSURE}


@pytest.mark.parametrize("warning,doubtful,release,silent", [
    (None, False, 26, False), ("uncertain_thrower", False, 26, True), (None, True, 26, True), (None, False, None, True)])
def test_no_comments_when_the_throw_itself_is_in_doubt(warning, doubtful, release, silent):
    quality = SimpleNamespace(warnings=[SimpleNamespace(code=warning)] if warning else [])
    events = [event(E.RELEASE_ESTIMATED, release)] if release else []
    hand = HandednessCheck(given=Handedness.RIGHT, score_given=5.0, score_other=8.0, doubtful=doubtful)
    assert (blocked(SimpleNamespace(events=events, quality=quality), hand) is not None) == silent


def test_the_engine_does_not_depend_on_the_coach():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in [root / "app.py", *(root / "motion_engine").rglob("*.py")]:
        assert "import coach" not in f.read_text() and "from coach" not in f.read_text()
