"""Who is throwing? Follow everyone in view and pick the person whose arms move most.

The single-person tracker locks onto whoever it finds first and never says whose body it follows.
Arm movement is measured relative to the person's own pelvis, so walking and camera pan do not count.
This is a guess: nothing recognises a throw. Doubtful choices are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from ..config import ThrowerConfig
from ..schemas.pose import LANDMARK_INDEX, PersonSummary, Vec
from .estimator import FramePose

Region = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels; x1 and y1 are exclusive

_SHOULDERS = [LANDMARK_INDEX["left_shoulder"], LANDMARK_INDEX["right_shoulder"]]
_HIPS = [LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"]]
_WRISTS = [LANDMARK_INDEX["left_wrist"], LANDMARK_INDEX["right_wrist"]]


@dataclass
class Body:
    """Pixel positions needed to follow one person in one frame."""

    pose: FramePose
    pelvis: np.ndarray   # [2]
    torso: float         # mid-shoulder to mid-hip, px
    wrists: np.ndarray   # [2, 2], relative to the pelvis


@dataclass
class Person:
    frames: list[int] = field(default_factory=list)
    bodies: list[Body] = field(default_factory=list)

    @property
    def torso(self) -> float:
        """A bent torso looks short from some angles, so the median is used as the body scale."""
        return float(np.median([b.torso for b in self.bodies]))


def body(pose: FramePose, width: int, height: int) -> Optional[Body]:
    need = [*_SHOULDERS, *_HIPS, *_WRISTS]
    if any(pose.image[i] is None or None in pose.image[i][:2] for i in need):
        return None
    xy = {i: np.array([pose.image[i][0] * width, pose.image[i][1] * height]) for i in need}
    pelvis = (xy[_HIPS[0]] + xy[_HIPS[1]]) / 2
    torso = float(np.linalg.norm((xy[_SHOULDERS[0]] + xy[_SHOULDERS[1]]) / 2 - pelvis))
    if torso <= 0:
        return None
    return Body(pose, pelvis, torso, np.array([xy[i] - pelvis for i in _WRISTS]))


def follow_people(frames: list[list[Body]], ts: np.ndarray, cfg: ThrowerConfig) -> list[Person]:
    """Link detections between frames, closest pelvis first."""
    people: list[Person] = []
    for f, bodies in enumerate(frames):
        pairs = []
        for p, person in enumerate(people):
            gap = ts[f] - ts[person.frames[-1]]
            if gap > cfg.max_lost_s:
                continue
            reach = cfg.max_step_torso + cfg.max_drift_torso_s * gap
            for b, seen in enumerate(bodies):
                d = float(np.linalg.norm(seen.pelvis - person.bodies[-1].pelvis)) / person.torso
                if d <= reach:
                    pairs.append((d, p, b))
        used_people: set[int] = set()
        used_bodies: set[int] = set()
        for _, p, b in sorted(pairs):
            if p in used_people or b in used_bodies:
                continue
            used_people.add(p)
            used_bodies.add(b)
            people[p].frames.append(f)
            people[p].bodies.append(bodies[b])
        people += [Person([f], [seen]) for b, seen in enumerate(bodies) if b not in used_bodies]
    return people


def arm_movement(person: Person, ts: np.ndarray, cfg: ThrowerConfig) -> float:
    """Largest area side a wrist sweeps within ``activity_window_s``, in torso lengths.

    The 10-90 percentile range ignores single misplaced frames.
    """
    t = ts[person.frames]
    wrists = np.array([b.wrists for b in person.bodies]) / person.torso
    best = 0.0
    for start in t:
        inside = (t >= start) & (t <= start + cfg.activity_window_s)
        if t[inside][-1] - start < 0.5 * cfg.activity_window_s:
            continue  # too short to judge
        lo, hi = np.percentile(wrists[inside], [10, 90], axis=0)
        best = max(best, float(np.linalg.norm(hi - lo, axis=1).max()))
    return best


def agreement(track: list[Optional[FramePose]], person: Person, width: int, height: int, cfg: ThrowerConfig) -> float:
    """Share of the person's frames in which ``track`` is on them."""
    near = []
    for f, b in zip(person.frames, person.bodies):
        other = body(track[f], width, height) if track[f] else None
        near.append(other is not None and
                    np.linalg.norm(other.pelvis - b.pelvis) <= cfg.same_person_torso * person.torso)
    return float(np.mean(near))


def _usable(poses: list[FramePose], width: int, height: int, cfg: ThrowerConfig) -> list[Body]:
    """Bodies of one frame. The detector sometimes finds the same person twice; one is kept."""
    out: list[Body] = []
    for b in (body(p, width, height) for p in poses):
        if b and all(np.linalg.norm(b.pelvis - o.pelvis) > cfg.duplicate_torso * o.torso for o in out):
            out.append(b)
    return out


def rank_people(everyone: list[list[FramePose]], ts: np.ndarray, width: int, height: int,
                cfg: ThrowerConfig) -> list[tuple[float, Person]]:
    """(arm movement, person), most active first. People seen only briefly are ignored."""
    people = follow_people([_usable(poses, width, height, cfg) for poses in everyone], ts, cfg)
    kept = [p for p in people if ts[p.frames[-1]] - ts[p.frames[0]] >= cfg.min_presence_s]
    return sorted(((arm_movement(p, ts, cfg), p) for p in kept), key=lambda x: -x[0])


def summarize(ranked: list[tuple[float, Person]], width: int, height: int) -> list[PersonSummary]:
    return [PersonSummary(frame_range=(p.frames[0], p.frames[-1]), n_frames=len(p.frames), arm_movement=m,
                          pelvis_first=[float(v) for v in p.bodies[0].pelvis / (width, height)])
            for m, p in ranked]


def region_of(person: Person, width: int, height: int, cfg: ThrowerConfig) -> Region:
    """Image area the person moves through, with a margin, in whole pixels."""
    xy = np.array([v[:2] for b in person.bodies for v in b.pose.image if v is not None and None not in v[:2]])
    xy = xy * (width, height)
    margin = cfg.crop_margin_torso * person.torso
    x0, y0 = np.maximum(np.floor(xy.min(axis=0) - margin), 0)
    x1, y1 = np.minimum(np.ceil(xy.max(axis=0) + margin), (width, height))
    return int(x0), int(y0), int(x1), int(y1)


def uncrop(pose: FramePose, region: Region, width: int, height: int) -> FramePose:
    """Coordinates of a pose found in the cropped image, expressed in the full image.

    z is relative to the image width, like x.
    """
    x0, y0, x1, y1 = region
    sx, sy = (x1 - x0) / width, (y1 - y0) / height

    def full(v: Vec) -> Vec:
        if v is None:
            return None
        x, y, z = v
        return [None if x is None else x0 / width + x * sx, None if y is None else y0 / height + y * sy,
                None if z is None else z * sx]

    return replace(pose, image=[full(v) for v in pose.image])
