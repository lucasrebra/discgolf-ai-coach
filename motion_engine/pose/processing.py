"""Raw pose -> cleaned, gap-filled, smoothed pose with per-landmark validity flags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import ProcessingConfig
from ..schemas.common import ValidityStatus as V
from ..schemas.pose import (
    LANDMARK_INDEX, LANDMARK_NAMES, FilteredPose, PoseCorrection, PoseSequence, RawPose, Vec,
)
from .cleaning import GROUPS, exchange_labels, find_spikes, implausible_steps, runs, swap_corrections, swapped_frames
from .pose_quality import torso_length_px
from .temporal_filtering import fill_short_gaps, smooth


# Validity as integers ordered from best to worst, so the worst of several is their maximum.
VALIDITY_ORDER = (V.VALID, V.INTERPOLATED, V.LOW_CONFIDENCE, V.MISSING)
VALID, INTERPOLATED, LOW_CONFIDENCE, MISSING = range(4)


@dataclass
class PoseTrack:
    """Array form used by later stages. NaN = missing."""

    ts: np.ndarray          # [F]
    px: np.ndarray          # [F, L, 3]; z is relative depth scaled like x
    world: np.ndarray       # [F, L, 3]
    visibility: np.ndarray  # [F, L]
    validity: np.ndarray    # [F, L] index into VALIDITY_ORDER
    breaks: np.ndarray      # [F, L]; True = do not differentiate between f-1 and f
    torso_px: float


def to_array(rows: list, n_landmarks: int, channels: int) -> np.ndarray:
    out = np.full((len(rows), n_landmarks, channels), np.nan)
    for f, row in enumerate(rows):
        for i, v in enumerate(row or []):
            if v is not None:
                out[f, i] = [np.nan if c is None else c for c in v]
    return out


def to_rows(arr: np.ndarray) -> list[list[Vec]]:
    ok = np.isfinite(arr).all(axis=2)
    return [[[round(float(c), 6) for c in arr[f, i]] if ok[f, i] else None for i in range(arr.shape[1])]
            for f in range(arr.shape[0])]


def pelvis(xy: np.ndarray) -> np.ndarray:
    return xy[:, [LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"]]].mean(axis=1, keepdims=True)


def process_pose(raw: RawPose, cfg: ProcessingConfig) -> tuple[FilteredPose, PoseTrack]:
    seq, c = raw.image, cfg.cleaning
    if seq.image_width is None or seq.image_height is None:
        raise ValueError("raw pose has no image size")
    n_lm = len(LANDMARK_NAMES)
    ts = np.asarray(seq.timestamps_s)
    scale = np.array([seq.image_width, seq.image_height, seq.image_width], dtype=float)
    px = to_array(seq.coords, n_lm, 3) * scale
    world = to_array(raw.world.coords, n_lm, 3)
    vis = to_array([None if r is None else [[v] for v in r] for r in seq.visibility], n_lm, 1)[..., 0]
    torso = torso_length_px(px[..., :2])
    if not np.isfinite(torso) or torso <= 0:
        raise ValueError("no frame has both shoulders and hips; pose cannot be scaled")

    corrections: list[PoseCorrection] = []
    doubtful = np.zeros((len(ts), n_lm), dtype=bool)
    if c.correct_swaps:
        rel = (px[..., :2] - pelvis(px[..., :2])) / torso
        for group in GROUPS:
            mask = swapped_frames(rel, ts, group, c)
            for arr in (px, world, vis):
                exchange_labels(arr, mask, group)
            found = swap_corrections(mask, group)
            corrections += found
            if found:
                doubtful[np.ix_(mask, [LANDMARK_INDEX[n] for n in found[0].landmarks])] = True

    rel = (px[..., :2] - pelvis(px[..., :2])) / torso
    for i, name in enumerate(LANDMARK_NAMES):
        for f in find_spikes(rel[:, i], ts, c):
            px[f, i] = world[f, i] = np.nan
            corrections.append(PoseCorrection(kind="spike_removed", landmarks=[name], frame_range=(f, f)))

    rel = (px[..., :2] - pelvis(px[..., :2])) / torso
    filled = np.zeros((len(ts), n_lm), dtype=bool)
    breaks = np.zeros((len(ts), n_lm), dtype=bool)
    for i, name in enumerate(LANDMARK_NAMES):
        breaks[:, i] = implausible_steps(rel[:, i], ts, c)
        for f in np.flatnonzero(breaks[:, i]):
            doubtful[f - 1:f + 1, i] = True
            corrections.append(PoseCorrection(kind="implausible_step", landmarks=[name],
                                              frame_range=(int(f) - 1, int(f))))
        both, filled[:, i] = fill_short_gaps(ts, np.hstack([px[:, i] / torso, world[:, i]]), cfg.filtering.max_gap_s)
        # Smooth gap-free stretches only, and never across an implausible step.
        for a, b in runs(np.isfinite(both).all(axis=1)):
            cuts = [a, *(int(f) for f in np.flatnonzero(breaks[:, i]) if a < f <= b), b + 1]
            for s, e in zip(cuts, cuts[1:]):
                both[s:e] = smooth(ts[s:e], both[s:e], cfg.filtering)
        px[:, i], world[:, i] = both[:, :3] * torso, both[:, 3:]

    # A wrist that jumped may have landed on the other arm, and nothing later can prove otherwise.
    arms = [LANDMARK_INDEX[f"{s}_{p}"] for s in ("left", "right") for p in GROUPS["arms"][0]]
    wrists = [LANDMARK_INDEX["left_wrist"], LANDMARK_INDEX["right_wrist"]]
    for f in np.flatnonzero(breaks[:, wrists].any(axis=1)):
        after = (ts >= ts[f]) & (ts <= ts[f] + c.doubt_after_wrist_step_s)
        doubtful[np.ix_(after, arms)] = True

    validity = np.full((len(ts), n_lm), VALID)
    validity[doubtful | (np.nan_to_num(vis) < c.low_visibility)] = LOW_CONFIDENCE
    validity[filled] = INTERPOLATED
    validity[~np.isfinite(px).all(axis=2)] = MISSING

    def sequence(src: PoseSequence, arr: np.ndarray) -> PoseSequence:
        rows = to_rows(arr)
        present = [any(v is not None for v in r) for r in rows]
        rows_vis = [[None if not np.isfinite(v) else float(v) for v in r] for r in vis]
        return src.model_copy(update={
            "schema_version": FilteredPose.model_fields["schema_version"].default,
            "detected": present, "coords": rows, "visibility": rows_vis, "presence": [None] * len(ts)})

    filtered = FilteredPose(
        source_video_sha256=raw.source_video_sha256, config_sha256=cfg.sha256(),
        filter_method=cfg.filtering.method, image=sequence(raw.image, px / scale),
        world=sequence(raw.world, world), validity=[[VALIDITY_ORDER[v] for v in row] for row in validity], corrections=corrections)
    return filtered, PoseTrack(ts, px, world, vis, validity, breaks, torso)
