"""Find and repair tracker errors in the raw pose. The raw file is never changed.

Coordinates here are pelvis-relative and in torso lengths, so camera pan and
image size do not matter. Every change is returned as a PoseCorrection.
"""

from __future__ import annotations

import numpy as np

from ..config import CleaningConfig
from ..schemas.pose import LANDMARK_INDEX, LANDMARK_NAMES, PoseCorrection

_ARM = ("shoulder", "elbow", "wrist", "pinky", "index", "thumb")
_LEG = ("hip", "knee", "ankle", "heel", "foot_index")
GROUPS = {"arms": (_ARM, _ARM[:3]), "legs": (_LEG, _LEG[:3])}  # (relabelled, used as evidence)


def _idx(side: str, parts: tuple[str, ...]) -> list[int]:
    return [LANDMARK_INDEX[f"{side}_{p}"] for p in parts]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (first, last) index of each run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def swapped_frames(rel: np.ndarray, ts: np.ndarray, group: str, cfg: CleaningConfig) -> np.ndarray:
    """Boolean mask of frames whose left/right labels should be exchanged for ``group``.

    Two-state shortest path over the whole clip. Looking at the full sequence
    separates a brief label flip from a fast real rotation, which also looks
    like a swap between two frames but never flips back.
    """
    out = np.zeros(len(rel), dtype=bool)
    parts = GROUPS[group][1]
    left, right = rel[:, _idx("left", parts)], rel[:, _idx("right", parts)]
    frames = np.flatnonzero(np.isfinite(left).all(axis=(1, 2)) & np.isfinite(right).all(axis=(1, 2)))
    if len(frames) < 2:
        return out
    dt_typ = float(np.median(np.diff(ts)))
    unary = np.array([0.0, cfg.swapped_label_cost_per_s * dt_typ])
    cost = unary.copy()
    back = []
    for a, b in zip(frames, frames[1:]):
        if ts[b] - ts[a] > cfg.max_pair_interval_s:
            keep = change = 0.0  # too far apart to compare
        else:
            keep = float(np.linalg.norm(left[b] - left[a], axis=1).sum()
                         + np.linalg.norm(right[b] - right[a], axis=1).sum())
            change = float(np.linalg.norm(left[b] - right[a], axis=1).sum()
                           + np.linalg.norm(right[b] - left[a], axis=1).sum())
        step = cost[:, None] + np.array([[keep, change], [change, keep]])
        back.append(step.argmin(axis=0))
        cost = step.min(axis=0) + unary
    state = int(cost.argmin())
    for f, prev in zip(frames[::-1], [*back[::-1], None]):
        out[f] = bool(state)
        if prev is not None:
            state = int(prev[state])
    return out


def exchange_labels(arr: np.ndarray, mask: np.ndarray, group: str) -> None:
    """Swap left/right entries of [F, L, ...] in place for the masked frames."""
    left, right = _idx("left", GROUPS[group][0]), _idx("right", GROUPS[group][0])
    for f in np.flatnonzero(mask):
        arr[f, left + right] = arr[f, right + left]


def find_spikes(track: np.ndarray, ts: np.ndarray, cfg: CleaningConfig) -> list[int]:
    """Single frames where one landmark [F, 2] leaves its path and comes straight back."""
    valid = list(np.flatnonzero(np.isfinite(track).all(axis=1)))
    removed: list[int] = []
    while len(valid) >= 3:
        v = np.array(valid)
        a, b, c = v[:-2], v[1:-1], v[2:]
        w = ((ts[b] - ts[a]) / (ts[c] - ts[a]))[:, None]
        deviation = np.linalg.norm(track[b] - ((1 - w) * track[a] + w * track[c]), axis=1)
        excess = deviation - np.linalg.norm(track[c] - track[a], axis=1)
        close = (ts[b] - ts[a] <= cfg.max_pair_interval_s) & (ts[c] - ts[b] <= cfg.max_pair_interval_s)
        excess = np.where(close, excess, -np.inf)
        k = int(excess.argmax())
        if excess[k] <= cfg.spike_min_deviation:
            break
        removed.append(int(b[k]))
        valid.remove(int(b[k]))
    return sorted(removed)


def implausible_steps(track: np.ndarray, ts: np.ndarray, cfg: CleaningConfig) -> np.ndarray:
    """breaks[f] is True if the landmark moves impossibly fast between f-1 and f."""
    speed = np.linalg.norm(np.diff(track, axis=0), axis=1) / np.diff(ts)
    return np.r_[False, np.nan_to_num(speed) > cfg.max_landmark_speed]


def swap_corrections(mask: np.ndarray, group: str) -> list[PoseCorrection]:
    parts = GROUPS[group][0]
    names = [LANDMARK_NAMES[i] for i in _idx("left", parts) + _idx("right", parts)]
    return [PoseCorrection(kind="swap_corrected", landmarks=names, frame_range=r) for r in runs(mask)]
