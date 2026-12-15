"""Feature time series. They describe the movement and carry no notion of good or bad."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import FeatureConfig
from ..pose.processing import LOW_CONFIDENCE, MISSING, VALIDITY_ORDER, PoseTrack
from ..pose.temporal_filtering import derivative
from ..schemas.common import MeasurementKind
from ..schemas.features import FeatureSeries, FeatureSpec
from ..schemas.pose import LANDMARK_INDEX, NormalizedPose

_PROJECTED = "2D projection: changes with camera angle as well as with the joint"
_WORLD = "from MediaPipe world coordinates, whose depth is unvalidated"


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Interior angle at b in degrees; 180 = straight."""
    u, v = a - b, c - b
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return np.degrees(np.abs(np.arctan2(cross, (u * v).sum(axis=-1))))


def unwrap_segments(deg: np.ndarray) -> np.ndarray:
    """Remove 360-degree jumps inside each gap-free stretch."""
    out = deg.copy()
    ok = np.isfinite(deg)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        out[s:e] = np.unwrap(deg[s:e], period=360)
    return out


def compute_features(track: PoseTrack, norm: NormalizedPose, body: np.ndarray,
                     cfg: FeatureConfig) -> list[FeatureSeries]:
    """``body`` is the body-relative array [F, L, 2] returned by ``normalize``.

    Series are named throwing_/other_ when handedness is known, left_/right_
    otherwise. Forward-signed series need a known throw direction.
    """
    out: list[FeatureSeries] = []
    known = norm.throwing_side != "unknown"
    thr = norm.throwing_side if known else "left"
    sides = {("throwing" if known else "left"): thr, ("other" if known else "right"): "right" if thr == "left" else "left"}
    directed = norm.throw_direction != "unknown"
    # y down -> up, so that positive always means forward / up.
    up = body * np.array([1.0, -1.0])

    def add(name: str, values: np.ndarray, unit: str, coords: str, kind: MeasurementKind, landmarks: list[str],
            description: str, caveats: list[str], differentiated: bool = False,
            unreliable: np.ndarray | None = None) -> None:
        idx = [LANDMARK_INDEX[n] for n in landmarks]
        state = track.validity[:, idx].max(axis=1)
        conf = track.visibility[:, idx].min(axis=1)  # NaN if any landmark has none
        if differentiated:  # depends on the neighbouring samples too
            pad = np.r_[0, np.where(state == MISSING, 0, state), 0]
            state = np.where(state == MISSING, MISSING, np.maximum(state, np.maximum(pad[:-2], pad[2:])))
        if unreliable is not None:
            state = np.where(unreliable, np.maximum(state, LOW_CONFIDENCE), state)
        ok = np.isfinite(values)
        state = np.where(ok, state, MISSING)
        out.append(FeatureSeries(
            spec=FeatureSpec(name=name, unit=unit, coordinate_system=coords, kind=kind,
                             required_landmarks=landmarks, description=description, caveats=caveats),
            timestamps_s=track.ts.tolist(),
            values=[round(float(v), 5) if k else None for v, k in zip(values, ok)],
            confidence=[round(float(c), 4) if k and np.isfinite(c) else None for c, k in zip(conf, ok)],
            validity=[VALIDITY_ORDER[s] for s in state]))

    hips = ["left_hip", "right_hip"]
    for label, side in sides.items():
        w = LANDMARK_INDEX[f"{side}_wrist"]
        wrist = [f"{side}_wrist", *hips]
        if directed:
            add(f"{label}_wrist_forward", up[:, w, 0], "torso_lengths", "body_relative_2d", MeasurementKind.OBSERVED,
                wrist, "wrist position ahead of the pelvis along the throw direction (negative = behind)", [_PROJECTED])
        add(f"{label}_wrist_height", up[:, w, 1], "torso_lengths", "body_relative_2d", MeasurementKind.OBSERVED,
            wrist, "wrist height above the pelvis", [_PROJECTED])
        speed = np.linalg.norm(derivative(track.ts, up[:, w], track.breaks[:, w]), axis=1)
        add(f"{label}_wrist_speed", speed, "torso_lengths/s", "body_relative_2d", MeasurementKind.OBSERVED,
            wrist, "wrist speed relative to the pelvis in the image plane",
            [_PROJECTED, "motion towards or away from the camera is not seen",
             "underestimated when the frame rate is low"], differentiated=True)
        for joint, (a, b, c) in {"elbow": ("shoulder", "elbow", "wrist"), "knee": ("hip", "knee", "ankle")}.items():
            names = [f"{side}_{p}" for p in (a, b, c)]
            pts = [body[:, LANDMARK_INDEX[n]] for n in names]
            add(f"{label}_{joint}_angle_2d", joint_angle(*pts), "deg", "image_2d", MeasurementKind.OBSERVED, names,
                f"apparent {joint} angle, 180 = straight", [_PROJECTED],
                unreliable=np.minimum(*(np.linalg.norm(p - pts[1], axis=1) for p in (pts[0], pts[2])))
                < cfg.min_segment_length)

    first, second = sides.values()
    if directed:
        feet = [f"{first}_ankle", f"{second}_ankle"]
        i, j = (LANDMARK_INDEX[n] for n in feet)
        add("foot_lead_forward", up[:, i, 0] - up[:, j, 0], "torso_lengths", "body_relative_2d",
            MeasurementKind.OBSERVED, feet,
            "how far the throwing-side ankle is ahead of the other along the throw (negative = feet crossed)",
            [_PROJECTED])
        add("throwing_ankle_forward", up[:, i, 0], "torso_lengths", "body_relative_2d", MeasurementKind.OBSERVED,
            [f"{first}_ankle", *hips],
            "throwing-side ankle position ahead of the pelvis along the throw direction (negative = behind)",
            [_PROJECTED])
    limbs = [f"{s}_{p}" for s in ("left", "right") for p in ("shoulder", "elbow", "wrist", "knee", "ankle")]
    speeds = np.stack([np.linalg.norm(derivative(track.ts, up[:, LANDMARK_INDEX[n]],
                                                 track.breaks[:, LANDMARK_INDEX[n]]), axis=1) for n in limbs])
    complete = np.isfinite(speeds).all(axis=0)
    activity = np.full(len(track.ts), np.nan)
    activity[complete] = np.median(speeds[:, complete], axis=0)
    add("body_activity", activity, "torso_lengths/s", "body_relative_2d", MeasurementKind.OBSERVED, [*limbs, *hips],
        "median speed of shoulders, elbows, wrists, knees and ankles relative to the pelvis",
        [_PROJECTED, "walking at constant pace still counts as activity"], differentiated=True)
    for part in ("shoulder", "hip"):
        names = [f"{first}_{part}", f"{second}_{part}"]
        i, j = (LANDMARK_INDEX[n] for n in names)
        if directed:
            add(f"{part}_line_forward", up[:, i, 0] - up[:, j, 0], "torso_lengths", "body_relative_2d",
                MeasurementKind.PROXY, names,
                f"how far the throwing {part} is ahead of the other along the throw; stands in for {part} rotation",
                [_PROJECTED, "not an angle; the same value occurs facing towards or away from the camera"])
        d = track.world[:, i] - track.world[:, j]
        yaw = np.degrees(np.arctan2(d[:, 2], d[:, 0] * (-1 if norm.mirrored else 1)))
        add(f"{part}_yaw_world", unwrap_segments(yaw), "deg", "world_estimated", MeasurementKind.ESTIMATED, names,
            f"rotation of the {part} line about the vertical axis", [_WORLD, "offset is arbitrary; compare changes only"])

    trunk = up[:, [LANDMARK_INDEX["left_shoulder"], LANDMARK_INDEX["right_shoulder"]]].mean(axis=1)
    lean = np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1]))
    add("trunk_lean_2d", lean, "deg", "image_2d", MeasurementKind.OBSERVED,
        ["left_shoulder", "right_shoulder", *hips],
        "pelvis-to-shoulders line from vertical, positive = " + ("forward" if directed else "image right"), [_PROJECTED])
    return out


def features_table(series: list[FeatureSeries]) -> pd.DataFrame:
    """Wide table: time_s, then value and validity columns per feature. Missing stays empty."""
    cols: dict[str, list] = {"time_s": series[0].timestamps_s}
    for s in series:
        cols[s.spec.name] = s.values
        cols[f"{s.spec.name}__validity"] = [v.value for v in s.validity]
    return pd.DataFrame(cols)
