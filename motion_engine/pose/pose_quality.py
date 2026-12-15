"""Pose-based recording checks: does the raw track look usable?

These describe the recording and the tracker, never the throw. Thresholds are
untuned heuristics, and swaps and tracking jumps are reported as *suspected*.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..config import PoseQualityConfig, ThrowerConfig
from ..schemas.common import Severity
from ..schemas.pose import LANDMARK_INDEX, PoseSequence, RawPose
from ..schemas.quality import QualityReport, QualityWarning

_PAIRS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
KEY_LANDMARKS = tuple(f"{side}_{part}" for part in _PAIRS for side in ("left", "right"))
_LEFT = [LANDMARK_INDEX[f"left_{p}"] for p in _PAIRS]
_RIGHT = [LANDMARK_INDEX[f"right_{p}"] for p in _PAIRS]
_KEY = [LANDMARK_INDEX[n] for n in KEY_LANDMARKS]


def image_px(seq: PoseSequence) -> np.ndarray:
    """[F, L, 2] pixel coordinates; NaN where missing."""
    if seq.image_width is None or seq.image_height is None:
        raise ValueError("pose sequence has no image size")
    out = np.full((len(seq.detected), len(seq.landmark_names), 2), np.nan)
    for f, row in enumerate(seq.coords):
        for i, v in enumerate(row or []):
            if v is not None and v[0] is not None and v[1] is not None:
                out[f, i] = v[0] * seq.image_width, v[1] * seq.image_height
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (first, last) index of each run of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def _gap_seconds(run: tuple[int, int], ts: np.ndarray) -> float:
    """Time between the detections around the gap (or the clip boundary)."""
    return float(ts[min(run[1] + 1, len(ts) - 1)] - ts[max(run[0] - 1, 0)])


def torso_length_px(px: np.ndarray) -> float:
    """Median mid-shoulder to mid-hip distance; NaN if never available."""
    sh = px[:, [LANDMARK_INDEX["left_shoulder"], LANDMARK_INDEX["right_shoulder"]]].mean(axis=1)
    hip = px[:, [LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"]]].mean(axis=1)
    d = np.linalg.norm(sh - hip, axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan")


def suspected_swaps(px: np.ndarray, ts: np.ndarray, torso: float, cfg: PoseQualityConfig) -> list[int]:
    """Frames where exchanging left/right labels explains the motion much better.

    Real crossings are continuous and pass through small separations, so pairs
    that are close together are ignored.
    """
    out = []
    for f in range(1, len(px)):
        if ts[f] - ts[f - 1] > cfg.max_pair_interval_s:
            continue
        a_l, a_r, b_l, b_r = px[f - 1, _LEFT], px[f - 1, _RIGHT], px[f, _LEFT], px[f, _RIGHT]
        min_sep = cfg.swap_min_separation_torso * torso
        use = ((np.linalg.norm(a_l - a_r, axis=1) > min_sep) & (np.linalg.norm(b_l - b_r, axis=1) > min_sep))
        if use.sum() < 2:
            continue
        same = (np.linalg.norm(b_l - a_l, axis=1) + np.linalg.norm(b_r - a_r, axis=1))[use].sum()
        swapped = (np.linalg.norm(b_l - a_r, axis=1) + np.linalg.norm(b_r - a_l, axis=1))[use].sum()
        if swapped < cfg.swap_cost_ratio * same:
            out.append(f)
    return out


def suspected_jumps(px: np.ndarray, ts: np.ndarray, torso: float, cfg: PoseQualityConfig) -> list[int]:
    hip = px[:, [LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"]]].mean(axis=1)
    dt = np.diff(ts)
    speed = np.linalg.norm(np.diff(hip, axis=0), axis=1) / torso / dt
    hit = (speed > cfg.max_pelvis_speed_torso_s) & (dt <= cfg.max_pair_interval_s)
    return [int(i) + 1 for i in np.flatnonzero(hit)]


def thrower_warnings(raw: RawPose, cfg: ThrowerConfig) -> list[QualityWarning]:
    """Doubts about whose body was measured."""
    sel = raw.thrower
    if sel is None or not sel.people:
        return []
    out = []
    best = sel.people[0]
    if sel.source != "single_person_tracker":
        seen_at = f"first seen {best.pelvis_first[0]:.0%} from the left edge"
        note = ("" if sel.source == "cropped_to_thrower" else
                "; tracking around them failed too, so the pose is unsmoothed and less precise")
        out.append(QualityWarning(
            code="thrower_selected", severity=Severity.WARNING, frame_range=best.frame_range,
            message=f"several people in view: measured the one whose arms move most ({seen_at}){note}. "
                    "Check it in annotated_video.mp4"))
    if best.arm_movement < cfg.min_arm_movement:
        out.append(QualityWarning(
            code="no_clear_throw_movement", severity=Severity.WARNING,
            message="the person measured hardly moves their arms; it may not be the thrower",
            value=best.arm_movement, threshold=cfg.min_arm_movement))
    elif len(sel.people) > 1:
        share = sel.people[1].arm_movement / best.arm_movement
        if share > cfg.max_rival_share:
            out.append(QualityWarning(
                code="uncertain_thrower", severity=Severity.WARNING,
                message="another person moves their arms almost as much; check who was measured in annotated_video.mp4",
                value=share, threshold=cfg.max_rival_share, frame_range=sel.people[1].frame_range))
    return out


def assess_pose_quality(report: QualityReport, raw: RawPose, cfg: PoseQualityConfig,
                        thrower: ThrowerConfig | None = None) -> QualityReport:
    """Return a copy of the video-level report extended with pose metrics and warnings."""
    seq = raw.image
    ts = np.asarray(seq.timestamps_s)
    det = np.asarray(seq.detected, dtype=bool)
    new = thrower_warnings(raw, thrower or ThrowerConfig())

    def warn(code: str, message: str, value: float | None = None, threshold: float | None = None,
             severity: Severity = Severity.WARNING, frames: tuple[int, int] | None = None) -> None:
        new.append(QualityWarning(code=code, severity=severity, message=message, value=value,
                                  threshold=threshold, frame_range=frames))

    def finish(metrics: dict[str, float]) -> QualityReport:
        out = report.model_copy(deep=True)
        out.stages_assessed = [*report.stages_assessed, "pose"]
        out.pose_metrics = metrics
        out.warnings = [*report.warnings, *new]
        return out

    if raw.frames_not_decoded:
        n = len(raw.frames_not_decoded)
        warn("frames_not_decoded", f"{n} timeline frames were not decoded", float(n))

    rate = float(det.mean()) if len(det) else 0.0
    metrics = {"detection_rate": rate, "n_frames": float(len(det)), "n_detected": float(det.sum())}
    if rate < cfg.critical_detection_rate:
        warn("low_detection_rate", f"person detected in only {rate:.0%} of frames", rate,
             cfg.critical_detection_rate, Severity.CRITICAL)
    elif rate < cfg.min_detection_rate:
        warn("low_detection_rate", f"person detected in {rate:.0%} of frames", rate, cfg.min_detection_rate)
    if not det.any():
        return finish(metrics)

    gaps = [(r, _gap_seconds(r, ts)) for r in _runs(~det)]
    metrics["longest_detection_gap_s"] = max((g for _, g in gaps), default=0.0)
    for run, g in gaps:
        if g > cfg.max_detection_gap_s:
            warn("detection_gap", f"no pose for {g * 1000:.0f} ms", g, cfg.max_detection_gap_s, frames=run)

    vis = np.full((len(det), len(seq.landmark_names)), np.nan)
    for f, row in enumerate(seq.visibility):
        if row is not None:
            vis[f] = [np.nan if v is None else v for v in row]
    for name in KEY_LANDMARKS:
        v = vis[det, LANDMARK_INDEX[name]]
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        frac = float((v < cfg.low_visibility).mean())
        metrics[f"low_visibility_fraction.{name}"] = frac
        if frac > cfg.max_low_visibility_fraction:
            warn("low_landmark_visibility", f"{name} poorly visible in {frac:.0%} of detected frames",
                 frac, cfg.max_low_visibility_fraction)

    px = image_px(seq)
    key = px[:, _KEY]
    size = np.array([seq.image_width, seq.image_height])
    outside = ((key < 0) | (key > size)).any(axis=(1, 2))  # NaN compares False
    metrics["out_of_frame_fraction"] = float(outside[det].mean())
    if metrics["out_of_frame_fraction"] > cfg.max_out_of_frame_fraction:
        idx = np.flatnonzero(outside)
        warn("body_out_of_frame",
             f"part of the body is outside the image in {metrics['out_of_frame_fraction']:.0%} of detected frames",
             metrics["out_of_frame_fraction"], cfg.max_out_of_frame_fraction, frames=(int(idx[0]), int(idx[-1])))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames
        height = float(np.nanmedian(np.nanmax(key[..., 1], axis=1) - np.nanmin(key[..., 1], axis=1)))
    if np.isfinite(height):
        metrics["median_body_height_px"] = height
        if height < cfg.min_body_height_px:
            warn("small_person", f"shoulder-to-ankle extent is {height:.0f} px; landmark precision may be poor",
                 height, cfg.min_body_height_px)

    torso = torso_length_px(px)
    if np.isfinite(torso) and torso > 0:
        metrics["torso_length_px"] = torso
        for code, label, frames in (
            ("suspected_left_right_swap", "left/right labels may have swapped", suspected_swaps(px, ts, torso, cfg)),
            ("suspected_tracking_jump", "pelvis moved implausibly fast (tracker jump, cut or camera pan)",
             suspected_jumps(px, ts, torso, cfg)),
        ):
            metrics[f"{code}_count"] = float(len(frames))
            if frames:
                shown = ", ".join(map(str, frames[:10])) + ("…" if len(frames) > 10 else "")
                warn(code, f"{label} at frame(s) {shown}", float(len(frames)), frames=(frames[0], frames[-1]))
    return finish(metrics)
