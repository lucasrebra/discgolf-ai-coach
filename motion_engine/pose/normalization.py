"""Torso-scaled coordinates with the throw direction along +x (ARCHITECTURE.md section 5)."""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from ..config import ProcessingConfig
from ..schemas.common import Handedness, ThrowType
from ..schemas.pose import LANDMARK_INDEX, LANDMARK_NAMES, NormalizedPose
from .processing import PoseTrack, pelvis, to_rows
from .temporal_filtering import derivative

Direction = Literal["image_left", "image_right", "unknown"]


def estimate_direction(track: PoseTrack, throwing_side: str, cfg: ProcessingConfig) -> tuple[Direction, Optional[float]]:
    """Side on which the throwing-side foot leads around peak wrist speed (backhand geometry).

    Only the stance is used, not the wrist direction: the follow-through can be
    faster than the pull and goes the other way. Later frames are ignored because
    the rear foot then steps past the front one.
    """
    n = cfg.normalization
    other = "left" if throwing_side == "right" else "right"
    xy = track.px[..., :2] / track.torso_px
    wrist = LANDMARK_INDEX[f"{throwing_side}_wrist"]
    speed = np.linalg.norm(derivative(track.ts, (xy - pelvis(xy))[:, wrist], track.breaks[:, wrist]), axis=1)
    if not np.isfinite(speed).any():
        return "unknown", None
    near = np.abs(track.ts - track.ts[np.nanargmax(speed)]) <= n.direction_window_s / 2
    sep = xy[:, LANDMARK_INDEX[f"{throwing_side}_ankle"], 0] - xy[:, LANDMARK_INDEX[f"{other}_ankle"], 0]
    votes = sep[near & (np.abs(np.nan_to_num(sep)) >= n.min_stance_width)]
    if not votes.size:
        return "unknown", None
    right = float((votes > 0).mean())
    agreement = max(right, 1 - right)
    if agreement < n.min_direction_agreement:
        return "unknown", agreement
    return ("image_right" if right > 0.5 else "image_left"), agreement


def normalize(track: PoseTrack, handedness: Handedness, throw_type: ThrowType, sha256: str, cfg: ProcessingConfig,
              direction: Optional[Direction] = None) -> tuple[NormalizedPose, np.ndarray]:
    """Return the artifact and the body-relative array [F, L, 2]."""
    side = handedness.value
    source, agreement = "user", None
    if direction is None:
        direction, source = "unknown", "none"
        if side != "unknown" and throw_type == ThrowType.BACKHAND:
            direction, agreement = estimate_direction(track, side, cfg)
            source = "estimated_from_stance"
    sign = np.array([-1.0 if direction == "image_left" else 1.0, 1.0])
    xy = track.px[..., :2] / track.torso_px * sign
    origin = pelvis(xy)
    ok = np.flatnonzero(np.isfinite(origin).all(axis=(1, 2)))
    if not ok.size:
        raise ValueError("pelvis is never available")
    body = xy - origin
    return NormalizedPose(
        source_video_sha256=sha256, config_sha256=cfg.sha256(), torso_length_px=track.torso_px,
        throw_direction=direction, throw_direction_source=source, throw_direction_agreement=agreement,
        mirrored=None if direction == "unknown" else direction == "image_left",
        throwing_side=side, reference_frame=int(ok[0]), landmark_names=list(LANDMARK_NAMES),
        timestamps_s=track.ts.tolist(), global_body_scaled=to_rows(xy - origin[ok[0]]), body_relative=to_rows(body),
    ), body
