"""Recompute a throw from its source video and compare with the stored artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .io import read_json
from .pipeline import features_from_pose
from .pose import MediaPipeEstimator, estimate_thrower_pose
from .pose.processing import to_array
from .schemas import (
    FeatureSet, FrameTimeline, NormalizedPose, PredictedEvents, PredictedPhases, RawPose, ThrowContext, VideoMetadata,
)
from .segmentation import HeuristicSegmenter
from .segmentation.handedness import check_handedness
from .video_processing import VideoReader, probe_video


def _max_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference; inf if the missing samples or the shapes differ."""
    if a.shape != b.shape or (np.isnan(a) != np.isnan(b)).any():
        return float("inf")
    d = np.abs(a - b)
    return float(np.nanmax(d)) if np.isfinite(d).any() else 0.0


def _values(series: list) -> dict[str, np.ndarray]:
    return {s.spec.name: np.array([np.nan if v is None else v for v in s.values], float) for s in series}


def verify_throw(out: Path) -> dict[str, Any]:
    """Every stage is recomputed from the recomputed input, starting at the video file."""
    info = read_json(out / "metadata.json")
    context = ThrowContext.model_validate(info["context"])
    recorded = VideoMetadata.model_validate(info["video"])
    stored_raw = RawPose.model_validate(read_json(out / "raw_pose.json"))
    result: dict[str, Any] = {}

    meta, timeline = probe_video(recorded.path)
    result["video_unchanged"] = meta.sha256 == recorded.sha256 == stored_raw.source_video_sha256
    if not result["video_unchanged"]:
        return result
    stored_timeline = FrameTimeline.model_validate(read_json(out / "frame_timeline.json"))
    result["timestamps_identical"] = timeline == stored_timeline

    pose_cfg = load_config(out / "processing_config.yaml")
    with MediaPipeEstimator(pose_cfg.pose) as est:
        result["same_pose_model"] = (est.model_sha256, est.version) == (stored_raw.model_sha256, stored_raw.image.estimator_version)
    raw = estimate_thrower_pose(VideoReader(recorded.path, recorded, stored_timeline),
                                lambda n: MediaPipeEstimator(pose_cfg.pose, max_people=n),
                                pose_cfg.pose.thrower, stored_raw.config_sha256)
    result["same_person_selected"] = raw.thrower == stored_raw.thrower
    n = len(raw.image.landmark_names)
    result["raw_pose_max_difference"] = _max_difference(to_array(raw.image.coords, n, 3), to_array(stored_raw.image.coords, n, 3))

    if (out / "features.json").is_file():
        cfg = load_config(out / "features_config.yaml")
        stored = FeatureSet.model_validate(read_json(out / "features.json"))
        result["features_config_unchanged"] = cfg.sha256() == stored.config_sha256
        norm = NormalizedPose.model_validate(read_json(out / "normalized_pose.json"))
        direction = norm.throw_direction if norm.throw_direction_source == "user" else None
        try:
            series = features_from_pose(raw, context, cfg, direction)[2]
        except ValueError:  # the recomputed pose is unusable although the stored one was not
            result["features_recomputable"] = False
            return result
        a, b = _values(series), _values(stored.series)
        result["features_max_difference"] = (
            {k: _max_difference(a[k], b[k]) for k in a} if a.keys() == b.keys() else {"series_names": float("inf")})

        if (out / "predicted_events.json").is_file():
            events = PredictedEvents.model_validate(read_json(out / "predicted_events.json"))
            phases = PredictedPhases.model_validate(read_json(out / "predicted_phases.json"))
            segmenter = HeuristicSegmenter(cfg.segmentation)
            again = segmenter.segment(FeatureSet(source_video_sha256=raw.source_video_sha256,
                                                 config_sha256=cfg.sha256(), series=series), context)
            result["handedness_check_identical"] = (
                events.handedness_check == check_handedness(raw, context, again, cfg, direction))
            result["same_segmenter"] = (segmenter.name, segmenter.version) == (events.segmenter, events.segmenter_version)
            # Compared in JSON form: tuples and lists are the same thing once stored.
            result["events_identical"] = ([e.model_dump(mode="json") for e in again.events]
                                          == [e.model_dump(mode="json") for e in events.events])
            result["phases_identical"] = ([p.model_dump(mode="json") for p in again.phases]
                                          == [p.model_dump(mode="json") for p in phases.phases])
    return result


def is_reproducible(result: dict[str, Any]) -> bool:
    """True only if every flag holds and every difference is exactly zero."""
    def good(v: Any) -> bool:
        if isinstance(v, dict):
            return all(good(x) for x in v.values())
        return v if isinstance(v, bool) else v == 0
    return all(good(v) for v in result.values())
