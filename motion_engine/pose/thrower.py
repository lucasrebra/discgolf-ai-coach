"""Pose of the thrower, also when other people are in view."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from typing import Optional

import numpy as np

from ..config import ThrowerConfig
from ..schemas.pose import RawPose, ThrowerSelection
from ..video_processing.video_loader import VideoReader
from .estimator import FramePose, PoseEstimator, build_raw_pose, run_pose_estimation
from .people import agreement, rank_people, region_of, summarize, uncrop

log = logging.getLogger(__name__)
MakeEstimator = Callable[[int], PoseEstimator]  # argument: how many people to look for


def estimate_thrower_pose(reader: VideoReader, make: MakeEstimator, cfg: ThrowerConfig, config_sha256: str) -> RawPose:
    """Track one person as usual and check, with a second detector, that it is the thrower.

    If it is not, the single-person tracker runs again on the image area around the thrower. The
    multi-person detector is only used directly as a last resort: its poses are not smoothed.
    """
    with make(1) as one:
        if cfg.max_people == 1:
            return run_pose_estimation(reader, one, config_sha256)
        single: dict[int, Optional[FramePose]] = {}
        everyone: dict[int, list[FramePose]] = {}
        with make(cfg.max_people) as several:
            for fr in reader:
                single[fr.index] = one.process(fr)
                everyone[fr.index] = several.process_people(fr)

        ts = np.asarray(reader.timeline.timestamps_s)
        width, height = reader.metadata.display_width, reader.metadata.display_height
        ranked = rank_people([everyone.get(i, []) for i in range(len(ts))], ts, width, height, cfg)
        people = summarize(ranked, width, height)

        def result(source: str, poses: dict[int, Optional[FramePose]], **extra) -> RawPose:
            return build_raw_pose(reader, one, config_sha256, poses,
                                  ThrowerSelection(source=source, people=people, **extra))

        if not ranked:
            return result("single_person_tracker", single)
        thrower = ranked[0][1]

        def on_thrower(poses: dict[int, Optional[FramePose]]) -> float:
            return agreement([poses.get(i) for i in range(len(ts))], thrower, width, height, cfg)

        share = on_thrower(single)
        if share >= cfg.min_agreement:
            return result("single_person_tracker", single, tracker_agreement=share)

        log.warning("the tracker was on the most active person in only %.0f%% of their frames; "
                    "tracking again around that person", share * 100)
        region = x0, y0, x1, y1 = region_of(thrower, width, height, cfg)
        cropped: dict[int, Optional[FramePose]] = {}
        with make(1) as again:
            for fr in reader:
                pose = again.process(replace(fr, image=fr.image[y0:y1, x0:x1].copy()))
                cropped[fr.index] = uncrop(pose, region, width, height) if pose else None
        share = on_thrower(cropped)
        if share >= cfg.min_agreement:
            return result("cropped_to_thrower", cropped, tracker_agreement=share, crop_px=region)

        own = {f: b.pose for f, b in zip(thrower.frames, thrower.bodies)}
        return result("multi_person_tracker", {i: own.get(i) for i in everyone}, tracker_agreement=1.0)
