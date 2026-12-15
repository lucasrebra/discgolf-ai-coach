"""Recording quality checks.

Stage 1 implements the checks that need only the video: frame rate, timing
regularity, resolution, duration and a motion-blur indicator. Pose-dependent
checks (body visibility, missing landmarks, framing, limb occlusion, detection
confidence) live in ``motion_engine.pose.pose_quality`` and extend the same report.

Thresholds are configurable and are heuristics, not validated cut-offs.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import QualityConfig
from ..schemas.common import Severity
from ..schemas.quality import BlurStats, QualityReport, QualityWarning
from ..schemas.video import VideoMetadata
from .video_loader import VideoReader


def sharpness(image_bgr: np.ndarray, analysis_width: int) -> float:
    """Variance of the Laplacian on a grey image resized to ``analysis_width``.

    Resizing makes values comparable across resolutions. Low values suggest blur
    *or* a low-texture scene; this is an indicator only.
    """
    h, w = image_bgr.shape[:2]
    scale = analysis_width / w
    small = cv2.resize(image_bgr, (analysis_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def measure_blur(reader: VideoReader, cfg: QualityConfig) -> BlurStats:
    wanted = set(reader.sample_indices(cfg.blur.n_samples))
    idx, vals = [], []
    stop = max(wanted) + 1 if wanted else 0
    for fr in reader.frames(stop=stop):
        if fr.index in wanted:
            idx.append(fr.index)
            vals.append(sharpness(fr.image, cfg.blur.analysis_width))
    arr = np.asarray(vals) if vals else np.asarray([np.nan])
    return BlurStats(
        analysis_width=cfg.blur.analysis_width,
        n_sampled=len(vals),
        median=float(np.nanmedian(arr)),
        p10=float(np.nanpercentile(arr, 10)),
        min=float(np.nanmin(arr)),
        sampled_frame_indices=idx,
        values=vals,
    )


def repeated_share(changes: np.ndarray, timestamps_s: np.ndarray, cfg: QualityConfig) -> float:
    """Share of frames that add nothing to the previous one.

    ``changes[i]`` is the mean absolute grey difference between frames i and i + 1. Compression
    leaves small differences between copies, so each change is compared with the largest one
    nearby. A still scene has no large change nearby and is not counted.
    """
    if not len(changes):
        return 0.0
    t = np.asarray(timestamps_s)[1:]
    repeated = 0
    for ti, change in zip(t, changes):
        near = changes[np.abs(t - ti) <= cfg.repeated_frame_window_s + 1e-9]
        repeated += bool(near.max() >= cfg.min_visible_change and change < cfg.repeated_frame_ratio * near.max())
    return repeated / len(changes)


def measure_repeated_frames(reader: VideoReader, cfg: QualityConfig) -> float:
    """Decode the whole clip and return its ``repeated_share``."""
    changes, ts = [], []
    previous: np.ndarray | None = None
    for fr in reader.frames():
        grey = cv2.cvtColor(cv2.resize(fr.image, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if previous is not None:
            changes.append(float(cv2.absdiff(grey, previous).mean()))
        previous = grey
        ts.append(fr.timestamp_s)
    return repeated_share(np.asarray(changes), np.asarray(ts), cfg)


def assess_video_quality(meta: VideoMetadata, cfg: QualityConfig, blur: BlurStats | None = None,
                         repeated: float | None = None) -> QualityReport:
    """``repeated`` is the result of ``measure_repeated_frames``; None = not measured."""
    w: list[QualityWarning] = []
    fps = meta.frame_rate.average_fps or meta.frame_rate.nominal_fps

    if fps is not None and repeated is not None and repeated > cfg.max_repeated_share:
        stored, fps = fps, fps * (1 - repeated)  # the checks below are about real images per second
        w.append(QualityWarning(code="repeated_frames", severity=Severity.WARNING, value=repeated,
                                threshold=cfg.max_repeated_share,
                                message=(f"{repeated:.0%} of frames repeat the previous one: about {fps:.0f} real images "
                                         f"per second, not {stored:.0f}. Speeds are distorted and timing is coarser")))

    if fps is None:
        w.append(QualityWarning(code="unknown_frame_rate", severity=Severity.CRITICAL,
                                message="frame rate could not be determined"))
    elif fps < cfg.min_fps_critical:
        w.append(QualityWarning(code="low_frame_rate", severity=Severity.CRITICAL, value=fps,
                                threshold=cfg.min_fps_critical,
                                message=f"{fps:.1f} FPS is too low to resolve arm motion near release"))
    elif fps < cfg.min_fps_recommended - 1.0:  # tolerate 59.94
        w.append(QualityWarning(code="below_recommended_frame_rate", severity=Severity.WARNING, value=fps,
                                threshold=cfg.min_fps_recommended,
                                message=(f"{fps:.1f} FPS: release-phase timing will have roughly "
                                         f"±{500 / fps:.0f} ms resolution; record at 60+ FPS if possible")))

    fr = meta.frame_rate
    if fr.is_variable:
        w.append(QualityWarning(code="variable_frame_rate", severity=Severity.INFO, value=fr.interval_cv,
                                message="variable frame rate detected; per-frame timestamps are used"))
    if fr.max_interval_s and fr.median_interval_s and fr.max_interval_s > 2.5 * fr.median_interval_s:
        w.append(QualityWarning(code="dropped_frames", severity=Severity.WARNING, value=fr.max_interval_s,
                                message=(f"largest frame gap {fr.max_interval_s * 1000:.0f} ms vs median "
                                         f"{fr.median_interval_s * 1000:.0f} ms; possible dropped frames")))

    short_side = min(meta.display_width, meta.display_height)
    if short_side < cfg.min_short_side_px:
        w.append(QualityWarning(code="low_resolution", severity=Severity.WARNING, value=short_side,
                                threshold=cfg.min_short_side_px,
                                message=f"short side {short_side}px may reduce landmark precision"))

    if meta.duration_s < cfg.min_duration_s:
        w.append(QualityWarning(code="too_short", severity=Severity.CRITICAL, value=meta.duration_s,
                                threshold=cfg.min_duration_s, message="video too short to contain a full throw"))
    elif meta.duration_s > cfg.max_duration_s:
        w.append(QualityWarning(code="too_long", severity=Severity.WARNING, value=meta.duration_s,
                                threshold=cfg.max_duration_s,
                                message="long video; Sprint 1 assumes a single throw per video"))

    if blur is not None and blur.n_sampled and blur.p10 < cfg.blur.low_sharpness_threshold:
        w.append(QualityWarning(code="possible_motion_blur", severity=Severity.WARNING, value=blur.p10,
                                threshold=cfg.blur.low_sharpness_threshold,
                                message=("low sharpness in ≥10% of sampled frames (blur or low-texture "
                                         "scene); consider faster shutter / more light")))

    for pw in meta.probe_warnings:
        w.append(QualityWarning(code="probe_warning", severity=Severity.INFO, message=pw))

    return QualityReport(stages_assessed=["video"], blur=blur, warnings=w)
