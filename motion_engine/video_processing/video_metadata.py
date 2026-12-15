"""Probe video files: container metadata, rotation, and per-frame timestamps.

Timestamps come from the container's presentation timestamps (PTS) via
ffprobe, sorted into presentation order. This is correct for variable frame
rate (VFR) smartphone footage, where ``index / fps`` would drift. If ffprobe is
unavailable we fall back to OpenCV's per-frame position, then to nominal fps,
and record which source was used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..schemas.video import FrameRateStats, FrameTimeline, VideoMetadata

log = logging.getLogger(__name__)

DEVICE_TAG_KEYS = ("make", "model", "com.apple.quicktime.make", "com.apple.quicktime.model",
                   "com.android.manufacturer", "com.android.model", "encoder")


class VideoProbeError(RuntimeError):
    pass


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _parse_rate(rate: Optional[str]) -> Optional[float]:
    if not rate or rate in ("0/0", "N/A"):
        return None
    try:
        value = float(Fraction(rate))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _rotation_cw(stream: dict[str, Any]) -> int:
    """Clockwise display rotation in degrees, normalised to {0, 90, 180, 270}.

    ffprobe exposes the display matrix as ``side_data_list[].rotation`` (counter-
    clockwise positive) and older files as ``tags.rotate`` (clockwise positive).
    """
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            return int(round(-float(sd["rotation"]))) % 360
    rotate = (stream.get("tags") or {}).get("rotate")
    if rotate is not None:
        return int(round(float(rotate))) % 360
    return 0


def _run_ffprobe(args: list[str]) -> str:
    proc = subprocess.run(["ffprobe", "-v", "error", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise VideoProbeError(f"ffprobe failed: {proc.stderr.strip()}")
    return proc.stdout


def _ffprobe_packet_pts(path: Path) -> list[float]:
    """Presentation timestamps (s) of all non-discarded video packets, sorted."""
    out = _run_ffprobe([
        "-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time,flags",
        "-of", "json", str(path),
    ])
    pts: list[float] = []
    for pkt in json.loads(out).get("packets", []):
        if "D" in pkt.get("flags", ""):   # discarded by edit list: never presented
            continue
        t = pkt.get("pts_time", pkt.get("dts_time"))
        if t in (None, "N/A"):
            continue
        pts.append(float(t))
    pts.sort()
    return pts


def _opencv_timestamps(path: Path) -> list[float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    ts: list[float] = []
    try:
        while cap.grab():
            ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    return ts


def frame_rate_stats(timestamps: list[float], nominal_fps: Optional[float], vfr_cv_threshold: float) -> FrameRateStats:
    if len(timestamps) < 2:
        return FrameRateStats(nominal_fps=nominal_fps)
    dt = np.diff(np.asarray(timestamps, dtype=float))
    duration = timestamps[-1] - timestamps[0]
    cv = float(dt.std() / dt.mean()) if dt.mean() > 0 else None
    return FrameRateStats(
        nominal_fps=nominal_fps,
        average_fps=(len(timestamps) - 1) / duration if duration > 0 else None,
        min_interval_s=float(dt.min()),
        max_interval_s=float(dt.max()),
        median_interval_s=float(np.median(dt)),
        interval_cv=cv,
        is_variable=bool(cv is not None and cv > vfr_cv_threshold),
    )


def _dedupe_strictly_increasing(ts: list[float], warnings: list[str]) -> list[float]:
    out: list[float] = []
    dropped = 0
    for t in ts:
        if out and t <= out[-1]:
            dropped += 1
            continue
        out.append(t)
    if dropped:
        warnings.append(f"{dropped} duplicate/non-increasing timestamps dropped from timeline")
    return out


def probe_video(path: str | Path, vfr_cv_threshold: float = 0.05) -> tuple[VideoMetadata, FrameTimeline]:
    """Read metadata and the per-frame timeline without decoding pixels (ffprobe path)."""
    path = Path(path)
    if not path.is_file():
        raise VideoProbeError(f"video not found: {path}")
    warnings: list[str] = []

    if shutil.which("ffprobe"):
        info = json.loads(_run_ffprobe([
            "-print_format", "json", "-show_format", "-show_streams", "-select_streams", "v:0", str(path),
        ]))
        streams = info.get("streams") or []
        if not streams:
            raise VideoProbeError(f"no video stream in {path}")
        st, fmt = streams[0], info.get("format", {})
        raw_pts = _ffprobe_packet_pts(path)
        source = "ffprobe_packets"
        if len(raw_pts) < 2:
            warnings.append("ffprobe returned <2 packet timestamps; falling back to OpenCV positions")
            raw_pts, source = _opencv_timestamps(path), "opencv_pos_msec"
        coded_w, coded_h = int(st["width"]), int(st["height"])
        rotation = _rotation_cw(st)
        nominal = _parse_rate(st.get("r_frame_rate")) or _parse_rate(st.get("avg_frame_rate"))
        tags = {**(fmt.get("tags") or {}), **(st.get("tags") or {})}
        meta_kwargs: dict[str, Any] = dict(
            container=fmt.get("format_name"),
            codec=st.get("codec_name"),
            pixel_format=st.get("pix_fmt"),
            bit_rate=int(fmt["bit_rate"]) if fmt.get("bit_rate", "N/A") != "N/A" else None,
            creation_time=tags.get("creation_time"),
            device_tags={k: str(v) for k, v in tags.items() if k.lower() in DEVICE_TAG_KEYS},
            probe_backend="ffprobe",
        )
    else:
        import cv2

        warnings.append("ffprobe not found; rotation metadata and VFR timing may be unreliable")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise VideoProbeError(f"OpenCV cannot open {path}")
        coded_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        coded_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nominal = cap.get(cv2.CAP_PROP_FPS) or None
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
        cap.release()
        raw_pts, source = _opencv_timestamps(path), "opencv_pos_msec"
        meta_kwargs = dict(probe_backend="opencv")

    if len(raw_pts) < 2 and nominal:
        n = len(raw_pts) or 1
        raw_pts = [i / nominal for i in range(n)]
        source = "nominal_fps"
        warnings.append("timeline synthesised from nominal fps; timing is approximate")
    if not raw_pts:
        raise VideoProbeError(f"no frames found in {path}")

    raw_pts = _dedupe_strictly_increasing(raw_pts, warnings)
    start = raw_pts[0]
    timeline = FrameTimeline(
        timestamps_s=[round(t - start, 9) for t in raw_pts], source=source, start_offset_s=start
    )
    fr = frame_rate_stats(timeline.timestamps_s, nominal, vfr_cv_threshold)
    # Duration covers the last frame's display interval too.
    last_dt = fr.median_interval_s or (1.0 / nominal if nominal else 0.0)
    swap = rotation in (90, 270)

    meta = VideoMetadata(
        path=str(path.resolve()),
        file_name=path.name,
        file_size_bytes=path.stat().st_size,
        sha256=file_sha256(path),
        coded_width=coded_w,
        coded_height=coded_h,
        rotation_deg=rotation,
        display_width=coded_h if swap else coded_w,
        display_height=coded_w if swap else coded_h,
        frame_count=timeline.n_frames,
        duration_s=timeline.timestamps_s[-1] + last_dt,
        frame_rate=fr,
        probe_warnings=warnings,
        **meta_kwargs,
    )
    for w in warnings:
        log.warning("%s: %s", path.name, w)
    return meta, timeline
