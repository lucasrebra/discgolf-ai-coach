"""Skeleton overlay video for visually checking the raw pose track."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..pose.pose_quality import image_px
from ..schemas.pose import LANDMARK_INDEX, PoseSequence
from ..schemas.video import FrameTimeline, VideoMetadata
from ..video_processing.video_loader import VideoReader

# BGR. Blue/orange stay distinguishable under common colour-vision deficiencies.
LEFT, RIGHT, CENTRE, LOW = (255, 160, 40), (0, 130, 255), (235, 235, 235), (130, 130, 130)
MAX_OUTPUT_FPS = 240.0


def _edges() -> list[tuple[int, int, tuple[int, int, int]]]:
    out = [(LANDMARK_INDEX["left_shoulder"], LANDMARK_INDEX["right_shoulder"], CENTRE),
           (LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"], CENTRE)]
    chain = [("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "index"), ("shoulder", "hip"),
             ("hip", "knee"), ("knee", "ankle"), ("ankle", "heel"), ("heel", "foot_index")]
    for side, colour in (("left", LEFT), ("right", RIGHT)):
        out += [(LANDMARK_INDEX[f"{side}_{a}"], LANDMARK_INDEX[f"{side}_{b}"], colour) for a, b in chain]
    return out


EDGES = _edges()


def draw_skeleton(image: np.ndarray, points: np.ndarray, visibility: np.ndarray,
                  low_visibility: float = 0.5) -> None:
    """Draw in place. Segments with a poorly visible end are thin and grey."""
    thick = max(2, round(min(image.shape[:2]) / 240))
    limit = 4 * max(image.shape[:2])
    ok = np.isfinite(points).all(axis=1) & (np.abs(np.nan_to_num(points)) < limit).all(axis=1)
    pts = np.where(ok[:, None], points, 0).round().astype(int)
    good = np.nan_to_num(visibility, nan=0.0) >= low_visibility
    for a, b, colour in EDGES:
        if ok[a] and ok[b]:
            strong = good[a] and good[b]
            cv2.line(image, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                     colour if strong else LOW, thick if strong else 1, cv2.LINE_AA)
    for name, colour in (("left_wrist", LEFT), ("right_wrist", RIGHT)):
        i = LANDMARK_INDEX[name]
        if ok[i]:
            cv2.circle(image, tuple(map(int, pts[i])), 2 * thick, colour if good[i] else LOW, -1, cv2.LINE_AA)


def output_schedule(timeline: FrameTimeline, meta: VideoMetadata) -> tuple[float, list[int]]:
    """Constant output rate plus how many times to repeat each source frame.

    For VFR sources the rate follows the shortest interval and frames are held,
    so playback time matches the source timestamps.
    """
    fr = meta.frame_rate
    fps = fr.average_fps or fr.nominal_fps or 30.0
    if fr.is_variable and fr.min_interval_s:
        fps = min(1 / fr.min_interval_s, MAX_OUTPUT_FPS)
    repeats, slot = [], 0
    ts = timeline.timestamps_s
    for nxt in ts[1:]:
        end = max(slot + 1, round(nxt * fps))
        repeats.append(end - slot)
        slot = end
    return fps, repeats + [1] * bool(ts)


def _text(image: np.ndarray, text: str, line: int = 0) -> None:
    scale = min(image.shape[:2]) / 900
    org = (round(20 * scale), round((45 + 48 * line) * scale))
    for colour, t in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.2 * scale, colour,
                    max(1, round(t * scale)), cv2.LINE_AA)


def write_overlay_video(reader: VideoReader, seq: PoseSequence, path: Path, low_visibility: float = 0.5,
                        captions: Optional[list[str]] = None) -> None:
    """Re-decode the source and write an H.264 overlay (needs ffmpeg). ``captions``: one per frame."""
    px = image_px(seq)
    fps, repeats = output_schedule(reader.timeline, reader.metadata)
    w, h = reader.metadata.display_width, reader.metadata.display_height
    tmp = path.with_name(f".{path.stem}.tmp.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{fps:.6f}", "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in reader:
                img = fr.image.copy()
                vis = seq.visibility[fr.index]
                if seq.detected[fr.index]:
                    v = np.array([np.nan if x is None else x for x in vis or [None] * px.shape[1]], dtype=float)
                    draw_skeleton(img, px[fr.index], v, low_visibility)
                label = f"frame {fr.index}  t={fr.timestamp_s:.3f}s"
                _text(img, label if seq.detected[fr.index] else label + "  NO POSE")
                if captions and captions[fr.index]:
                    _text(img, captions[fr.index], line=1)
                for _ in range(repeats[fr.index]):
                    proc.stdin.write(img.tobytes())
        finally:
            proc.stdin.close()
            code = proc.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed with exit code {code} while writing {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
