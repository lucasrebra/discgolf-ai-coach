"""Sequential frame access with timestamps attached to every frame.

Frames are delivered upright (display orientation). Each frame carries the
timestamp from the probed timeline, so downstream code never needs fps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from ..schemas.video import FrameTimeline, VideoMetadata
from .video_metadata import probe_video

log = logging.getLogger(__name__)

_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


@dataclass(frozen=True)
class VideoFrame:
    index: int
    timestamp_s: float
    image: np.ndarray  # BGR, display orientation


@dataclass
class DecodeReport:
    """Filled in after a full pass; compares decoded frames with the probed timeline."""

    decoded_frames: int = 0
    timeline_frames: int = 0
    manual_rotation_applied: bool = False
    warnings: list[str] = field(default_factory=list)


class VideoReader:
    def __init__(
        self,
        path: str | Path,
        metadata: Optional[VideoMetadata] = None,
        timeline: Optional[FrameTimeline] = None,
        frame_count_tolerance: int = 2,
        allow_backend_rotation: bool = True,
    ) -> None:
        self.allow_backend_rotation = allow_backend_rotation
        self.path = Path(path)
        if metadata is None or timeline is None:
            metadata, timeline = probe_video(self.path)
        self.metadata = metadata
        self.timeline = timeline
        self.frame_count_tolerance = frame_count_tolerance
        self.report = DecodeReport(timeline_frames=timeline.n_frames)

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open {self.path}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1 if self.allow_backend_rotation else 0)
        self._backend_rotates = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO))
        return cap

    def _upright(self, img: np.ndarray) -> np.ndarray:
        """Apply container rotation ourselves only if the backend did not."""
        rot = self.metadata.rotation_deg
        if rot == 0 or self._backend_rotates:
            out = img
        else:
            self.report.manual_rotation_applied = True
            out = cv2.rotate(img, _ROTATE[rot])
        if out.shape[:2] != (self.metadata.display_height, self.metadata.display_width):
            raise RuntimeError(
                f"frame shape {out.shape[:2]} != expected display "
                f"{(self.metadata.display_height, self.metadata.display_width)} (rotation {rot})"
            )
        return out

    def frames(self, start: int = 0, stop: Optional[int] = None, step: int = 1) -> Iterator[VideoFrame]:
        """Yield frames [start, stop) every ``step`` frames, decoding sequentially."""
        ts = self.timeline.timestamps_s
        cap = self._open()
        idx = -1
        completed = False  # False if the consumer abandons the generator early
        try:
            while True:
                if not cap.grab():
                    completed = True
                    break
                idx += 1
                if stop is not None and idx >= stop:
                    completed = True
                    break
                if idx < start or (idx - start) % step:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    self.report.warnings.append(f"frame {idx}: decode failed")
                    continue
                if idx >= len(ts):
                    # More decoded frames than PTS entries: stop rather than invent times.
                    self.report.warnings.append(
                        f"decoder produced frames beyond timeline ({len(ts)} entries); extra frames ignored"
                    )
                    completed = True
                    break
                yield VideoFrame(idx, ts[idx], self._upright(img))
        finally:
            cap.release()
            if not completed:
                return
            self.report.decoded_frames = idx + 1
            full_pass = start == 0 and stop is None
            diff = abs(self.report.decoded_frames - self.report.timeline_frames)
            if full_pass and diff > self.frame_count_tolerance:
                msg = (f"decoded {self.report.decoded_frames} frames but timeline has "
                       f"{self.report.timeline_frames}; timestamps may be misaligned")
                self.report.warnings.append(msg)
                log.warning("%s: %s", self.path.name, msg)

    def __iter__(self) -> Iterator[VideoFrame]:
        return self.frames()

    def sample_indices(self, n: int) -> list[int]:
        """Evenly spaced frame indices across the whole video."""
        total = self.timeline.n_frames
        if n >= total:
            return list(range(total))
        return sorted({int(round(i)) for i in np.linspace(0, total - 1, n)})
