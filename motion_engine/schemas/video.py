"""Video container/stream metadata and per-frame timing."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, model_validator

from .common import StrictModel


class FrameTimeline(StrictModel):
    """Presentation timestamps (seconds, relative to the first frame) for every frame.

    The timeline is the single source of temporal truth for the whole pipeline.
    Frame indices are positions in this list; never derive time as index / fps.
    """

    timestamps_s: list[float]
    source: Literal["ffprobe_packets", "opencv_pos_msec", "nominal_fps"]
    start_offset_s: float = 0.0  # original PTS of first frame (subtracted out)

    @model_validator(mode="after")
    def _monotonic(self) -> "FrameTimeline":
        ts = self.timestamps_s
        if any(b <= a for a, b in zip(ts, ts[1:])):
            raise ValueError("frame timestamps must be strictly increasing")
        return self

    @property
    def n_frames(self) -> int:
        return len(self.timestamps_s)


class FrameRateStats(StrictModel):
    nominal_fps: Optional[float] = Field(None, description="r_frame_rate from the container")
    average_fps: Optional[float] = Field(None, description="(n-1)/duration from actual timestamps")
    min_interval_s: Optional[float] = None
    max_interval_s: Optional[float] = None
    median_interval_s: Optional[float] = None
    interval_cv: Optional[float] = Field(None, description="coefficient of variation of frame intervals")
    is_variable: bool = False


class VideoMetadata(StrictModel):
    path: str
    file_name: str
    file_size_bytes: int
    sha256: str = Field(description="content hash; identifies the source without copying it")
    container: Optional[str] = None
    codec: Optional[str] = None
    pixel_format: Optional[str] = None
    coded_width: int
    coded_height: int
    rotation_deg: int = Field(0, description="display rotation from container metadata (clockwise)")
    display_width: int = Field(description="frame width after applying rotation; what the pipeline sees")
    display_height: int
    frame_count: int
    duration_s: float
    frame_rate: FrameRateStats
    bit_rate: Optional[int] = None
    creation_time: Optional[str] = None
    device_tags: dict[str, str] = Field(default_factory=dict, description="make/model/etc. if present")
    probe_backend: Literal["ffprobe", "opencv"]
    probe_warnings: list[str] = Field(default_factory=list)
