"""Synthetic video fixtures with exactly known timing.

Videos are generated once per session with ffmpeg so no binary fixtures live
in the repository. Their content is a test pattern, not a person: they test
ingestion mechanics only.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def video_dir(tmp_path_factory) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    d = tmp_path_factory.mktemp("videos")

    # 2 s at 30 FPS, H.264 with B-frames (decode order != presentation order).
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30:duration=2",
            "-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p",
            "-video_track_timescale", "600", str(d / "cfr30.mp4"))

    # Variable frame rate: 30 frames at 30 FPS (0..0.9667 s), then 60 frames at 60 FPS.
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x480:rate=30:duration=3",
            "-frames:v", "90",
            # 1/600 timebase end to end (filter, encoder, muxer) so 1/30 and 1/60 s are exact;
            # round() because setpts truncates.
            "-vf", "settb=1/600,setpts='round(if(lt(N,30),N/30,1+(N-30)/60)/TB)'",
            "-vsync", "passthrough", "-enc_time_base", "1/600",
            "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p",
            "-video_track_timescale", "600", str(d / "vfr.mp4"))

    # Same as cfr30 but flagged as rotated 90 deg clockwise (portrait phone video).
    _ffmpeg("-i", str(d / "cfr30.mp4"), "-c", "copy", "-metadata:s:v:0", "rotate=90",
            str(d / "rot90.mp4"))

    # 15 FPS low-res clip to trigger quality warnings.
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "lowfps.mp4"))

    # 15 real images per second stored as 30 FPS: every frame twice.
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x480:rate=15:duration=2", "-vf", "fps=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(d / "repeated.mp4"))
    return d
