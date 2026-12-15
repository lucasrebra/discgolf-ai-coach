from __future__ import annotations

import numpy as np
import pytest

from motion_engine.config import load_config
from motion_engine.schemas import Severity
from motion_engine.video_processing import VideoReader, assess_video_quality, measure_blur, measure_repeated_frames, probe_video


def test_cfr_metadata_and_timestamps(video_dir):
    meta, tl = probe_video(video_dir / "cfr30.mp4")
    assert meta.probe_backend == "ffprobe"
    assert tl.source == "ffprobe_packets"
    assert (meta.coded_width, meta.coded_height) == (640, 480)
    assert (meta.display_width, meta.display_height) == (640, 480)
    assert meta.rotation_deg == 0
    assert meta.frame_count == 60
    assert tl.timestamps_s[0] == 0.0
    # B-frames: packets arrive out of order; sorted PTS must give exact 1/30 s steps.
    np.testing.assert_allclose(tl.timestamps_s, np.arange(60) / 30, atol=1e-6)
    assert meta.frame_rate.average_fps == pytest.approx(30.0, rel=1e-6)
    assert not meta.frame_rate.is_variable
    assert meta.duration_s == pytest.approx(2.0, abs=1e-6)
    assert len(meta.sha256) == 64


def test_vfr_timestamps_preserved(video_dir):
    meta, tl = probe_video(video_dir / "vfr.mp4")
    expected = [i / 30 for i in range(30)] + [1 + i / 60 for i in range(60)]
    assert tl.n_frames == 90
    np.testing.assert_allclose(tl.timestamps_s, expected, atol=1e-6)
    assert meta.frame_rate.is_variable
    assert meta.frame_rate.min_interval_s == pytest.approx(1 / 60, abs=1e-6)
    assert meta.frame_rate.max_interval_s == pytest.approx(1 / 30, abs=1e-6)
    # index/fps would be wrong here: frame 60 is at 1.5 s, not 60/avg_fps.
    assert tl.timestamps_s[60] == pytest.approx(1.5, abs=1e-6)


def test_reader_attaches_timeline_timestamps(video_dir):
    meta, tl = probe_video(video_dir / "vfr.mp4")
    reader = VideoReader(video_dir / "vfr.mp4", meta, tl)
    frames = list(reader)
    assert [f.index for f in frames] == list(range(90))
    assert [f.timestamp_s for f in frames] == tl.timestamps_s
    assert frames[0].image.shape == (480, 640, 3)
    assert reader.report.decoded_frames == 90
    assert reader.report.warnings == []


def test_reader_range_and_step(video_dir):
    reader = VideoReader(video_dir / "cfr30.mp4")
    got = [(f.index, f.timestamp_s) for f in reader.frames(start=10, stop=20, step=3)]
    assert [i for i, _ in got] == [10, 13, 16, 19]
    assert got[1][1] == pytest.approx(13 / 30, abs=1e-6)


def test_rotation_metadata_parsed(video_dir):
    # Note: ffmpeg 4.4's legacy `rotate=90` muxer tag writes a display matrix that
    # means 270 deg clockwise; ffprobe and OpenCV both report it that way.
    meta, _ = probe_video(video_dir / "rot90.mp4")
    assert meta.rotation_deg in (90, 270)
    assert (meta.coded_width, meta.coded_height) == (640, 480)
    assert (meta.display_width, meta.display_height) == (480, 640)
    frame = next(iter(VideoReader(video_dir / "rot90.mp4", meta, _)))
    assert frame.image.shape[:2] == (640, 480)  # upright portrait


@pytest.mark.parametrize("backend", [True, False], ids=["backend_rotation", "manual_rotation"])
def test_rotated_pixels_match_parsed_rotation(video_dir, backend):
    """Both rotation paths must yield the unrotated frame rotated by the parsed angle."""
    import cv2
    from motion_engine.video_processing.video_loader import _ROTATE

    plain = next(iter(VideoReader(video_dir / "cfr30.mp4"))).image
    reader = VideoReader(video_dir / "rot90.mp4", allow_backend_rotation=backend)
    rotated = next(iter(reader)).image
    ref = cv2.rotate(plain, _ROTATE[reader.metadata.rotation_deg])
    assert np.abs(rotated.astype(int) - ref.astype(int)).mean() < 1.0
    assert reader.report.manual_rotation_applied is (not backend)


def test_early_exit_does_not_warn(video_dir):
    reader = VideoReader(video_dir / "cfr30.mp4")
    next(iter(reader))
    assert reader.report.warnings == []


def test_missing_file_raises(tmp_path):
    from motion_engine.video_processing import VideoProbeError

    with pytest.raises(VideoProbeError):
        probe_video(tmp_path / "nope.mp4")


def test_quality_good_video_has_no_critical(video_dir):
    cfg = load_config().quality
    meta, tl = probe_video(video_dir / "cfr30.mp4")
    blur = measure_blur(VideoReader(video_dir / "cfr30.mp4", meta, tl), cfg)
    assert blur.n_sampled == cfg.blur.n_samples
    rep = assess_video_quality(meta, cfg, blur)
    codes = {w.code for w in rep.warnings}
    assert "below_recommended_frame_rate" in codes  # 30 < 60 FPS
    assert rep.worst_severity == Severity.WARNING


def test_quality_low_fps_low_res_flagged(video_dir):
    cfg = load_config().quality
    meta, _ = probe_video(video_dir / "lowfps.mp4")
    rep = assess_video_quality(meta, cfg)
    codes = {w.code for w in rep.warnings}
    assert {"low_frame_rate", "low_resolution"} <= codes
    assert rep.worst_severity == Severity.CRITICAL


def test_repeated_frames_are_reported_as_lower_real_frame_rate(video_dir):
    cfg = load_config().quality
    found = {}
    for name in ("cfr30", "repeated", "vfr"):
        path = video_dir / f"{name}.mp4"
        meta, tl = probe_video(path)
        share = measure_repeated_frames(VideoReader(path, meta, tl), cfg)
        found[name] = share, {w.code for w in assess_video_quality(meta, cfg, repeated=share).warnings}
    assert found["repeated"][0] == pytest.approx(0.5, abs=0.05)  # 15 FPS stored as 30
    assert {"repeated_frames", "low_frame_rate"} <= found["repeated"][1]
    assert found["cfr30"][0] < 0.05 and "repeated_frames" not in found["cfr30"][1] | found["vfr"][1]


def test_still_scene_is_not_repeated_frames():
    from motion_engine.video_processing.quality_assessment import repeated_share

    cfg, t = load_config().quality, np.arange(61) / 30
    still = np.where(np.arange(60) % 2, 0.02, 0.5)
    assert repeated_share(still, t, cfg) == 0 and repeated_share(np.empty(0), t[:1], cfg) == 0
    assert repeated_share(still * 10, t, cfg) == 0.5


def test_vfr_flagged_as_info(video_dir):
    meta, _ = probe_video(video_dir / "vfr.mp4")
    rep = assess_video_quality(meta, load_config().quality)
    vfr = [w for w in rep.warnings if w.code == "variable_frame_rate"]
    assert vfr and vfr[0].severity == Severity.INFO


def test_sharpness_detects_blur():
    from motion_engine.video_processing import sharpness
    import cv2

    rng = np.random.default_rng(0)
    img = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(img, (31, 31), 10)
    assert sharpness(img, 640) > 10 * sharpness(blurred, 640)
    # Resolution normalisation: the same content at 2x size gives a similar value.
    big = cv2.resize(blurred, (1280, 960), interpolation=cv2.INTER_CUBIC)
    assert sharpness(big, 640) == pytest.approx(sharpness(blurred, 640), rel=0.5)
