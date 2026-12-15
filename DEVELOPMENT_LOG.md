# Development Log

## 2026-12-15: Stage 1: Foundation

### Environment assessment
- Hardware: NVIDIA Jetson (L4T R36.3 / JetPack 6), aarch64, 6 CPU cores, 7.4 GB RAM (~3 GB free at the time).
- OS: Ubuntu 22.04.5, glibc 2.35, system Python 3.10.12, ffmpeg/ffprobe 4.4.2.
- `mediapipe==1.4.0` ships a `manylinux_2_28_aarch64` wheel; installs and runs on CPU (XNNPACK).
- mediapipe depends on `opencv-contrib-python` (5.1.0.95). Installing `opencv-python-headless`
  as well caused two packages to own `cv2`. Resolved by using contrib only.
- User-level pip config includes the unreachable `pypi.ngc.nvidia.com`, which caused long retry
  stalls. The project scripts set `PIP_CONFIG_FILE=/dev/null`. The user's config is unchanged.
- Pose Landmarker models (lite/full/heavy, float16, "latest") downloaded; SHA-256 recorded in
  `scripts/download_models.sh`.

### Smoke benchmark (NOT a pose benchmark)
20 calls of `detect_for_video` on a **blank 1280×720 image** (no person, so only the detector
path runs, without landmark tracking): lite 38.4 ms, full 43.3 ms, heavy 49.1 ms per call.
These numbers only show that inference runs on this CPU. Real per-frame latency with a
person in frame is measured in Stage 2.

### Implemented
- Repository skeleton, `requirements.txt` (direct pins) + `requirements.lock` (full freeze),
  `scripts/setup_env.sh`, `scripts/download_models.sh`, `.gitignore`.
- Pydantic schemas (draft 0.1.0) for video, provenance, quality, pose, features, segmentation,
  annotation, motion signature.
- Typed, layered, hashed config (`configs/default.yaml`).
- Video ingestion: ffprobe metadata + per-frame PTS timeline (sorted, discarded packets
  excluded), rotation from the display matrix, VFR statistics, OpenCV fallback, upright
  frame reader with timestamps and decode-count verification.
- Video-level quality checks: frame rate (critical < 24, warn < 60), VFR (info),
  dropped-frame gaps, resolution, duration, variance-of-Laplacian blur indicator at a fixed 640 px width.
- CLI: `app.py ingest`.
- 26 tests (schemas, config, ingestion on synthetic CFR / VFR / rotated / low-FPS videos). All pass.

### Decisions
- **PTS from ffprobe packets** rather than decoding-time `CAP_PROP_POS_MSEC`: no decode needed,
  correct with B-frames and VFR. Decoded count is cross-checked against it.
- **Rotation**: parse the display matrix (`side_data_list[].rotation`, CCW+) before the legacy
  `rotate` tag. Let OpenCV auto-rotate when it reports support, otherwise rotate manually.
  Both paths are pixel-tested.
- **Pose stored column-wise with `null`** for missing values, to keep files compact and make
  absence unambiguous.

### Bugs found while testing
- The test generator's early exit (`next(iter(reader))`) falsely triggered the
  "decoded N frames but timeline has M" warning. Fixed: only report after a completed pass.
- Fixture issues (not pipeline bugs): the VFR test video was quantised by the 1/30 filter,
  encoder timebases, and `setpts` truncation. Fixed with an end-to-end 1/600 timebase
  and `round()`. ffmpeg 4.4's legacy `-metadata rotate=90` writes a display matrix
  meaning 270° clockwise. ffprobe, OpenCV, and our parser all agree, so the test now
  checks pixels against the parsed angle.

### Limitations
- Blur metric is scene-dependent; the threshold is a placeholder until tuned on real footage.
- FPS quality check uses average FPS; a VFR clip that dips locally is not yet flagged.
- No real throw videos are available yet. Everything so far is validated on synthetic test patterns only.

### Next (Stage 2)
`PoseEstimator` ABC, MediaPipe VIDEO-mode estimator streaming frames with PTS (ms, strictly
increasing), `raw_pose.json`, pose-based quality checks, skeleton overlay video, `benchmark` command.

## 2026-12-15: Stage 2: Pose

### Implemented
- `PoseEstimator` ABC and `MediaPipeEstimator` (CPU, VIDEO mode, one person). Stored times are
  the exact container PTS; only the tracker receives rounded, strictly increasing milliseconds.
- `RawPose` schema (image + world sequences, video/model/config hashes). `SCHEMA_VERSION` and
  `config_version` are now 0.2.0.
- Pose-quality checks, skeleton overlay video, CLI commands `pose` and `benchmark`.
- 14 new tests (40 in total, all pass).

### Decisions
- `pose` runs on an ingested directory with the config recorded there, so each throw has one config.
  It refuses to run if the schema, config or source video changed.
- `write_json` refuses to replace an existing file in `PROTECTED_FILES`. `ingest` refuses a
  directory that already has `raw_pose.json`.
- Undecoded timeline frames are stored as undetected and listed in `frames_not_decoded`.
- Overlay of VFR sources uses a constant rate and holds frames, so playback time is preserved.

### Development clips
Three public 30 FPS backhand clips in `datasets/raw/` (gitignored, rights in its SOURCES.md):
`delaveaga_rh_xstep` (1280x720, panning camera), `gaithersburg_lh` and `gaithersburg_rh_rear` (640x480).
Handedness was labelled by eye. Outputs of the earlier 0.1.0 ingest were regenerated.

### Benchmark (Jetson, 15W power mode, CPU, 3 passes, first frame of each pass excluded)
Other processes were running (load average about 2.7), so treat these as indicative.

| Clip | Model | Median ms | p95 ms | FPS incl. decode | Detected |
|---|---|---|---|---|---|
| delaveaga_rh_xstep | lite | 47.4 | 66.7 | 18.6 | 98% |
| | full | 73.5 | 95.2 | 12.7 | 98% |
| | heavy | 233.0 | 257.9 | 4.5 | 90% |
| gaithersburg_lh | lite | 51.2 | 66.9 | 18.1 | 99% |
| | full | 74.6 | 94.5 | 12.9 | 100% |
| | heavy | 232.4 | 261.5 | 4.2 | 100% |

Detection rate is not accuracy. Accuracy was not measured.

### Visual inspection of the overlay (full model, selected frames, by eye)
- The skeleton follows the body through most of the run-up and reach-back.
- Around release it fails in all three clips: misplaced throwing wrist, wrong limbs, label swaps.
- `delaveaga_rh_xstep`: labels are swapped at frame 34 and correct from 35; they flip
  again around 55-58. The check flagged 35, 55 and 56 but missed the swap at 58.
- `gaithersburg_rh_rear`: the left arm and leg are wrong at frame 10, and nothing flagged it.

### Limitations
- Thresholds are placeholders. Camera pan can trigger `suspected_tracking_jump`.
- No accuracy ground truth, no 60 FPS clip, no true side view yet.

### Next (Stage 3)
Handle swaps and outliers explicitly (flagged, raw untouched), then filtering, normalization, features and plots.
