# CLAUDE.md: Disc Golf AI Coach / Motion Understanding Engine

## What this is
Sprint 1: a CPU-only engine that turns a smartphone video of a disc golf **backhand** throw
into a structured, interpretable Motion Signature (pose → features → phases/events).
It measures movement. It must **never** judge technique or hardcode an ideal backhand.

## Environment
- Jetson (aarch64), Ubuntu 22.04, Python 3.10, venv at `.venv/`. Run things with `.venv/bin/python`.
- Install with `PIP_CONFIG_FILE=/dev/null`. The user's pip.conf points to an unreachable
  NVIDIA index. Do not edit the user's pip config.
- mediapipe requires `opencv-contrib-python`. Never install `opencv-python(-headless)` alongside it.
- Models live in `models/` (gitignored): `scripts/download_models.sh`.
- Tests: `.venv/bin/python -m pytest -q`. They generate synthetic videos with ffmpeg.

## Non-negotiable rules
- No paid APIs, no cloud, no GPU requirement, no custom NN training in Sprint 1.
- Never fabricate measurements or benchmark numbers. Report only what was run.
- Time = `FrameTimeline.timestamps_s` (container PTS). Never compute time as `index / fps`.
  Derivatives use actual `dt`.
- Missing = `None`/`null`, never 0. Interpolation is flagged. Long gaps are not filled.
- Never overwrite raw pose or predictions (`motion_engine/io.py::PROTECTED_FILES`). The annotation
  tool writes only `manual_annotations.json`.
- Label every quantity `observed` / `estimated` / `proxy`. MediaPipe world coords are
  *estimated, unvalidated*. 2D rotation measures are *proxies*. Release is always *estimated*.
- Thresholds are in seconds, body lengths, or degrees, or are adaptive. Never in raw frames.
- Phases and events are different types. Phases may overlap or be absent.
- Synthetic tests validate math and mechanics only, never biomechanical accuracy.

## Conventions
- Pydantic v2 schemas in `motion_engine/schemas/` (`StrictModel`, `extra="forbid"`).
  Bump `SCHEMA_VERSION` on schema changes (minor = additive).
- Config: `configs/default.yaml` ↔ `motion_engine/config.py`. Bump `config_version` when
  defaults change. Every output stores the config and its SHA-256.
- Type hints everywhere. Small pure functions. Log warnings via `logging` and also record
  them in the relevant report.
- Keep the layout of ARCHITECTURE.md §3. Create a package only when its stage is implemented.
- Update DEVELOPMENT_LOG.md after each stage (what was built, decisions, limitations, bugs, benchmarks).

## Sprint 1 stages
- [x] Stage 1: foundation (env, schemas, config, video ingestion, video-level quality, `ingest` CLI)
- [x] Stage 2: pose (PoseEstimator ABC, MediaPipe VIDEO mode, raw_pose.json, skeleton overlay,
      pose-quality checks, benchmark command)
- [x] Stage 3: cleaning, filtering (none / moving average / Savitzky–Golay / One Euro; zero-phase; gap
      flags), normalization (§5), features, plots
- [x] Stage 4: candidate events → constraint resolution → phases; confidence; timeline plot
- [x] Stage 5: Motion Signature, Streamlit annotation, evaluation metrics, reproducibility check
- [x] Stage 6: `analyze` end to end, docs, acceptance-criteria review

## Pending / known gaps
- `datasets/raw/` (gitignored) has 3 development clips and 7 new clips (24-30 FPS); see its SOURCES.md.
  The new ones are held out: never tune on them without moving them to `configs/evaluation.yaml`.
  Still needed: own throws at 60+ FPS, static camera, true side view, standstill.
- Arm features around release are unreliable: some arm swaps and wrong elbows survive cleaning,
  not all of them flagged. In 2D the follow-through can be faster than the pull, so peak wrist
  speed is not a release cue.
- No human annotations exist yet, so there are no valid error figures. Never write annotations for the
  user or invent labels. A video used for tuning must be added to `configs/evaluation.yaml`.
- The release estimate was about 0.4 s late on 2 of 7 new clips (`mtpleasant_rh_rear`, `safari_rh_a`),
  with the true release outside its window. Likely first task of the next sprint.
- The original acceptance criteria are not in the repo. The Stage 6 review used the rules above.
- `outputs/revision_ia/` holds labels made by an AI at the user's request, after seeing the predictions.
  They are orientation only: never report them as validation or copy them to `outputs/<throw>/`.
- Videos with repeated frames (e.g. 15 FPS stored as 30) are not detected; the `alamosa_*` clips have this.
- Plant foot contact was 0.13-0.5 s late on 5 of 6 new clips (AI labels).
- Segmentation is unvalidated and its confidences are uncalibrated. Hip and shoulder onsets are
  late 2D proxies: do not use their order or spacing.
- Pose-quality, cleaning and segmentation thresholds are untuned; they were set while looking at 3 clips.
- `global_body_scaled` assumes a static camera. Camera motion is neither measured nor detected.
- Quality FPS check uses average FPS. Add minimum local FPS for VFR clips.
- Blur threshold (50 at 640 px width) is an untuned placeholder.
