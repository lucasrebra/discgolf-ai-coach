# CLAUDE.md: Disc Golf AI Coach / Motion Understanding Engine

## What this is
Sprint 1: a CPU-only engine that turns a smartphone video of a disc golf **backhand** throw
into a structured, interpretable Motion Signature (pose → features → phases/events).
The engine (`motion_engine/`, `app.py`) measures movement. It must **never** judge technique or hardcode an ideal backhand.

## Coach (branch `entrenador` only, experimental)
Approved by the user on 2026-12-15 as a separate part. `coach/` reads engine outputs and comments on them in Spanish.
- The engine never imports `coach` (there is a test). Coaching thresholds live only in `coach/rules.yaml`.
- What to aim for must come from a source that was actually read and is linked. Numbers are ours: say so.
- No advice unless it holds over the whole uncertainty window. "No lo sé" is a normal answer.
- No comments on elbow, wrist, grip, disc angle or pull path: not visible or not measured well enough.
- Look at the frames behind every new kind of advice before showing it to the user. Two wrong comments were found that way.
- Do not merge into `main` unless the user asks.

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
- `datasets/raw/` (gitignored) has 20 clips (24-30 real FPS); see its SOURCES.md. Eleven were used for tuning. The
  other nine are held out: do not tune on them without adding them to `configs/evaluation.yaml`.
- Held-out test of segmenter 0.2.0 (`outputs/revision_ia_prueba/`): AI labels made before running the engine.
  Release found on 8 of 10, 7 within 67 ms. Not human labels, so not validation.
- The thrower is chosen by arm movement (`pose/people.py`, `pose/thrower.py`). Only one clip (`teeoff_rh`) needed
  the switch, so its thresholds are barely tested. Two active people in view is untested on real video.
- `handedness_doubtful` (`segmentation/handedness.py`) compares the sequence score of both hands. It only warns, never
  changes the hand. On held-out clips: 5 of 9 wrong hands caught, 1 false alarm. Do not tune it on `librarians_rh_b`.
  Still needed: own throws at 60+ FPS, static camera, true side view, standstill.
- Arm features around release are unreliable: some arm swaps and wrong elbows survive cleaning,
  not all of them flagged. In 2D the follow-through can be faster than the pull, so peak wrist
  speed is not a release cue.
- No human annotations exist yet, so there are no valid error figures. Never write annotations for the
  user or invent labels. A video used for tuning must be added to `configs/evaluation.yaml`.
- Segmenter 0.2.0 fixed the late release and plant on the tuning clips only. Open: `alamosa_rh_b` has no release
  candidate, `safari_rh_b` plant is 0.23 s late (wrong pose), and a clip that starts mid-pull can still yield a
  second arm stretch as release.
- The original acceptance criteria are not in the repo. The Stage 6 review used the rules above.
- `outputs/revision_ia*/` hold labels made by an AI at the user's request, after seeing the predictions.
  They are orientation only: never report them as validation or copy them to `outputs/<throw>/`.
- Repeated frames are reported (`repeated_frames`) but not removed: derivatives on such clips are distorted.
- `outputs/<clip>/` holds results of segmenter 0.1.0, `outputs/v0.2/<clip>/` those of 0.2.0. `verify` no longer
  reproduces the old ones, because the rules changed.
- Segmentation is unvalidated and its confidences are uncalibrated. Hip and shoulder onsets are
  late 2D proxies: do not use their order or spacing.
- Pose-quality, cleaning and segmentation thresholds are untuned; they were set while looking at few clips.
- `global_body_scaled` assumes a static camera. Camera motion is neither measured nor detected.
- Quality FPS check uses average FPS. Add minimum local FPS for VFR clips.
- Blur threshold (50 at 640 px width) is an untuned placeholder.
