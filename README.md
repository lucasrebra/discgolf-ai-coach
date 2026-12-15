# Disc Golf AI Coach: Motion Understanding Engine

Turns a smartphone video of a disc golf backhand throw into a structured,
interpretable description of the movement: pose, biomechanical time series, and
motion phases and events with explicit uncertainty. It runs locally on CPU with
open-source components only.

> **Status: Sprint 1, Stage 2 of 6.** Video ingestion, recording-quality checks, raw pose
> estimation and the skeleton overlay work. Features, segmentation, annotation and evaluation
> are not implemented yet. See `CLAUDE.md` for progress.
>
> The engine measures movement; it does **not** judge technique. Nothing it outputs
> has been validated against ground-truth biomechanics.

## Installation (Linux)

Requirements: Python ≥ 3.10, `ffmpeg`/`ffprobe` (`sudo apt install ffmpeg`).

```bash
cd discgolf-ai-coach
scripts/setup_env.sh          # creates .venv, installs pinned deps, downloads pose models
# or, for the exact verified transitive set:
scripts/setup_env.sh --lock
source .venv/bin/activate
```

Verified on NVIDIA Jetson (aarch64, Ubuntu 22.04, Python 3.10). x86_64 Linux is expected to
work with the same pins but has not been tested yet.

## Usage

### `ingest`: metadata, timestamps, recording quality

```bash
python app.py ingest \
    --video datasets/raw/example.mp4 \
    --output outputs/throw_0001 \
    --handedness right --camera-view side --approach x_step \
    --player-id P001 --session-id S2026-12-15
```

Writes to the output directory:

| File | Contents |
|---|---|
| `metadata.json` | throw context (IDs, handedness, view, provenance), video metadata (resolution, rotation, codec, FPS stats, sha256), environment, config hash |
| `frame_timeline.json` | per-frame presentation timestamps (s); the time base for everything downstream |
| `quality_report.json` | warnings with severity (`info` / `warning` / `critical`), blur statistics |
| `processing_config.yaml` | the exact configuration used |

The source video is referenced by path and SHA-256, not copied.

All metadata options: `python app.py ingest --help`. Omitted metadata is stored as `unknown`.

### `pose`: raw landmarks, pose quality, skeleton overlay

```bash
python app.py pose --output outputs/throw_0001      # a directory written by ingest
```

Uses the configuration recorded at ingest and adds:

| File | Contents |
|---|---|
| `raw_pose.json` | 33 landmarks per frame (image and estimated world coordinates, visibility, presence). `null` = not detected. Never overwritten: to re-run, ingest into a new directory |
| `quality_report.json` | extended with detection gaps, poorly visible landmarks, framing, person size, suspected left/right swaps and tracking jumps |
| `annotated_video.mp4` | skeleton overlay: person's left = blue, right = orange, thin grey = poorly visible |

Choose the model (`lite`, `full`, `heavy`) with `pose.model` in a YAML file passed to `ingest --config`.

### `benchmark`: pose latency

```bash
python app.py benchmark --video datasets/raw/example.mp4 --output outputs/benchmark.json
```

### Planned commands
`analyze` (full pipeline), `annotate` (Streamlit correction tool), `evaluate`
(metrics against manual annotations). These arrive in Stages 5–6.

## Recording recommendations

- **60 FPS or higher.** At 30 FPS, release-phase timing has about ±17 ms resolution, and the
  arm moves far between frames.
- Static camera (tripod), whole body visible for the entire throw including run-up and follow-through.
- **Side view** (perpendicular to the throwing line) or **oblique** (30–60°). Other views are out of scope.
- Good light (short exposure reduces motion blur). A single person in frame.

## Limitations (current)

- Raw pose is unreliable around release: on the development clips, wrists are misplaced and
  left/right labels swap. The quality report flags only some of these frames.
- The blur indicator is scene-dependent and its threshold is not yet tuned.
- One throw per video is assumed.

## Troubleshooting

- **`pip install` hangs with retries to `pypi.ngc.nvidia.com`.** Your pip config adds an
  unreachable index. Use `PIP_CONFIG_FILE=/dev/null pip install ...` (the setup script does this).
- **`cv2` import errors or a wrong OpenCV version.** Only `opencv-contrib-python` may be installed.
  Run `pip uninstall opencv-python opencv-python-headless` and then reinstall `opencv-contrib-python`.
- **"timeline synthesised from nominal fps" or "ffprobe not found".** Install ffmpeg. Timing for
  variable-frame-rate phone videos is unreliable without it.

## Tests

```bash
python -m pytest -q
```

Tests use synthetic ffmpeg-generated videos. They verify mechanics such as timestamps,
rotation and schemas, not biomechanical accuracy.

## Documentation

- `ARCHITECTURE.md`: modules, data flow, coordinate systems, schemas, segmentation strategy, risks.
- `CLAUDE.md`: project rules and stage checklist.
- `DEVELOPMENT_LOG.md`: decisions, experiments, bugs, benchmarks.
