# Disc Golf AI Coach: Motion Understanding Engine

Turns a smartphone video of a disc golf backhand throw into a structured,
interpretable description of the movement: pose, biomechanical time series, and
motion phases and events with explicit uncertainty. It runs locally on CPU with
open-source components only.

> **Status: Sprint 1, complete.** One command turns a video into a Motion Signature; manual
> annotation and evaluation tools are included. Accuracy on new videos has not been
> measured yet (see Limitations). See `CLAUDE.md` for progress.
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

### `analyze`: everything in one command

```bash
python app.py analyze --video datasets/raw/example.mp4 --output outputs/throw_0001 \
    --handedness right --camera-view side
```

Runs `ingest`, `pose`, `features`, `segment` and `signature`. The output directory must be new or
empty. Look at `segmented_video.mp4` and `plots/timeline.png` first, then `motion_signature.json`.
Always give `--handedness`: without it the throwing arm is unknown. If the throw direction cannot be
estimated, add `--throw-direction left|right` (the side of the image the disc flies to).

Exit code: 0 = done, 1 = done but no events could be estimated, 2 = stopped with an error.

The sections below describe each step, for running or repeating it on its own.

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
| `quality_report.json` | warnings with severity (`info` / `warning` / `critical`; includes repeated frames), blur statistics |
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

### `features`: cleaned pose, time series, plots

```bash
python app.py features --output outputs/throw_0001   # add --throw-direction left|right if needed
```

| File | Contents |
|---|---|
| `plots/features.png` | film strip and main series. Grey bands = low confidence, filled or missing |
| `filtered_video.mp4` | overlay of the cleaned skeleton |
| `features.csv` | one row per frame: each feature and its validity |
| `features.json` | the same series with units, kind (observed / estimated / proxy) and caveats |
| `filtered_pose.json` | cleaned and smoothed landmarks, validity flags and the list of corrections |
| `normalized_pose.json` | torso-scaled coordinates, throw direction towards +x |
| `features_config.yaml` | the configuration used by this step |

These files are derived and are replaced when the command runs again. Lengths are in torso
lengths, not metres. Handedness must be given at `ingest` to get `throwing_*` series.

### `segment`: events and phases

```bash
python app.py segment --output outputs/throw_0001    # --tag NAME keeps an earlier prediction
```

| File | Contents |
|---|---|
| `plots/timeline.png` | key frames, phases, events with their plausible interval, wrist signals |
| `segmented_video.mp4` | skeleton with the current phase(s); `?` = low confidence |
| `predicted_events.json`, `predicted_phases.json` | status, time, window, confidence, method, candidates. Never overwritten |

Needs the handedness given at `ingest`. Events that are not in the clip are reported as `missing`.
Confidence ranks results. It is not a probability. Release is always an estimate, since the disc is not tracked.

### `benchmark`: pose latency

```bash
python app.py benchmark --video datasets/raw/example.mp4 --output outputs/benchmark.json
```

### `signature`: everything about one throw in one file

```bash
python app.py signature --output outputs/throw_0001
```

Writes `motion_signature.json`: context, video, events, phases, time between events, values at
key events, all series, quality and processing details. Missing values stay `null`.

### `annotate`: label throws by hand

```bash
python app.py annotate          # opens http://127.0.0.1:8501, reachable from this machine only
```

The page is in Spanish. Choose a throw, type a nickname, step through the frames and press **Aquí**
(here) on each event. Hover over the question marks for definitions. Mark what is not in the clip as
**No sale** (absent), and guesses as **Dudoso** (unsure). Then press **Marcar como completo**. Labels go to `manual_annotations.json`.
Label *before* looking at the predictions, the timeline plot or the segmented video.

### `evaluate`: how wrong are the predictions?

```bash
python app.py evaluate --report outputs/evaluation.json
```

Compares predictions with complete annotations. Videos used to design the rules
(`configs/evaluation.yaml`) are reported separately, because results on them prove nothing.

To see labels and predictions side by side, with frames and a timeline per throw:

```bash
python scripts/review_report.py --labels outputs        # writes outputs/informe.html (in Spanish)
```

### `verify`: can the results be reproduced?

```bash
python app.py verify --output outputs/throw_0001
```

## Recording recommendations

- **60 FPS or higher.** At 30 FPS, release-phase timing has about ±17 ms resolution, and the
  arm moves far between frames.
- Static camera (tripod), whole body visible for the entire throw including run-up and follow-through.
- **Side view** (perpendicular to the throwing line) or **oblique** (30–60°). Other views are out of scope.
- Good light (short exposure reduces motion blur). A single person in frame.

## Coach (experimental)

```bash
python -m coach outputs/throw_a outputs/throw_b --output outputs/entrenador.html
```

Writes a page in Spanish with up to four comments per analysed throw, the frames they are based on and links to the
coaching guides used. It says nothing when the measurement is not clear. Nobody has checked that the advice is right.
Throws must be analysed with this version, and `--camera-view side` is needed for the comment on shoulders.

## Limitations (current)

- **Check the estimated release against the video.** On ten clips not used to design the rules it was within
  0.1 s of the label on eight and not found on two. An AI made those labels; there are no human labels yet.
- **Other people in view.** The engine measures the person whose arms move most. It warns when it had to
  switch to them or when two people move alike, but it does not recognise a throw: check `annotated_video.mp4`.
- **A wrong `--handedness` gives wrong or missing events and is only sometimes noticed.** The warning
  `handedness_doubtful` caught about half of the wrong hands in tests, and can be wrong itself. No warning does not mean the hand is right.
- Keep recording after the release. A clip that ends right after it may give no events.
- If the clip starts in the middle of the pull, a second arm stretch after the release can still be
  mistaken for the release.
- Repeated frames (for example 15 FPS stored as 30) are reported but not removed, so speeds on such clips are distorted.
- Only backhand throws. Other throws are not detected as such and give meaningless results.
- Raw pose is unreliable around release: on the development clips, wrists are misplaced and
  left/right labels swap. Cleaning repairs or flags many of these frames, not all.
- Angles are 2D projections. An elbow angle near 0° usually means the forearm points at the
  camera or the tracker is wrong, not a fully bent arm.
- The blur indicator is scene-dependent and its threshold is not yet tuned.
- One throw per video is assumed.

## Troubleshooting

- **Many `Sparsity tensors may not yet be fully supported` lines.** MediaPipe prints them while loading
  the model. They do not stop the analysis.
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
