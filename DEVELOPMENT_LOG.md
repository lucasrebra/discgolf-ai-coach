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

## 2026-12-15: Stage 3: Cleaning, filtering, normalization, features, plots

### Implemented
- Cleaning: left/right relabelling (arms and legs separately), single-frame spikes, implausible steps.
- Zero-phase filters on real timestamps: none, moving average, Savitzky-Golay (default), One Euro.
- Normalization with a fixed torso scale, throw direction estimate and mirroring.
- Feature series with validity and confidence, `features` command, overview plot, filtered overlay.
- `SCHEMA_VERSION` and `config_version` 0.3.0. 21 new tests (61 in total, all pass).

### Decisions
- Relabelling uses a shortest path over the whole clip. Frame-to-frame comparison confuses a fast
  real turn (`gaithersburg_lh`, frames 19-20) with a swap.
- `features` has its own config and may be re-run, because its outputs are derived. `raw_pose.json`
  was checked to be byte-identical before and after.
- After an implausible wrist step both arms are low confidence for 0.3 s.
- A first direction estimate used the widest stances of the whole clip and failed on two clips,
  because the rear foot steps past after the throw. It now looks only around peak wrist speed.

### Results on the development clips (checked by eye, no ground truth)
- `delaveaga_rh_xstep`: arm swap at 33-34 and leg swaps at 55 and 58-61 repaired. The wrist jump
  at 53-54 is flagged. The arms are still exchanged around 56-59, inside the flagged interval.
- `gaithersburg_lh`: wrist spike at 23 removed. The real turn is kept.
- `gaithersburg_rh_rear`: leg spike at 10 removed.
- Estimated direction is image-left in all three, which agrees with the videos.

### Limitations
- Thresholds were set while looking at these same three clips, so this is not a validation.
- `gaithersburg_lh` shows an elbow angle near 0 degrees at 0.70 s that is not flagged.
- In 2D the highest wrist speed can fall in the follow-through (`gaithersburg_lh`), not the pull.
- Savitzky-Golay lowers speed peaks, and 30 FPS undersamples them. Do not quote peak values.
- Camera pan is removed only from pelvis-relative features.

### Next (Stage 4)
Candidate events, ordering constraints, phases, confidence, timeline plot.

## 2026-12-15: Stage 4: Events and phases

### Implemented
- `Segmenter` ABC and `HeuristicSegmenter` 0.1.0, with 11 events and 9 phases, always all reported.
- New features `foot_lead_forward` and `body_activity`. `segment` command, timeline plot, captioned video.
- `SCHEMA_VERSION` and `config_version` 0.4.0. 13 new tests (74 in total, all pass).

### Decisions
- See ARCHITECTURE section 7 for how the implementation differs from the original design.
- Predictions are protected. `--tag` writes another run next to the first.

### Release compared with the frames (by eye, disc leaving the hand)

| Clip | By eye (between frames) | Estimated | Window |
|---|---|---|---|
| delaveaga_rh_xstep | 1.74-1.77 s | 1.77 s | 1.72-1.82 |
| gaithersburg_lh | 0.63-0.67 s | 0.63 s | 0.58-0.72 |
| gaithersburg_rh_rear | 0.40-0.43 s | 0.37 s | 0.32-0.42 |

This is not a validation: the rules were designed on these clips, and the labelling was not blind.
Other events were not compared with labels.

### Limitations
- Confidences are uncalibrated. Thresholds are untuned.
- Max follow-through in `delaveaga_rh_xstep` is computed on the wrong arm (low confidence).
- Max reach-back in `gaithersburg_lh` is hidden behind the body (low confidence).
- Hip and shoulder onsets are late, because rotation near the throw line is invisible in 2D.
- One throw per clip is assumed, and a clip without a throw can only fail if nothing looks like one.

### Next (Stage 5)
Motion Signature, Streamlit annotation, evaluation metrics, reproducibility check.

## 2026-12-15: Stage 5: Signature, annotation, evaluation, reproducibility

### Implemented
- `signature`, `annotate`, `evaluate` and `verify` commands. `SCHEMA_VERSION` 0.5.0 (additive).
- The processing config is unchanged, so existing features and predictions stay valid.
- 11 new tests (85 in total). The annotation tool is tested through Streamlit's AppTest and was
  also checked in Chromium on a temporary copy of two throws.

### Decisions
- Blind labelling by default, separate reporting of development videos, counts next to every error.
- Hip-to-shoulder timing is left out of the signature, because both onsets are unreliable proxies.
- The annotation server listens on 127.0.0.1 only, with usage statistics off.

### Results
- `verify` on the three development clips: raw pose, features, events and phases identical
  (difference 0.0) on this Jetson. Other machines were not tested.
- No evaluation results: there are no manual annotations yet.

### Bugs found while testing
- `verify` crashed when the recomputed pose contained no person. It now reports a failure.

### Limitations
- `gaithersburg_rh_rear` gives an elbow angle of 0.66 degrees at the power pocket, flagged valid.
  That is not anatomically possible. It is a projection or tracking error.
- One annotator per throw, so agreement between annotators cannot be measured.

### Next (Stage 6)
`analyze` end to end, documentation, acceptance review.

## 2026-12-15: Stage 6: `analyze`, new clips, review

### Implemented
- `analyze` runs ingest, pose, features, segment and signature, and ends with the quality warnings.
  It needs a new or empty directory, stops with the failing step named, and keeps earlier results.
- A failed segmentation does not stop it: the signature is still written, without events (exit code 1).
- 3 new tests (88 in total). One checks that `analyze` gives the same results as the single steps.

### New clips
Seven backhand clips from public videos, not used for any rule or threshold. No 60 FPS clip with a
usable open licence was found. A right-handed forehand, a tournament video filmed from behind and
several videos without usable throws were rejected.

Release compared with the frames, by eye and after seeing the predictions. This is a first check,
**not a validation**, and no annotations were written.

| Clip | Disc leaves the hand (s) | Estimated (s) | Window (s) | Difference |
|---|---|---|---|---|
| crockett_rh | 1.47-1.50 | 1.50 | 1.45-1.55 | within 0.03 |
| safari_rh_b | 0.27-0.30 | 0.33 | 0.25-0.38 | 0.03-0.07 late |
| alamosa_rh_c | 3.30-3.34 | 3.24 | 3.15-3.35 | 0.07-0.10 early |
| alamosa_rh_a | 2.64-2.67 | 2.57 | 2.52-2.62 | 0.07-0.10 early, outside window |
| mtpleasant_rh_rear | 2.00-2.04 | 2.46 | 2.36-2.57 | 0.42-0.46 late, outside window |
| safari_rh_a | 0.33-0.37 | 0.77 | 0.68-0.82 | 0.40-0.43 late, outside window |
| alamosa_rh_b | visible in the clip | none | - | no candidate found |

- The three clips where the thrower faces the camera were within 0.1 s. The four filmed from the
  thrower's back include both large errors and the failure. This is a hypothesis from seven clips;
  the back-view development clip `gaithersburg_lh` did work.
- Rules were deliberately not changed, so these clips remain usable as a test.
- `safari_rh_a` needed `--throw-direction right`; the automatic estimate returned unknown.
- `analyze` took 8 to 20 s per clip of 1.2 to 4.6 s on this Jetson (sum of the step times, one run each).
- `verify` reproduced all seven clips exactly.

### Review against the project rules
The original acceptance criteria are not stored in the repo, so this uses the rules in CLAUDE.md.

| Rule | Result | Evidence |
|---|---|---|
| CPU only, no cloud or paid service | met | CPU delegate; no network code in the engine |
| Time from container timestamps | met | tests with variable frame rate; code search |
| Missing is null, gaps flagged | met | schema and feature tests |
| Raw pose and predictions never overwritten | met | `PROTECTED_FILES` tests; `analyze` refuses non-empty directories |
| Observed, estimated and proxy labels | met | required by the schemas |
| No judgement of technique | met | code search found none |
| Config and its hash stored | met | every derived file |
| Reproducible | met on this machine | 10 of 10 clips identical |
| Phases and events estimated from a real video | partly | 9 of 10 clips segmented, two with large release errors |
| Known accuracy | **not met** | no manual annotations yet |

### Next
Annotate the new clips, then add own throws at 60+ FPS. After that, work on the release estimate.

### Added after the review
- The annotation page is in Spanish. Files, schema names and the command line stay in English.

## 2026-12-15: AI review of the seven new clips

At the user's request, an AI (Claude) labelled the seven clips from still frames. The labels are in
`outputs/revision_ia/`, separate from any human annotation. The AI had already seen the predictions.
**These figures are orientation, not validation.** `scripts/review_report.py` builds the visual report.

| Event | Found | Within 67 ms | Mean absolute error |
|---|---|---|---|
| max_reach_back | 5 of 6 | 4 of 5 | 55 ms |
| plant_foot_contact | 6 of 7 | 1 of 6 | 245 ms, late in 5 of 6 |
| power_pocket | 4 of 5 | 2 of 4 | 154 ms |
| release_estimated | 6 of 7 | 2 of 6 | 182 ms |
| max_follow_through | 3 of 4 | 2 of 3 | 111 ms |

Labels marked uncertain are left out, including every label of hip onset, shoulder onset and peak wrist speed.

- The two large release errors seem to share a cause: after the release the arm folds and then extends
  towards the target again, and the estimate falls on that second extension. Not tested yet.
- The three `alamosa_*` clips contain every frame twice (measured: 54 of 108, 42 of 84 and 69 of 138 frames
  nearly identical to the previous one). They are 15 FPS videos stored as 30, and the quality check does not notice.
- Labels changed one earlier reading: on `mtpleasant_rh_rear` the disc is already apart from the hand at
  2.00 s, so the release error is 0.46 s.
- No rule was changed. Once these findings are used to fix rules, these clips stop being a clean test.

## 2026-12-15: Three corrections (segmenter 0.2.0, config 0.5.0)

**Release.** The hypothesis was right: on `mtpleasant_rh_rear` and `safari_rh_a` the true release was already a
candidate, but a second arm stretch about 0.4 s later scored slightly higher. A stretch within 0.6 s of an
earlier one at least as prominent is no longer eligible. It stays visible in `debug.release_candidates`.

**Plant.** Two of the large errors came from the late release. The others came from the rule: the stance keeps
widening after contact. The new rule uses the front ankle relative to the pelvis (new feature
`throwing_ankle_forward`), which is independent of camera pan. Looking for the point where widening slows down
was also tried and did not help.

**Repeated frames.** New warning `repeated_frames`. The frame-rate check now uses real images per second.
Measured share: 50-51 % on the three `alamosa_*` clips, at most 3 % on the other seven.

Before and after, against the same AI labels (not human, made after seeing the 0.1.0 predictions):

| Event | Within 67 ms, 0.1.0 | 0.2.0 | Mean absolute error, 0.1.0 | 0.2.0 |
|---|---|---|---|---|
| release_estimated | 2 of 6 | 4 of 6 | 182 ms | 39 ms |
| plant_foot_contact | 1 of 6 | 5 of 6 | 245 ms | 68 ms |
| power_pocket | 2 of 4 | 3 of 4 | 154 ms | 38 ms |
| max_reach_back | 4 of 5 | 4 of 5 | 55 ms | 55 ms |
| max_follow_through | 2 of 3 | 2 of 3 | 111 ms | 111 ms |

**This is not validation.** The rules were changed while looking at these clips, so all ten are now listed in
`configs/evaluation.yaml` and no clean test clip is left. On the three older clips the release did not change; the
plant moved by -0.17, +0.03 and -0.03 s, which by eye is better on `delaveaga_rh_xstep` and similar on the others.

Not fixed: `alamosa_rh_b` still has no release candidate. `safari_rh_b` plant is 0.23 s late because the leg pose is wrong.
A clip that starts mid-pull truncates the first stretch, so the new release rule may not act (found with a synthetic test).
Repeated frames are reported, not removed.

## 2026-12-15: First test on clips not used for tuning

Ten new clips from archive.org (sources in `datasets/raw/SOURCES.md`). An AI (Claude) labelled them from still
frames **before** the engine was run on them. Labels and results are in `outputs/revision_ia_prueba/` and
`outputs/prueba/`. No rule or threshold was changed, before or after.
**The labels are not human, so this is still not validation.**

| Event | Clear labels | Found | Within 67 ms | Mean absolute error |
|---|---|---|---|---|
| release_estimated | 10 | 8 | 7 of 8 | 46 ms, mostly late (median +33 ms) |
| plant_foot_contact | 7 | 4 | 3 of 4 | 33 ms |
| max_reach_back | 4 | 3 | 2 of 3 | 39 ms |
| power_pocket | 6 | 4 | 4 of 4 | 29 ms |

Labels marked uncertain are left out. The mean error covers found events only.

- `teeoff_rh` gives no events. The pose follows a bystander standing still, not the thrower. One pose is
  estimated per frame and nothing checks whose it is. **No warning says so.**
- `librarians_rh_b` gives no events. The clip ends about 50 ms after the release, probably too early to see the
  shoulders open, which the release rule needs.
- `pusch_rh_b` release is 100 ms late. The thrower is seen from behind and the throwing arm is wrongly placed there.
- `repeated_frames` fired on the three clips with doubled frames and on none of the other seven.
- `movement_end` was reported on two clips where the labels say it is not in the clip.
- No clip has 60 real FPS.

## 2026-12-15: Follow the thrower, not a bystander (config and schema 0.6.0)

`teeoff_rh` showed that the tracker can follow a bystander. Now a second detector finds up to four people, each is
followed, and the one whose wrists sweep furthest relative to their own pelvis within 0.6 s is taken as the thrower.

- Arm movement on the clips used for design: throwers 1.8 to 3.3 torso lengths, the bystander 0.04.
- The detector's own poses jitter (pelvis jumps of about 30 px on `teeoff_rh`), so they only locate the thrower. The
  usual tracker then runs on that image area.
- New warnings: `thrower_selected`, `uncertain_thrower`, `no_clear_throw_movement`.
- The other 19 clips give exactly the same pose and events as before.

**Correction.** The thrower in `teeoff_rh` is left-handed. The AI had labelled him right-handed, so the clip would have
failed in the first test even with the right person. Handedness of the other nine new clips was checked again by eye.
With the correct hand, the release is 33 ms early, the plant 133 ms early and the follow-through 33 ms early
(uncertain label). The furthest reach-back is 0.6 s early against an uncertain label made under the wrong hand.

`teeoff_rh` was used for this design, so it is now a development clip and nine held-out clips are left. On those nine:
release found on 8, within 67 ms on 7 of them.

Limits: one real clip needed the switch. Two people throwing in the same video is only tested with synthetic bodies.
Handedness errors are not detected.
Cost: pose on `waco_rh_b` (87 frames, 1080p) takes 22 s instead of 8 s. `pose.thrower.max_people: 1` switches it off.

## 2026-12-15: Warning about a possibly wrong hand (config and schema 0.7.0)

After the `teeoff_rh` mistake, `segment` also runs the segmenter as if the other hand threw. If that sequence scores at
least 7 and beats the given hand by 1 or more (or the given hand finds no throw), it prints `handedness_doubtful` and
stores both scores in `predicted_events.json::handedness_check`. The given hand is always the one used.

Comparing how far each wrist moves was tried first and points to the wrong arm on several clips.
Thresholds were set on the eleven development clips. The other nine were only looked at afterwards.
Each clip was tried with the correct hand and with the wrong one:

| Clips | Wrong hands caught | False alarms with the correct hand |
|---|---|---|
| Development | 5 of 11 | 0 of 11 |
| Held out | 5 of 9 | 1 of 9 |

- The false alarm is `librarians_rh_b`, which ends too soon after the release and gives no events with the correct hand.
  The rule was not changed because of it.
- About half of the wrong hands pass unnoticed: the other arm also swings and the scores are then close.
- Correct hands are judged by eye, by an AI.

## 2026-12-15: First experimental coach (branch `entrenador`, rules 0.1.0)

`coach/` turns a Motion Signature into comments: release after the plant, reach-back peak at the plant, shoulder turn
and follow-through. Aims come from two Innova guides and one by Discount Disc Golf, all read in full. Ultiworld
articles could not be opened and are not used. Search excerpts suggest that coaches disagree on the exact reach-back timing,
so that comment says so. All numeric limits are ours and were set while looking at the 20 clips, held-out ones included.

Tried on 20 clips, the first version gave three pieces of advice. Checking the frames by eye (an AI did it):
- Shoulder turn on `waco_rh_a` and `waco_rh_b`: the picture agrees, the chest faces the camera at the reach-back.
- Reach-back timing on `safari_rh_b`: **wrong**, caused by a misplaced leg. Now a front foot drawn more than half a torso
  above the rear one silences the plant comments. This also silences correct ones (`crockett_rh`, camera perspective).
- A "good" follow-through on `librarians_rh_c` was also wrong, so the hand must now clearly pass the body.

Only one kind of advice has been seen to work on real throws, on two clips. No coach has reviewed any of it.
