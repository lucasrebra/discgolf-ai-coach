# Architecture: Motion Understanding Engine

Status: **Sprint 1 implemented** (stages 1 to 6). Sections marked *(planned)* describe designs that are
not built yet. Update them as they are built.

## 1. Principles that shape the design

- **Measure, don't judge.** The engine outputs what happened and when. It has no
  concept of correct technique; that is the job of the future Expert Knowledge Engine.
- **Every stage is a pure transform with its own artifact.** Upstream data is never
  mutated. Raw pose, filtered pose, normalized pose, and predictions live in separate files.
- **Time comes from the container, not from fps.** Every frame carries its presentation
  timestamp (PTS). Frame index is only a position in the timeline.
- **Uncertainty is data.** Missing data is `null` (never 0). Interpolation is flagged.
  Every event has a confidence, a time window, and its alternative candidates.
- **Epistemic labels.** Every quantity is `observed`, `estimated` or `proxy` (see §5).
- **Swappable components** behind small interfaces: `PoseEstimator`, `TemporalFilter`, `Segmenter`.

## 2. Data flow

```
video file (referenced by path + sha256, never copied)
  │
  ├─ video_processing.probe_video ──► VideoMetadata, FrameTimeline   (metadata.json, frame_timeline.json)
  ├─ video_processing.quality ──────► QualityReport[video]           (quality_report.json)
  │
  ├─ pose.MediaPipeEstimator ───────► PoseSequence raw               (raw_pose.json)
  ├─ pose.assess_pose_quality ──────► QualityReport[video,pose]      (quality_report.json)
  ├─ pose.process_pose ─────────────► FilteredPose + validity        (filtered_pose.json)
  ├─ pose.normalization ────────────► global + body-relative coords  (normalized_pose.json)
  ├─ biomechanics.features ─────────► FeatureSeries[]                (features.json, features.csv)
  ├─ segmentation.HeuristicSegmenter► SegmentationResult             (predicted_events.json, predicted_phases.json)
  ├─ signature ─────────────────────► MotionSignature                (motion_signature.json)
  └─ visualization ─────────────────► annotated_video.mp4, filtered_video.mp4, segmented_video.mp4, plots/features.png, plots/timeline.png

annotation tool (Streamlit) ── reads predictions, writes ONLY manual_annotations.json
evaluation ── compares predictions vs manual annotations across a dataset
```

## 3. Module responsibilities

| Module | Responsibility | Status |
|---|---|---|
| `motion_engine/schemas/` | Pydantic contracts for all artifacts; `SCHEMA_VERSION` | done (draft 0.6.0) |
| `motion_engine/config.py` | Typed config, YAML layering, SHA-256 for provenance | done |
| `motion_engine/io.py` | Atomic JSON writes, environment capture | done |
| `motion_engine/video_processing/video_metadata.py` | ffprobe probing, PTS timeline, rotation, VFR stats | done |
| `motion_engine/video_processing/video_loader.py` | Upright frames with timestamps; decode-count check | done |
| `motion_engine/video_processing/quality_assessment.py` | FPS, VFR, dropped and repeated frames, resolution, duration, blur indicator | done (video part) |
| `motion_engine/pose/` | `PoseEstimator` ABC, MediaPipe implementation, pose-quality checks, latency benchmark, cleaning, filtering, normalization | done |
| `motion_engine/biomechanics/` | Feature series: wrist position and speed, 2D joint angles, rotation proxies, trunk lean | done (first set) |
| `motion_engine/segmentation/` | `Segmenter` ABC, release-anchored heuristic, confidence, phases | done (heuristic 0.2.0) |
| `motion_engine/visualization/` | Skeleton overlay, feature plots, throw timeline | done |
| `motion_engine/annotation/` | Streamlit annotation app, label storage | done |
| `motion_engine/evaluation/` | Event/phase metrics with tolerances, new vs development videos | done |
| `motion_engine/signature/` | Assembles `MotionSignature` with event timing differences and values at events | done |
| `motion_engine/pipeline.py`, `reproducibility.py` | Shared feature computation; recompute-and-compare check | done |
| `app.py` | CLI: `ingest`, `pose`, `features`, `segment`, `signature`, `annotate`, `evaluate`, `verify`, `benchmark`, and `analyze`, which runs the first five in order | done |

## 4. Temporal model

- `FrameTimeline.timestamps_s`: strictly increasing, relative to the first frame,
  taken from sorted, non-discarded ffprobe packet PTS. This handles B-frames, edit lists, and VFR.
- Fallbacks are recorded in `FrameTimeline.source`: `opencv_pos_msec`, then `nominal_fps`.
- `VideoReader` attaches `timeline[i]` to decoded frame `i`. After a full pass it compares
  the decoded count with the timeline length and warns if they differ by more than
  `frame_count_tolerance`. It never invents timestamps for extra frames.
- All derivatives (velocities, *planned*) use actual `dt` between timestamps
  (non-uniform finite differences). They never use `1/fps`.
- Rotation: the container display matrix is parsed as clockwise degrees. Frames are
  delivered upright, either by the OpenCV backend (if it reports auto-orientation) or
  manually. A shape assertion guards both paths.

## 5. Coordinate systems

| Name | Definition | Use | Kind |
|---|---|---|---|
| `image_normalized` | MediaPipe x,y ∈ [0,1] of the upright display frame, y down; z = relative depth | raw storage | observed (x,y), estimated (z) |
| `image_px` | x·W, y·H | **all 2D angles** (normalized coords distort angles when W≠H) | observed |
| `world_estimated_m` | MediaPipe world landmarks, hip-centred, metres | depth-dependent proxies only | estimated, **unvalidated** |
| `global_body_scaled` | `image_px` minus pelvis position at a reference frame, ÷ per-throw torso length; x mirrored so the throw direction is +x | run-up, step length, body displacement | observed (scaled) |
| `body_relative` | per-frame origin at pelvis midpoint, same per-throw scale and mirroring | arm vs torso, wrist vs shoulder | observed (scaled) |

Design decisions:
- **Scale = per-throw robust torso length** (median of mid-shoulder to mid-hip distance in
  `image_px` over high-confidence frames). It is not computed per frame, because projected
  lengths change as the body rotates and moves in depth. Torso length is chosen over
  shoulder width: in a side view, apparent shoulder width collapses as the shoulders rotate,
  so it is a *rotation proxy*, not a scale.
- **Handedness canonicalization** relabels landmarks semantically (`throwing_wrist`,
  `non_throwing_wrist`, `plant_foot`, …). For a backhand, the throwing side is the
  handedness side (RHBH: right arm, right plant foot). It also mirrors x so the throw
  goes toward +x. The original labels are always kept.
- **Throw direction** is given by the user or estimated from which foot leads around peak
  wrist speed. This assumes backhand geometry (throwing side towards the target). If the vote
  is unclear it stays `unknown` and forward-signed features are not produced.
- **Whose pose** (`pose/thrower.py`): a multi-person detector runs next to the single-person tracker and the
  person with the largest arm movement relative to their pelvis is taken as the thrower. If the tracker is already
  on them, its output is stored unchanged. Otherwise it runs again on the image area around them; the detector's
  own poses are a last resort, because they are not smoothed. The choice is stored in `raw_pose.json::thrower`.
- **Cleaning before filtering** (`pose/cleaning.py`): label swaps, single-frame spikes and
  implausibly fast steps. Each change is a `PoseCorrection` in `filtered_pose.json`. Nothing is
  differentiated or smoothed across an implausible step.
- Normalization does **not** remove perspective distortion. Oblique views shorten
  segments non-uniformly, so features from different camera views are not directly comparable.

## 6. Schemas (summary; see `motion_engine/schemas/`)

- `VideoMetadata`, `FrameTimeline`, `FrameRateStats`: source identity (path, sha256), geometry, rotation, timing.
- `ThrowContext`: throw/video/session/player IDs, handedness, camera view, throw type and
  subtype, approach (standstill / x_step / run_up), recording conditions, provenance and consent.
  Unknown stays `unknown`/`null`.
- `QualityReport`: typed warnings `{code, severity, message, value, threshold, frame_range}` plus blur stats and pose metrics.
- `RawPose`: immutable estimator output: image and world `PoseSequence`, video/model/config SHA-256, undecoded frames.
- `PoseSequence`: column-wise `[frame][landmark][xyz]`, visibility, presence, `detected[]`. Missing is `null`.
- `FeatureSpec` / `FeatureSeries` / `ScalarFeature`: name, unit, coordinate system, kind
  (observed/estimated/proxy), required landmarks, per-sample confidence and validity.
- `Event` / `EventCandidate` / `Phase` / `SegmentationResult`: phases and events are separate
  types. Events have status, time, window, confidence, method, candidates, constraint violations, and debug info.
- `ManualAnnotation`: separate file; can mark an event as `absent` or `uncertain`; references the prediction version it was based on.
- `MotionSignature`: aggregates all of the above plus `ProcessingMetadata` (engine, schema and config versions, config hash, environment).

## 7. Temporal segmentation strategy

**Implemented version** (`segmentation/heuristic.py`). It simplifies the original design kept below:
- Release is the anchor: a local maximum of forward wrist position while the shoulder line opens.
  Peak wrist speed is not used as the anchor, because in 2D it often falls in the follow-through.
- Each release candidate gets a full hypothesis (other events searched in the windows that a throw
  allows relative to it). The hypothesis with the highest summed score wins. This replaces the
  DP/beam search. Ordering is therefore mostly built into the search windows.
- A second forward stretch within `re_extension_window_s` of a candidate at least as prominent is not
  considered a release: after releasing, the arm can fold and stretch again. It stays listed in `debug`.
- Plant contact = the front foot stops moving ahead of the pelvis while the stance widens. The stance
  itself keeps widening after contact. Foot speed in the image is not used, since camera pan corrupts it.
- X-step = the feet cross along the throw direction before the plant.
- Soft expectations that fail are listed in `constraint_violations` and lower confidence.
- Acceleration starts at the final rise of forward wrist speed, not at shoulder onset.
- Confidence = score × signal validity × frame-rate factor × violation penalty. Uncalibrated.
- Requires known handedness and throw direction. Otherwise every item is `failed` with a reason.

### Original design


Two layers, mirroring the requirement that phases ≠ events:

**Layer 1: candidate event detectors** (independent, each returns 0..k scored candidates):

| Event | Primary signal (canonical, filtered) | Heuristic |
|---|---|---|
| movement_start | whole-body landmark speed (body-lengths/s) | first sustained exceedance of an adaptive threshold (baseline median + k·MAD of the first still segment) |
| reach_back_start / max_reach_back | throwing wrist x relative to pelvis (body_relative, −x = back) | start of sustained backward wrist motion; most-negative local extremum before peak wrist speed |
| plant_foot_contact | plant-foot (heel/ankle) speed and vertical position | foot speed drops below threshold and stays low for ≥ T s after a step |
| hip/shoulder_rotation_onset | 2D proxies (apparent hip/shoulder width ÷ torso length and its derivative), plus world-z line angle as a secondary estimate | onset of sustained forward-direction change |
| power_pocket | throwing elbow angle + wrist position relative to torso | elbow flexion local minimum while wrist is near the chest, between max reach-back and peak wrist speed |
| peak_wrist_speed | throwing wrist speed (body_relative and global) | global maximum within the throw window |
| release_estimated | wrist speed / elbow extension | window around maximum elbow extension near peak wrist speed. **Always** `estimated` with an explicit window; never equated with peak wrist speed |
| max_follow_through | wrist displacement across the body | extremum after release |
| movement_end | whole-body speed | return below the adaptive threshold |

All thresholds are in seconds, body lengths, or degrees, or are adaptive (MAD-based).
None are in frames.

**Layer 2: temporal constraint resolution.** Choose one candidate per event (or `missing`)
to maximize the summed candidate scores, subject to soft and hard ordering constraints, e.g.
`movement_start < max_reach_back < peak_wrist_speed`, `plant ≤ peak_wrist_speed`,
`hip_onset ≤ shoulder_onset + tolerance`, and duration bounds (e.g. reach-back to release
in 0.1–1.0 s). There are only about 11 events and a few candidates each, so this is a
small DP/beam search. Hip-before-shoulder is a **soft** constraint, because the engine
must not encode technique norms. Violations are recorded, not hidden.

**Phases** are derived from the chosen events (e.g. reach-back = [reach_back_start,
max_reach_back]; acceleration = [shoulder_onset, release window end]). Boundary windows
come from the event windows. Phases can overlap. Run-up and X-step exist only if
step/foot-contact detection finds them (or `approach` metadata says so); otherwise
they are `not_applicable` or `missing`.

**Confidence** = candidate score × landmark confidence in the window × constraint
satisfaction × (frame-rate factor: windows widen to at least ±½ frame interval).

**Replaceability:** `Segmenter.segment(features, timeline, context) -> SegmentationResult`.
HMMs, change-point detection or learned models implement the same interface.

## 8. Assumptions & known risks

| Risk | Mitigation |
|---|---|
| 2D side view cannot measure axial rotation | proxies are labelled `proxy`; world-z estimates labelled `estimated`; no metric claims |
| Motion blur and pose dropouts around release (fastest segment) | quality warnings; gaps flagged, not reconstructed beyond `max_gap_s`; recommend ≥60 FPS and fast shutter |
| MediaPipe left/right swaps on the far side of the body (side view) | arms and legs relabelled separately over the whole clip to minimise motion; changes recorded and flagged; some swaps survive |
| Disc release is unobservable without disc tracking | release is always `estimated` with an explicit window |
| Heuristic thresholds tuned on few videos overfit | config-driven; evaluation framework; report "unvalidated" until annotations exist |
| VFR phone video with frame-rate drops | per-frame PTS; dropped-frame warning. *(Improvement: warn on the minimum local FPS, not only the average)* |
| Jetson memory (~3 GB free) | stream frames; never hold the full decoded video in RAM |
| ffmpeg 4.4 legacy `rotate` tag semantics | rotation parsed from the display matrix (side data) first; pixel-level test for both rotation paths |

## 9. Future extensions (not in Sprint 1)

Forehand and putt (`ThrowType` already present), multiple throws per video (needs a throw
detector producing time windows that feed the same pipeline), disc tracking (would make
`release` observable), learned segmenters, multi-view and 3D reconstruction.

## 10. Annotation and evaluation

- The tool hides predictions by default. Showing them stores the prediction hash in
  `based_on_prediction`, and `evaluate` reports how many throws were labelled that way.
- One annotator per throw directory. A save is refused if the file belongs to someone else or
  changed since it was loaded.
- `evaluate` uses complete annotations only. It reports counts next to errors, leaves out labels
  marked unsure, and treats unlabelled items as unknown rather than absent.
- Videos listed in `configs/evaluation.yaml` were used for tuning and are reported separately.
- `verify` recomputes everything from the video and requires a difference of exactly zero. This
  can fail on another CPU or package version without anything being wrong.
