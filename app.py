#!/usr/bin/env python3
"""Disc Golf AI Coach - Motion Understanding Engine CLI.

Commands (see README.md):
  analyze    Run the whole pipeline on one video: ingest, pose, features, segment, signature.
  ingest     Probe a video, extract metadata/timestamps and assess recording quality.
  pose       Estimate raw pose for an ingested throw, check it and draw an overlay video.
  features   Clean, filter and normalize the raw pose; compute feature series and plots.
  segment    Estimate events and phases of the throw from its features.
  signature  Combine everything known about a throw into motion_signature.json.
  annotate   Open the local annotation tool in the browser.
  evaluate   Compare predictions with manual annotations.
  verify     Recompute a throw from its video and check that the results are identical.
  benchmark  Measure pose latency of the available models on a video.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from motion_engine import __version__
from motion_engine.config import load_config
from motion_engine.io import environment_info, read_json, write_json, write_text_atomic
from motion_engine.schemas import (
    SCHEMA_VERSION, Approach, CameraView, FrameTimeline, Handedness, QualityReport, ThrowContext, ThrowSubtype,
    ThrowType, VideoMetadata,
)
from motion_engine.schemas.provenance import Provenance, RecordingConditions
from motion_engine.video_processing import (
    VideoReader, assess_video_quality, measure_blur, measure_repeated_frames, probe_video,
)


class CommandError(Exception):
    """Expected user-facing failure; printed without a traceback."""


def _enum_choices(enum_cls) -> list[str]:
    return [e.value for e in enum_cls]


def add_context_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("throw metadata (unknown if omitted)")
    g.add_argument("--throw-id", help="defaults to the output directory name")
    g.add_argument("--player-id", help="pseudonymous player id")
    g.add_argument("--session-id")
    g.add_argument("--video-id", help="defaults to first 12 chars of the video sha256")
    g.add_argument("--handedness", choices=_enum_choices(Handedness), default="unknown")
    g.add_argument("--camera-view", choices=_enum_choices(CameraView), default="unknown")
    g.add_argument("--throw-type", choices=_enum_choices(ThrowType), default="backhand")
    g.add_argument("--throw-subtype", choices=_enum_choices(ThrowSubtype), default="unknown")
    g.add_argument("--approach", choices=_enum_choices(Approach), default="unknown")
    g.add_argument("--device", help="recording device, e.g. 'Pixel 8'")
    g.add_argument("--source", default="user_upload", help="provenance source label")
    g.add_argument("--consent", choices=["yes", "no"], help="whether consent for analysis was obtained")


def build_context(args: argparse.Namespace, output: Path, sha256: str) -> ThrowContext:
    return ThrowContext(
        throw_id=args.throw_id or output.name,
        video_id=args.video_id or sha256[:12],
        session_id=args.session_id,
        player_id=args.player_id,
        handedness=args.handedness,
        camera_view=args.camera_view,
        throw_type=args.throw_type,
        throw_subtype=args.throw_subtype,
        approach=args.approach,
        recording=RecordingConditions(device=args.device),
        provenance=Provenance(
            source=args.source,
            consent_obtained=None if args.consent is None else args.consent == "yes",
        ),
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    out = Path(args.output)
    if (out / "raw_pose.json").exists():
        raise CommandError(f"{out} already contains raw_pose.json; ingest into a new output directory")
    meta, timeline = probe_video(args.video, cfg.ingestion.vfr_interval_cv_threshold)
    reader = VideoReader(args.video, meta, timeline, cfg.ingestion.frame_count_tolerance)
    blur = None if args.skip_blur else measure_blur(reader, cfg.quality)
    repeated = None if args.skip_blur else measure_repeated_frames(reader, cfg.quality)
    quality = assess_video_quality(meta, cfg.quality, blur, repeated)
    context = build_context(args, out, meta.sha256)

    write_json(out / "metadata.json", {
        "schema_version": SCHEMA_VERSION,
        "engine_version": __version__,
        "context": context.model_dump(mode="json"),
        "video": meta.model_dump(mode="json"),
        "environment": environment_info(),
        "config_sha256": cfg.sha256(),
    })
    write_json(out / "frame_timeline.json", timeline)
    write_json(out / "quality_report.json", quality)
    write_text_atomic(out / "processing_config.yaml", cfg.to_yaml())

    fr = meta.frame_rate
    print(f"{meta.file_name}: {meta.display_width}x{meta.display_height} (rot {meta.rotation_deg}°), "
          f"{meta.frame_count} frames, {meta.duration_s:.2f}s, avg {fr.average_fps or 0:.2f} FPS "
          f"({'VFR' if fr.is_variable else 'CFR'}, timestamps: {timeline.source})")
    for w in quality.warnings:
        print(f"  [{w.severity.value.upper()}] {w.code}: {w.message}")
    print(f"wrote {out}/")
    return 0


def cmd_pose(args: argparse.Namespace) -> int:
    from motion_engine.pose import MediaPipeEstimator, assess_pose_quality, estimate_thrower_pose
    from motion_engine.visualization import write_overlay_video

    out = Path(args.output)
    if not (out / "metadata.json").is_file():
        raise CommandError(f"{out} has no metadata.json; run ingest first")
    if (out / "raw_pose.json").exists():
        raise CommandError(f"{out / 'raw_pose.json'} already exists and is never overwritten; "
                           "ingest into a new output directory")
    info = read_json(out / "metadata.json")
    # One config per throw: reuse the one recorded at ingest, and make sure it still means the same.
    cfg = load_config(out / "processing_config.yaml")
    if info["schema_version"] != SCHEMA_VERSION or info["config_sha256"] != cfg.sha256():
        raise CommandError(f"{out} was ingested with another schema or config version; run ingest again")
    recorded = VideoMetadata.model_validate(info["video"])
    if not Path(recorded.path).is_file():
        raise CommandError(f"source video not found: {recorded.path}")
    meta, _ = probe_video(recorded.path, cfg.ingestion.vfr_interval_cv_threshold)
    if meta.sha256 != recorded.sha256:
        raise CommandError(f"{recorded.path} changed since ingest; run ingest again")
    timeline = FrameTimeline.model_validate(read_json(out / "frame_timeline.json"))
    report = QualityReport.model_validate(read_json(out / "quality_report.json"))

    reader = VideoReader(recorded.path, recorded, timeline, cfg.ingestion.frame_count_tolerance)
    try:
        raw = estimate_thrower_pose(reader, lambda n: MediaPipeEstimator(cfg.pose, max_people=n),
                                    cfg.pose.thrower, cfg.sha256())
    except FileNotFoundError as e:
        raise CommandError(str(e)) from e
    quality = assess_pose_quality(report, raw, cfg.quality.pose, cfg.pose.thrower)
    write_json(out / "raw_pose.json", raw, compact=True)
    write_json(out / "quality_report.json", quality)
    if not args.no_overlay:
        write_overlay_video(reader, raw.image, out / "annotated_video.mp4", cfg.quality.pose.low_visibility)

    m = quality.pose_metrics
    print(f"{recorded.file_name}: {raw.image.model_name}, pose in {m['n_detected']:.0f}/{m['n_frames']:.0f} frames")
    for w in quality.warnings:
        print(f"  [{w.severity.value.upper()}] {w.code}: {w.message}")
    print(f"wrote {out}/")
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    from motion_engine.biomechanics import features_table
    from motion_engine.pipeline import features_from_pose
    from motion_engine.schemas import FeatureSet, RawPose
    from motion_engine.visualization import plot_features, write_overlay_video

    out = Path(args.output)
    if not (out / "raw_pose.json").is_file():
        raise CommandError(f"{out} has no raw_pose.json; run pose first")
    # These outputs are derived and can be recomputed, so this step has its own config.
    cfg = load_config(args.config)
    info = read_json(out / "metadata.json")
    context = ThrowContext.model_validate(info["context"])
    meta = VideoMetadata.model_validate(info["video"])
    raw = RawPose.model_validate(read_json(out / "raw_pose.json"))
    direction = f"image_{args.throw_direction}" if args.throw_direction else None
    if not any(raw.image.detected):
        raise CommandError("no person was detected in this video; there is nothing to measure")

    try:
        filtered, norm, series = features_from_pose(raw, context, cfg, direction)
        # Same maths on the untouched track, only to draw it behind the filtered curves.
        untouched = cfg.model_copy(deep=True)
        untouched.filtering.method, untouched.filtering.max_gap_s = "none", 0.0
        untouched.cleaning.correct_swaps = False
        untouched.cleaning.spike_min_deviation = untouched.cleaning.max_landmark_speed = 1e9
        _, _, raw_series = features_from_pose(raw, context, untouched, norm.throw_direction)
    except ValueError as e:
        raise CommandError(str(e)) from e

    write_json(out / "filtered_pose.json", filtered, compact=True)
    write_json(out / "normalized_pose.json", norm, compact=True)
    write_json(out / "features.json", FeatureSet(source_video_sha256=raw.source_video_sha256,
                                                  config_sha256=cfg.sha256(), series=series), compact=True)
    write_text_atomic(out / "features.csv", features_table(series).to_csv(index=False))
    write_text_atomic(out / "features_config.yaml", cfg.to_yaml())

    reader = None
    if Path(meta.path).is_file() and probe_video(meta.path)[0].sha256 == raw.source_video_sha256:
        timeline = FrameTimeline.model_validate(read_json(out / "frame_timeline.json"))
        reader = VideoReader(meta.path, meta, timeline, cfg.ingestion.frame_count_tolerance)
    else:
        print(f"  source video missing or changed ({meta.path}); no video output", file=sys.stderr)
    plot_features(series, out / "plots" / "features.png", context.throw_id, reader, filtered.image, raw_series)
    if reader is not None:
        write_overlay_video(reader, filtered.image, out / "filtered_video.mp4", cfg.cleaning.low_visibility)

    predicted = out / "predicted_events.json"
    if predicted.exists() and read_json(predicted)["config_sha256"] != cfg.sha256():
        print("  note: the existing predictions were made from features with another config", file=sys.stderr)
    print(f"{context.throw_id}: throwing side {norm.throwing_side}, direction {norm.throw_direction} "
          f"({norm.throw_direction_source}), filter {filtered.filter_method}")
    for c in filtered.corrections:
        a, b = c.frame_range
        what = c.landmarks[0] if len(c.landmarks) == 1 else ("legs" if "left_hip" in c.landmarks else "arms")
        print(f"  {c.kind}: {what}, frame {a}" + (f"-{b}" if b != a else ""))
    print(f"wrote {out}/")
    return 0


def cmd_segment(args: argparse.Namespace) -> int:
    from motion_engine.schemas import FeatureSet, FilteredPose, NormalizedPose, PredictedEvents, PredictedPhases, RawPose
    from motion_engine.segmentation import HeuristicSegmenter
    from motion_engine.segmentation.handedness import check_handedness
    from motion_engine.visualization import phase_captions, plot_timeline, write_overlay_video

    src = Path(args.output)
    out = src / "segmentations" / args.tag if args.tag else src
    for name in ("predicted_events.json", "predicted_phases.json"):
        if (out / name).exists():
            raise CommandError(f"{out / name} already exists and is never overwritten; use --tag NAME for another run")
    if not (src / "features.json").is_file():
        raise CommandError(f"{src} has no features.json; run features first")
    cfg = load_config(src / "features_config.yaml")
    features = FeatureSet.model_validate(read_json(src / "features.json"))
    if features.schema_version != SCHEMA_VERSION or features.config_sha256 != cfg.sha256():
        raise CommandError(f"{src} has features from another schema or config version; run features again")
    info = read_json(src / "metadata.json")
    context = ThrowContext.model_validate(info["context"])
    meta = VideoMetadata.model_validate(info["video"])

    result = HeuristicSegmenter(cfg.segmentation).segment(features, context)
    norm = NormalizedPose.model_validate(read_json(src / "normalized_pose.json"))
    hand = check_handedness(RawPose.model_validate(read_json(src / "raw_pose.json")), context, result, cfg,
                            norm.throw_direction if norm.throw_direction_source == "user" else None)
    common = dict(source_video_sha256=features.source_video_sha256, config_sha256=cfg.sha256(),
                  segmenter=result.segmenter, segmenter_version=result.segmenter_version,
                  failure_reason=result.failure_reason)
    # Serialise both before writing either: these files cannot be replaced afterwards.
    events = PredictedEvents(events=result.events, debug=result.debug, handedness_check=hand, **common).model_dump(mode="json")
    phases = PredictedPhases(phases=result.phases, **common).model_dump(mode="json")
    write_json(out / "predicted_events.json", events)
    write_json(out / "predicted_phases.json", phases)
    if hand and hand.doubtful:
        print(f"  [WARNING] handedness_doubtful: {hand.message}")
    if result.failure_reason:
        print(f"{context.throw_id}: could not segment: {result.failure_reason}", file=sys.stderr)
        return 1

    reader = None
    if Path(meta.path).is_file() and probe_video(meta.path)[0].sha256 == features.source_video_sha256:
        timeline = FrameTimeline.model_validate(read_json(src / "frame_timeline.json"))
        reader = VideoReader(meta.path, meta, timeline, cfg.ingestion.frame_count_tolerance)
    pose = FilteredPose.model_validate(read_json(src / "filtered_pose.json"))
    plot_timeline(result, features.series, out / "plots" / "timeline.png", context.throw_id, reader, pose.image)
    if reader is not None:
        write_overlay_video(reader, pose.image, out / "segmented_video.mp4", cfg.cleaning.low_visibility,
                            phase_captions(result.phases, features.series[0].timestamps_s))

    print(f"{context.throw_id}: events (uncalibrated confidence)")
    for e in sorted(result.events, key=lambda e: (e.time_s is None, e.time_s or 0)):
        if e.time_s is None or e.window_s is None:
            print(f"  {e.name.value:24s} {e.status.value}")
        else:
            print(f"  {e.name.value:24s} {e.time_s:.2f} s [{e.window_s[0]:.2f}, {e.window_s[1]:.2f}]  "
                  f"{e.confidence:.2f} {e.status.value}" + "".join(f"  ! {v}" for v in e.constraint_violations))
    print("phases")
    for p in result.phases:
        when = "" if p.start_s is None else f"{p.start_s:.2f}-{p.end_s:.2f} s  {p.confidence:.2f} "
        print(f"  {p.name.value:24s} {when}{p.status.value}")
    print(f"wrote {out}/")
    return 0


def cmd_signature(args: argparse.Namespace) -> int:
    from motion_engine.schemas import FeatureSet, PredictedEvents, PredictedPhases, ProcessingMetadata, RawPose
    from motion_engine.signature import build_signature

    out = Path(args.output)
    for name, command in (("features.json", "features"), ("predicted_events.json", "segment")):
        if not (out / name).is_file():
            raise CommandError(f"{out} has no {name}; run {command} first")
    info = read_json(out / "metadata.json")
    cfg = load_config(out / "features_config.yaml")
    events = PredictedEvents.model_validate(read_json(out / "predicted_events.json"))
    raw = RawPose.model_validate(read_json(out / "raw_pose.json"))
    processing = ProcessingMetadata(
        engine_version=__version__, config_version=cfg.config_version, config_sha256=cfg.sha256(),
        pose_model=raw.image.model_name, segmenter=f"{events.segmenter} {events.segmenter_version}",
        environment=environment_info())
    try:
        signature = build_signature(
            ThrowContext.model_validate(info["context"]), VideoMetadata.model_validate(info["video"]),
            FeatureSet.model_validate(read_json(out / "features.json")), events,
            PredictedPhases.model_validate(read_json(out / "predicted_phases.json")),
            QualityReport.model_validate(read_json(out / "quality_report.json")), processing)
    except ValueError as e:
        raise CommandError(str(e)) from e
    write_json(out / "motion_signature.json", signature, compact=True)

    print(f"{signature.context.throw_id}: motion signature (all values estimated or proxy, unvalidated)")
    for rel in signature.temporal_relationships:
        if rel.delta_s is not None and rel.delta_window_s is not None:
            lo, hi = rel.delta_window_s
            print(f"  {rel.from_event} -> {rel.to_event}: {rel.delta_s * 1000:+.0f} ms [{lo * 1000:+.0f}, {hi * 1000:+.0f}]")
    for f in signature.scalar_features:
        if f.value is not None:
            print(f"  {f.name}: {f.value:.2f} {f.unit}" + ("" if f.validity.value == "valid" else f"  ({f.validity.value})"))
    print(f"wrote {out / 'motion_signature.json'}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    import time

    from motion_engine.schemas import PredictedEvents

    out = Path(args.output)
    # Every step keeps its own guards; a fresh directory means none of them can meet older results.
    if out.exists() and any(out.iterdir()):
        raise CommandError(f"{out} is not empty; analyze needs a new output directory "
                           "(to redo single steps, use their own commands)")
    args.tag = None
    segmented = 0
    for number, (name, step) in enumerate((("ingest", cmd_ingest), ("pose", cmd_pose), ("features", cmd_features),
                                           ("segment", cmd_segment), ("signature", cmd_signature)), start=1):
        print(f"\n[{number}/5] {name}", flush=True)
        start = time.perf_counter()
        try:
            code = step(args)
        except CommandError as e:
            raise CommandError(f"{name}: {e} (results of the earlier steps are kept in {out})") from e
        print(f"  {name} took {time.perf_counter() - start:.1f} s")
        if name == "segment":
            segmented = code  # the signature is still useful without events, so carry on
    print(f"\nfinished: {out}/")
    for w in QualityReport.model_validate(read_json(out / "quality_report.json")).warnings:
        print(f"  [{w.severity.value.upper()}] {w.code}: {w.message}")
    hand = PredictedEvents.model_validate(read_json(out / "predicted_events.json")).handedness_check
    if hand and hand.doubtful:
        print(f"  [WARNING] handedness_doubtful: {hand.message}")
    if segmented:
        print("  no events or phases could be estimated; everything else was written")
        if read_json(out / "normalized_pose.json")["throw_direction"] == "unknown":
            print("  the throw direction could not be estimated: analyze again into a new directory "
                  "with --throw-direction left|right")
    else:
        print("  look at segmented_video.mp4 and plots/timeline.png first; all values are estimates, not validated")
    return segmented


def cmd_annotate(args: argparse.Namespace) -> int:
    import os
    import subprocess

    script = Path(__file__).resolve().parent / "motion_engine" / "annotation" / "app.py"
    # Local only: videos show people, so the page is not exposed to the network, and no usage stats are sent.
    cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.address", "127.0.0.1",
           "--server.port", str(args.port), "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"]
    if args.no_browser:
        cmd += ["--server.headless", "true"]
    try:
        return subprocess.call(cmd, env={**os.environ, "MOTION_ENGINE_OUTPUTS": str(args.outputs.resolve())})
    except KeyboardInterrupt:
        return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from motion_engine.annotation import list_throws, load_annotation
    from motion_engine.evaluation import ThrowPair, evaluate, load_evaluation_config
    from motion_engine.schemas import AnnotationStatus, PredictedEvents, PredictedPhases

    cfg = load_evaluation_config(args.config)
    pairs, skipped = [], []
    for d in list_throws(args.outputs):
        ann = load_annotation(d)
        pred = d / "segmentations" / args.tag if args.tag else d
        if ann is None:
            continue
        if ann.status not in (AnnotationStatus.COMPLETE, AnnotationStatus.REVIEWED):
            skipped.append(f"{d.name}: annotation not marked as complete")
        elif not (pred / "predicted_events.json").is_file():
            skipped.append(f"{d.name}: no predictions")
        else:
            info = read_json(d / "metadata.json")
            rate = VideoMetadata.model_validate(info["video"]).frame_rate
            pairs.append(ThrowPair(
                throw_id=info["context"]["throw_id"], frame_interval_s=rate.max_interval_s or 0.0, annotation=ann,
                events=PredictedEvents.model_validate(read_json(pred / "predicted_events.json")),
                phases=PredictedPhases.model_validate(read_json(pred / "predicted_phases.json")),
                player_id=info["context"]["player_id"]))
    for s in skipped:
        print(f"skipped {s}", file=sys.stderr)
    if not pairs:
        raise CommandError(f"no throw in {args.outputs} has both predictions and a complete annotation; run annotate first")
    report = evaluate(pairs, cfg)
    middle = f"{cfg.tolerances_s[len(cfg.tolerances_s) // 2]:g}"
    for key, heading in (("new_videos", "NEW VIDEOS"),
                         ("development_videos", "DEVELOPMENT VIDEOS (rules were designed on these: not a validation)")):
        g = report[key]
        if g is None:
            print(f"{heading}: none annotated")
            continue
        print(f"{heading}: {g['n_throws']} throw(s), {g['n_labelled_after_seeing_predictions']} labelled after seeing predictions")
        print(f"  {'event':24s} found missed false  MAE ms  median ms  within {float(middle) * 1000:.0f} ms  label in window")
        for name, e in g["events"].items():
            line = f"  {name:24s} {e['found']:5d} {e['missed']:6d} {e['false_alarm']:5d}"
            if e["found"]:
                line += (f"  {e['mean_absolute_error_s'] * 1000:6.0f}  {e['median_error_s'] * 1000:+9.0f}  "
                         f"{e['within_tolerance'][middle]:6d}/{e['found']:<6d}  {e['label_inside_window']}/{e['found']}")
            print(line)
        for name, ph in g["phases"].items():
            if ph["found"] or ph["missed"] or ph["false_alarm"]:
                iou = "" if ph["mean_iou"] is None else f"  mean overlap {ph['mean_iou']:.2f}"
                print(f"  phase {name:18s} {ph['found']:5d} {ph['missed']:6d} {ph['false_alarm']:5d}{iou}")
    if args.report:
        write_json(args.report, {"schema_version": SCHEMA_VERSION, "engine_version": __version__, "skipped": skipped, **report})
        print(f"wrote {args.report}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from motion_engine.reproducibility import is_reproducible, verify_throw

    out = Path(args.output)
    if not (out / "raw_pose.json").is_file():
        raise CommandError(f"{out} has no raw_pose.json; run pose first")
    if not Path(read_json(out / "metadata.json")["video"]["path"]).is_file():
        raise CommandError("the source video is no longer at its recorded path")
    result = verify_throw(out)
    for k, v in result.items():
        print(f"  {k}: {max(v.values()) if isinstance(v, dict) else v}")
    ok = is_reproducible(result)
    print(f"{out}: " + ("reproduced exactly" if ok else "NOT reproduced exactly"))
    return 0 if ok else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    from motion_engine.pose.benchmark import benchmark_model

    cfg = load_config(args.config)
    meta, timeline = probe_video(args.video, cfg.ingestion.vfr_interval_cv_threshold)
    reader = VideoReader(args.video, meta, timeline, cfg.ingestion.frame_count_tolerance)
    results = []
    print(f"{meta.file_name}: {meta.display_width}x{meta.display_height}, {meta.frame_count} frames")
    for model in args.models:
        try:
            r = benchmark_model(reader, cfg.pose.model_copy(update={"model": model}), args.repeats)
        except FileNotFoundError as e:
            raise CommandError(str(e)) from e
        results.append(r)
        lat = r["latency_ms"]
        print(f"  {model:5s} median {lat['median']:6.1f} ms  p95 {lat['p95']:6.1f} ms  "
              f"{r['throughput_fps_including_decode']:5.1f} FPS incl. decode  detected {r['detection_rate']:.0%}")
    if args.output:
        write_json(args.output, {
            "schema_version": SCHEMA_VERSION, "engine_version": __version__, "environment": environment_info(),
            "config_sha256": cfg.sha256(), "video": meta.model_dump(mode="json"), "results": results,
        })
        print(f"wrote {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="run the whole pipeline on one video")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="new directory for this throw")
    p.add_argument("--config", type=Path, help="YAML overriding configs/default.yaml")
    p.add_argument("--throw-direction", choices=["left", "right"],
                   help="image side the throw goes to (estimated from the stance if omitted)")
    p.add_argument("--skip-blur", action="store_true", help="skip the checks that decode frames (blur, repeated frames)")
    p.add_argument("--no-overlay", action="store_true", help="skip annotated_video.mp4")
    add_context_args(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("ingest", help="probe video metadata, timestamps and recording quality")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="per-throw output directory")
    p.add_argument("--config", type=Path, help="YAML overriding configs/default.yaml")
    p.add_argument("--skip-blur", action="store_true", help="skip the checks that decode frames (blur, repeated frames)")
    add_context_args(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("pose", help="estimate raw pose for an ingested throw")
    p.add_argument("--output", required=True, type=Path, help="directory previously written by ingest")
    p.add_argument("--no-overlay", action="store_true", help="skip annotated_video.mp4")
    p.set_defaults(func=cmd_pose)

    p = sub.add_parser("features", help="filter and normalize raw pose, compute features and plots")
    p.add_argument("--output", required=True, type=Path, help="directory that contains raw_pose.json")
    p.add_argument("--config", type=Path, help="YAML overriding configs/default.yaml")
    p.add_argument("--throw-direction", choices=["left", "right"],
                   help="image side the throw goes to (estimated from the stance if omitted)")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("segment", help="estimate events and phases from the features")
    p.add_argument("--output", required=True, type=Path, help="directory that contains features.json")
    p.add_argument("--tag", help="write to segmentations/TAG/ instead, to keep an earlier prediction")
    p.set_defaults(func=cmd_segment)

    p = sub.add_parser("signature", help="write motion_signature.json")
    p.add_argument("--output", required=True, type=Path, help="directory that contains the predictions")
    p.set_defaults(func=cmd_signature)

    p = sub.add_parser("annotate", help="label events by hand in the browser")
    p.add_argument("--outputs", type=Path, default=Path("outputs"), help="directory that contains the throw directories")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("evaluate", help="measure prediction error against complete annotations")
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--tag", help="evaluate the predictions in segmentations/TAG/")
    p.add_argument("--config", type=Path, help="defaults to configs/evaluation.yaml")
    p.add_argument("--report", type=Path, help="also write all numbers to this JSON file")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("verify", help="check that stored results can be reproduced")
    p.add_argument("--output", required=True, type=Path)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("benchmark", help="measure pose latency on a video")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--models", nargs="+", choices=["lite", "full", "heavy"], default=["lite", "full", "heavy"])
    p.add_argument("--repeats", type=int, default=3, help="full passes over the video per model")
    p.add_argument("--config", type=Path, help="YAML overriding configs/default.yaml")
    p.add_argument("--output", type=Path, help="write results to this JSON file")
    p.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except CommandError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
