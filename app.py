#!/usr/bin/env python3
"""Disc Golf AI Coach - Motion Understanding Engine CLI.

Commands available so far (see README.md):
  ingest     Probe a video, extract metadata/timestamps and assess recording quality.
  pose       Estimate raw pose for an ingested throw, check it and draw an overlay video.
  features   Clean, filter and normalize the raw pose; compute feature series and plots.
  segment    Estimate events and phases of the throw from its features.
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
from motion_engine.video_processing import VideoReader, assess_video_quality, measure_blur, probe_video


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
    quality = assess_video_quality(meta, cfg.quality, blur)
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
    from motion_engine.pose import MediaPipeEstimator, assess_pose_quality, run_pose_estimation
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
        estimator = MediaPipeEstimator(cfg.pose)
    except FileNotFoundError as e:
        raise CommandError(str(e)) from e
    with estimator:
        raw = run_pose_estimation(reader, estimator, cfg.sha256())
    quality = assess_pose_quality(report, raw, cfg.quality.pose)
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
    from motion_engine.biomechanics import compute_features, features_table
    from motion_engine.pose import normalize, process_pose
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

    def run(c):
        filtered, track = process_pose(raw, c)
        norm, body = normalize(track, context.handedness, context.throw_type, raw.source_video_sha256, c, direction)
        return filtered, norm, compute_features(track, norm, body, c.features)

    try:
        filtered, norm, series = run(cfg)
        # Same maths on the untouched track, only to draw it behind the filtered curves.
        untouched = cfg.model_copy(deep=True)
        untouched.filtering.method, untouched.filtering.max_gap_s = "none", 0.0
        untouched.cleaning.correct_swaps = False
        untouched.cleaning.spike_min_deviation = untouched.cleaning.max_landmark_speed = 1e9
        direction = norm.throw_direction
        _, _, raw_series = run(untouched)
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
    from motion_engine.schemas import FeatureSet, FilteredPose, PredictedEvents, PredictedPhases
    from motion_engine.segmentation import HeuristicSegmenter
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
    common = dict(source_video_sha256=features.source_video_sha256, config_sha256=cfg.sha256(),
                  segmenter=result.segmenter, segmenter_version=result.segmenter_version,
                  failure_reason=result.failure_reason)
    # Serialise both before writing either: these files cannot be replaced afterwards.
    events = PredictedEvents(events=result.events, debug=result.debug, **common).model_dump(mode="json")
    phases = PredictedPhases(phases=result.phases, **common).model_dump(mode="json")
    write_json(out / "predicted_events.json", events)
    write_json(out / "predicted_phases.json", phases)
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

    p = sub.add_parser("ingest", help="probe video metadata, timestamps and recording quality")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path, help="per-throw output directory")
    p.add_argument("--config", type=Path, help="YAML overriding configs/default.yaml")
    p.add_argument("--skip-blur", action="store_true", help="skip the frame-decoding blur check")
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
