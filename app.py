#!/usr/bin/env python3
"""Disc Golf AI Coach - Motion Understanding Engine CLI.

Commands available so far (see README.md):
  ingest   Probe a video, extract metadata/timestamps and assess recording quality.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from motion_engine import __version__
from motion_engine.config import load_config
from motion_engine.io import environment_info, write_json, write_text_atomic
from motion_engine.schemas import (
    SCHEMA_VERSION, Approach, CameraView, Handedness, ThrowContext, ThrowSubtype, ThrowType,
)
from motion_engine.schemas.provenance import Provenance, RecordingConditions
from motion_engine.video_processing import VideoReader, assess_video_quality, measure_blur, probe_video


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

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
