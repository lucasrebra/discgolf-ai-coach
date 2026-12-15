"""Reading and writing manual_annotations.json. This is the only file the annotation tool writes."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..io import read_json, write_json
from ..schemas.annotation import AnnotatedEvent, AnnotatedPhase, ManualAnnotation
from ..schemas.common import AnnotationStatus
from ..schemas.segmentation import EventName as E, PhaseName as P

ANNOTATION_FILE = "manual_annotations.json"
# The other phases follow from the events.
ANNOTATED_PHASES = (P.RUN_UP, P.X_STEP)

DEFINITIONS: dict[E | P, str] = {
    E.MOVEMENT_START: "First frame of the movement that leads into the throw, after standing still.",
    E.REACH_BACK_START: "The disc starts its final trip backwards, away from the target.",
    E.MAX_REACH_BACK: "The throwing hand is furthest from the target, just before it comes forward.",
    E.PLANT_FOOT_CONTACT: "First frame where the front foot touches the ground for the final stance.",
    E.HIP_ROTATION_ONSET: "The hips start turning towards the target. Mark uncertain if you are guessing.",
    E.SHOULDER_ROTATION_ONSET: "The shoulders start turning towards the target. Mark uncertain if you are guessing.",
    E.POWER_POCKET: "The disc is close to the chest with the elbow most bent, during the pull.",
    E.PEAK_WRIST_SPEED: "The throwing hand moves fastest during the pull. Hard to see: often uncertain.",
    E.RELEASE_ESTIMATED: "First frame where the disc is clearly separated from the hand.",
    E.MAX_FOLLOW_THROUGH: "The throwing arm has swung as far as it goes after the release.",
    E.MOVEMENT_END: "The body is still again, or only walking away.",
    P.RUN_UP: "Steps towards the target before the X-step.",
    P.X_STEP: "From when the rear foot starts moving past the front foot until the feet are uncrossed.",
}


class AnnotationConflict(Exception):
    """Another annotator's file, or a newer save, would be overwritten."""


def list_throws(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/frame_timeline.json") if (p.parent / "metadata.json").is_file())


def prediction_id(throw_dir: Path) -> Optional[str]:
    path = throw_dir / "predicted_events.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else None


def load_annotation(throw_dir: Path) -> Optional[ManualAnnotation]:
    path = throw_dir / ANNOTATION_FILE
    return ManualAnnotation.model_validate(read_json(path)) if path.is_file() else None


def new_annotation(throw_dir: Path, annotator_id: str) -> ManualAnnotation:
    throw_id = read_json(throw_dir / "metadata.json")["context"]["throw_id"]
    return ManualAnnotation(throw_id=throw_id, annotator_id=annotator_id)


def save_annotation(throw_dir: Path, ann: ManualAnnotation) -> ManualAnnotation:
    """Write and return the stored version. Refuses to replace work it has not seen."""
    existing = load_annotation(throw_dir)
    if existing is not None and existing.annotator_id != ann.annotator_id:
        raise AnnotationConflict(f"already annotated by {existing.annotator_id}")
    if existing is not None and (existing.created_at, existing.updated_at) != (ann.created_at, ann.updated_at):
        raise AnnotationConflict("the file changed since it was loaded; reload the page")
    stored = ann.model_copy(update={"updated_at": datetime.now(timezone.utc).isoformat()})
    write_json(throw_dir / ANNOTATION_FILE, stored)
    return stored


def put_event(ann: ManualAnnotation, event: AnnotatedEvent) -> ManualAnnotation:
    """Set one event. Any change reopens a completed annotation."""
    others = [e for e in ann.events if e.name != event.name]
    return ann.model_copy(update={"events": sorted([*others, event], key=lambda e: list(E).index(e.name)),
                                  "status": AnnotationStatus.IN_PROGRESS})


def put_phase(ann: ManualAnnotation, phase: AnnotatedPhase) -> ManualAnnotation:
    others = [p for p in ann.phases if p.name != phase.name]
    return ann.model_copy(update={"phases": sorted([*others, phase], key=lambda p: list(P).index(p.name)),
                                  "status": AnnotationStatus.IN_PROGRESS})


def unlabelled(ann: ManualAnnotation) -> list[str]:
    """Items that still need a time or an explicit 'not in the clip'."""
    events = {e.name for e in ann.events if e.absent or e.time_s is not None}
    phases = {p.name for p in ann.phases if p.absent or (p.start_s is not None and p.end_s is not None)}
    return [n.value for n in E if n not in events] + [n.value for n in ANNOTATED_PHASES if n not in phases]


def order_problems(ann: ManualAnnotation) -> list[str]:
    """Labels that contradict each other and are probably slips."""
    t = {e.name: e.time_s for e in ann.events if e.time_s is not None}
    chain = [E.MOVEMENT_START, E.REACH_BACK_START, E.MAX_REACH_BACK, E.RELEASE_ESTIMATED, E.MAX_FOLLOW_THROUGH,
             E.MOVEMENT_END]
    present = [n for n in chain if n in t]
    out = [f"{a.value} is after {b.value}" for a, b in zip(present, present[1:]) if t[a] > t[b]]
    return out + [f"{p.name.value} ends before it starts" for p in ann.phases
                  if p.start_s is not None and p.end_s is not None and p.end_s < p.start_s]
