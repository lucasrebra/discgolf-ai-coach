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

# Texts of the tool, in Spanish. Stored files keep the English names of the schema.
NAMES: dict[E | P, str] = {
    E.MOVEMENT_START: "Inicio del movimiento",
    E.REACH_BACK_START: "Inicio del reach back",
    E.MAX_REACH_BACK: "Reach back máximo",
    E.PLANT_FOOT_CONTACT: "Apoyo del pie delantero",
    E.HIP_ROTATION_ONSET: "Empieza a girar la cadera",
    E.SHOULDER_ROTATION_ONSET: "Empiezan a girar los hombros",
    E.POWER_POCKET: "Power pocket",
    E.PEAK_WRIST_SPEED: "Máxima velocidad de la mano",
    E.RELEASE_ESTIMATED: "Suelta del disco (release)",
    E.MAX_FOLLOW_THROUGH: "Follow through máximo",
    E.MOVEMENT_END: "Fin del movimiento",
    P.RUN_UP: "Carrera previa (run up)",
    P.X_STEP: "Cruce de pies (X-step)",
}

DEFINITIONS: dict[E | P, str] = {
    E.MOVEMENT_START: "Primer fotograma del movimiento que lleva al lanzamiento, después de estar quieto.",
    E.REACH_BACK_START: "El disco empieza su último viaje hacia atrás, alejándose del objetivo.",
    E.MAX_REACH_BACK: "La mano que lanza está lo más lejos posible del objetivo, justo antes de venir hacia delante.",
    E.PLANT_FOOT_CONTACT: "Primer fotograma en que el pie delantero toca el suelo en el apoyo final.",
    E.HIP_ROTATION_ONSET: "La cadera empieza a girar hacia el objetivo. Si lo estás adivinando, márcalo como dudoso.",
    E.SHOULDER_ROTATION_ONSET: "Los hombros empiezan a girar hacia el objetivo. Si lo estás adivinando, márcalo como dudoso.",
    E.POWER_POCKET: "El disco está pegado al pecho y el codo en su punto más doblado, durante el tirón.",
    E.PEAK_WRIST_SPEED: "La mano que lanza va a su máxima velocidad durante el tirón. Cuesta verlo: suele ser dudoso.",
    E.RELEASE_ESTIMATED: "Primer fotograma en que el disco está claramente separado de la mano.",
    E.MAX_FOLLOW_THROUGH: "El brazo que lanza ha llegado al final de su giro después de soltar el disco.",
    E.MOVEMENT_END: "El cuerpo vuelve a estar quieto, o solo se aleja andando.",
    P.RUN_UP: "Pasos hacia el objetivo antes del cruce de pies.",
    P.X_STEP: "Desde que el pie de atrás empieza a adelantar al de delante hasta que los pies se descruzan.",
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
        raise AnnotationConflict(f"este lanzamiento ya lo ha anotado {existing.annotator_id}")
    if existing is not None and (existing.created_at, existing.updated_at) != (ann.created_at, ann.updated_at):
        raise AnnotationConflict("el archivo ha cambiado desde que se abrió; recarga la página")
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
    out = [f"«{NAMES[a]}» está después de «{NAMES[b]}»" for a, b in zip(present, present[1:]) if t[a] > t[b]]
    return out + [f"«{NAMES[p.name]}» termina antes de empezar" for p in ann.phases
                  if p.start_s is not None and p.end_s is not None and p.end_s < p.start_s]
