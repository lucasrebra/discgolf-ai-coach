"""Turn a Motion Signature into a few comments. No comment is better than a wrong one.

A comment needs confident events and a conclusion that holds over the whole uncertainty window.
Texts are in Spanish because they are shown to the player.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

import yaml
from pydantic import Field

from motion_engine.schemas import LANDMARK_INDEX, MotionSignature, NormalizedPose
from motion_engine.schemas.common import CameraView, StrictModel, ValidityStatus
from motion_engine.schemas.segmentation import Event, EventName as E, HandednessCheck

RULES_PATH = Path(__file__).resolve().parent / "rules.yaml"


class Source(StrictModel):
    title: str
    url: str


class Rules(StrictModel):
    rules_version: str
    min_confidence: float
    min_clear_share: float
    max_planted_foot_height: float
    min_follow_through: float
    reach_tolerance_s: float
    shoulders_turned: float
    shoulders_open: float
    sources: dict[str, Source]


class Verdict(str, Enum):
    GOOD = "good"
    IMPROVE = "improve"
    UNSURE = "unsure"


class Comment(StrictModel):
    rule: str
    title: str
    verdict: Verdict
    measured: str                       # what the engine saw, or why nothing can be said
    advice: Optional[str] = None
    why: str
    sources: list[str]
    frames: list[tuple[str, int]] = Field(default_factory=list)  # (caption, frame index) to check it by eye


def load_rules(path: Path = RULES_PATH) -> Rules:
    return Rules.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


_NAMES = {E.MAX_REACH_BACK: "el punto más atrás del brazo", E.PLANT_FOOT_CONTACT: "el apoyo del pie",
          E.RELEASE_ESTIMATED: "la suelta", E.MAX_FOLLOW_THROUGH: "el final del acompañamiento"}
_SHORT = {E.MAX_REACH_BACK: "Brazo más atrás", E.PLANT_FOOT_CONTACT: "Pie apoyado",
          E.RELEASE_ESTIMATED: "Suelta", E.MAX_FOLLOW_THROUGH: "Acompañamiento"}

_ARM_LOST = "La mano no se ve bien durante el tirón, así que el punto más atrás no es fiable."


class _Throw:
    def __init__(self, sig: MotionSignature, pose: NormalizedPose, rules: Rules) -> None:
        self.sig, self.pose, self.rules = sig, pose, rules
        self.events = {e.name: e for e in sig.events}

    def problem(self, *names: E) -> Optional[str]:
        """Why these events cannot be used, or None."""
        for n in names:
            e = self.events.get(n)
            if e is None or e.time_s is None or e.window_s is None:
                return f"No he encontrado {_NAMES[n]} en el vídeo."
            if e.confidence < self.rules.min_confidence:
                return f"No estoy seguro de cuándo ocurre {_NAMES[n]}."
        if E.PLANT_FOOT_CONTACT in names and not self._feet_plausible():
            return "Las piernas no se detectan bien en el apoyo, así que no me fío de ese momento."
        return None

    def _feet_plausible(self) -> bool:
        """From the plant to the release the front foot is on the ground, so it cannot float above the rear one."""
        front = self.pose.throwing_side
        if front == "unknown":
            return False
        rear = "left" if front == "right" else "right"
        first, last = (self.events[n].frame_index for n in (E.PLANT_FOOT_CONTACT, E.RELEASE_ESTIMATED))
        for row in self.pose.body_relative[first:(first if last is None else max(first, last)) + 1]:
            a, b = row[LANDMARK_INDEX[f"{front}_ankle"]], row[LANDMARK_INDEX[f"{rear}_ankle"]]
            if a and b and None not in (a[1], b[1]) and b[1] - a[1] > self.rules.max_planted_foot_height:  # y is down
                return False
        return True

    def arm_lost_in_pull(self) -> bool:
        """If the hand is lost before the release, the true furthest point may be one of the lost frames."""
        a, b = self.events[E.MAX_REACH_BACK], self.events[E.RELEASE_ESTIMATED]
        return self.clear_share("throwing_wrist_forward", a, b) < self.rules.min_clear_share

    def gap(self, a: E, b: E) -> tuple[float, float, float]:
        """b - a in seconds, with the smallest and largest value the uncertainty allows."""
        x, y = self.events[a], self.events[b]
        return y.time_s - x.time_s, y.window_s[0] - x.window_s[1], y.window_s[1] - x.window_s[0]

    def clear_share(self, name: str, a: Event, b: Event) -> float:
        """Share of samples between two events in which the signal was clearly seen."""
        s = self.sig.time_series.get(name)
        if s is None or a.frame_index is None or b.frame_index is None:
            return 0.0
        seen = s.validity[a.frame_index:b.frame_index + 1]
        return sum(v == ValidityStatus.VALID for v in seen) / len(seen) if seen else 0.0

    def value(self, name: str, at: E) -> Optional[float]:
        """Series value at an event, only if it was clearly seen there."""
        s, f = self.sig.time_series.get(name), self.events[at].frame_index
        return s.values[f] if s is not None and f is not None and s.validity[f] == ValidityStatus.VALID else None

    def frames(self, *names: E) -> list[tuple[str, int]]:
        return [(_SHORT[n], self.events[n].frame_index) for n in names
                if n in self.events and self.events[n].frame_index is not None]


def _s(x: float) -> str:
    return f"{abs(x):.2f}".replace(".", ",") + " s"


def _release_after_plant(t: _Throw) -> Comment:
    pair = (E.PLANT_FOOT_CONTACT, E.RELEASE_ESTIMATED)
    base = dict(rule="release_after_plant", title="Soltar con el pie ya apoyado", sources=["innova_far"],
                why="Si sueltas mientras el pie delantero aún está cayendo, pierdes la fuerza de la cadera y de la pierna de atrás.",
                frames=t.frames(*pair))
    if why_not := t.problem(*pair):
        return Comment(verdict=Verdict.UNSURE, measured=why_not, **base)
    d, lo, hi = t.gap(*pair)
    if lo > 0:
        return Comment(verdict=Verdict.GOOD, measured=f"Apoyas el pie unos {_s(d)} antes de soltar.", **base)
    if hi < 0:
        return Comment(verdict=Verdict.IMPROVE, measured=f"Sueltas unos {_s(d)} antes de apoyar el pie.",
                       advice="Apoya primero el pie delantero; después empuja con la pierna de atrás, gira la cadera y suelta.", **base)
    return Comment(verdict=Verdict.UNSURE, measured="Apoyo y suelta están demasiado cerca para saber cuál va antes.", **base)


def _reach_peak_at_plant(t: _Throw) -> Comment:
    pair = (E.MAX_REACH_BACK, E.PLANT_FOOT_CONTACT)
    base = dict(rule="reach_peak_at_plant", title="Llegar atrás del todo al apoyar el pie", sources=["innova_far", "discount"],
                why="Así el tirón empieza con el pie firme y el cuerpo se mueve a la vez. No todos los entrenadores exigen que coincida exactamente.",
                frames=t.frames(*pair))
    if why_not := t.problem(*pair, E.RELEASE_ESTIMATED):
        return Comment(verdict=Verdict.UNSURE, measured=why_not, **base)
    if t.arm_lost_in_pull():
        return Comment(verdict=Verdict.UNSURE, measured=_ARM_LOST, **base)
    d, lo, hi = t.gap(*pair)
    tol = t.rules.reach_tolerance_s
    if abs(d) <= tol + 1e-9:
        return Comment(verdict=Verdict.GOOD, measured=f"Las dos cosas ocurren casi a la vez ({_s(d)} de diferencia).", **base)
    if lo > tol:
        return Comment(verdict=Verdict.IMPROVE, measured=f"El brazo llega atrás unos {_s(d)} antes de apoyar el pie.",
                       advice="Retrasa un poco el momento de llevar el disco atrás, para que el brazo llegue a su punto más lejano al apoyar el pie. "
                              "Practícalo despacio, con un solo paso.", **base)
    if hi < -tol:
        return Comment(verdict=Verdict.IMPROVE, measured=f"El brazo llega atrás unos {_s(d)} después de apoyar el pie.",
                       advice="Empieza un poco antes a llevar el disco atrás, para que el brazo ya haya llegado cuando apoyes el pie. "
                              "Practícalo despacio, con un solo paso.", **base)
    return Comment(verdict=Verdict.UNSURE, measured="Hay algo de diferencia, pero dentro del margen de error de la medida.", **base)


def _shoulder_turn(t: _Throw) -> Comment:
    base = dict(rule="shoulder_turn", title="Girar los hombros al llevar el disco atrás", sources=["discount"],
                why="El giro de hombros carga el tronco. De ahí sale buena parte de la fuerza, y evita abrirse demasiado pronto.",
                frames=t.frames(E.MAX_REACH_BACK))
    if t.sig.context.camera_view != CameraView.SIDE:
        return Comment(verdict=Verdict.UNSURE, measured="Solo se puede juzgar con la cámara de lado.", **base)
    if why_not := t.problem(E.MAX_REACH_BACK, E.RELEASE_ESTIMATED):
        return Comment(verdict=Verdict.UNSURE, measured=why_not, **base)
    if t.arm_lost_in_pull():
        return Comment(verdict=Verdict.UNSURE, measured=_ARM_LOST, **base)
    v = t.value("shoulder_line_forward", E.MAX_REACH_BACK)
    if v is None:
        return Comment(verdict=Verdict.UNSURE, measured="Los hombros no se ven bien en ese momento.", **base)
    if v <= t.rules.shoulders_turned:
        return Comment(verdict=Verdict.GOOD, measured="Con el brazo atrás, los hombros están girados y cerrados al objetivo.", **base)
    if v > t.rules.shoulders_open:
        return Comment(verdict=Verdict.IMPROVE, measured="Con el brazo atrás, los hombros siguen alineados con el objetivo, casi sin girar.",
                       advice="Al llevar el disco atrás, gira también los hombros y deja que la cabeza los acompañe, hasta dar casi la espalda al objetivo.", **base)
    return Comment(verdict=Verdict.UNSURE, measured="Los hombros giran a medias; no está lo bastante claro para opinar.", **base)


def _follow_through(t: _Throw) -> Comment:
    pair = (E.RELEASE_ESTIMATED, E.MAX_FOLLOW_THROUGH)
    base = dict(rule="follow_through", title="Acompañar el movimiento tras soltar", sources=["innova_errors"],
                why="Seguir moviendo el brazo después de soltar ayuda a que el disco no salga temblando.", frames=t.frames(*pair))
    if why_not := t.problem(*pair):
        return Comment(verdict=Verdict.UNSURE, measured=why_not, **base)
    v = t.value("throwing_wrist_forward", E.MAX_FOLLOW_THROUGH)
    if v is None:
        return Comment(verdict=Verdict.UNSURE, measured="La mano no se ve bien al final del movimiento.", **base)
    if v <= -t.rules.min_follow_through:
        return Comment(verdict=Verdict.GOOD, measured="El brazo sigue su recorrido y pasa al otro lado del cuerpo.", **base)
    # A short follow-through may also be a clip that ends early or a lost hand, so it is not called a fault.
    return Comment(verdict=Verdict.UNSURE, measured="No veo claro que el brazo pase al otro lado del cuerpo, pero puede que el vídeo no lo muestre.", **base)


_RULES = (_release_after_plant, _reach_peak_at_plant, _shoulder_turn, _follow_through)


def blocked(sig: MotionSignature, hand: Optional[HandednessCheck]) -> Optional[str]:
    """Reason to say nothing at all about this throw."""
    if hand is not None and hand.doubtful:
        return "Puede que la mano indicada no sea la que lanza. Hay que comprobarlo antes de dar consejos."
    doubts = {"uncertain_thrower", "no_clear_throw_movement"}
    if sig.quality is not None and any(w.code in doubts for w in sig.quality.warnings):
        return "No está claro a qué persona se ha medido."
    release = next((e for e in sig.events if e.name == E.RELEASE_ESTIMATED), None)
    if release is None or release.time_s is None:
        return "No he encontrado el lanzamiento en el vídeo."
    return None


def comment_on(sig: MotionSignature, pose: NormalizedPose, rules: Rules) -> list[Comment]:
    throw = _Throw(sig, pose, rules)
    return [rule(throw) for rule in _RULES]
