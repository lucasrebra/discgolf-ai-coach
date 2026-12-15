"""Compare predictions with manual annotations.

Counts are always reported next to errors, because a handful of throws cannot
support a percentage. Labels marked uncertain are left out of the error statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from ..schemas.annotation import ManualAnnotation
from ..schemas.common import StrictModel
from ..schemas.segmentation import EventName, PhaseName, PredictedEvents, PredictedPhases
from ..segmentation import PHASE_BOUNDS

DEFAULT_EVALUATION_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "evaluation.yaml"


class EvaluationConfig(StrictModel):
    tolerances_s: list[float]
    development_videos_sha256: list[str] = []


def load_evaluation_config(path: Optional[Path] = None) -> EvaluationConfig:
    return EvaluationConfig.model_validate(yaml.safe_load((path or DEFAULT_EVALUATION_CONFIG).read_text()))


@dataclass(frozen=True)
class ThrowPair:
    throw_id: str
    frame_interval_s: float
    annotation: ManualAnnotation
    events: PredictedEvents
    phases: PredictedPhases
    player_id: Optional[str] = None


def _event_stats(name: EventName, pairs: list[ThrowPair], tolerances: list[float]) -> dict[str, Any]:
    n = dict(found=0, missed=0, false_alarm=0, correctly_absent=0, uncertain_label=0, not_labelled=0)
    errors, inside, confidence = [], [], []
    for p in pairs:
        label = next((e for e in p.annotation.events if e.name == name), None)
        pred = next(e for e in p.events.events if e.name == name)
        if label is None or (label.time_s is None and not label.absent):
            n["not_labelled"] += 1
        elif label.uncertain:
            n["uncertain_label"] += 1
        elif label.absent:
            n["correctly_absent" if pred.time_s is None else "false_alarm"] += 1
        elif pred.time_s is None:
            n["missed"] += 1
        else:
            assert label.time_s is not None
            n["found"] += 1
            errors.append(pred.time_s - label.time_s)
            confidence.append(pred.confidence)
            if pred.window_s is not None:
                inside.append(pred.window_s[0] - 1e-9 <= label.time_s <= pred.window_s[1] + 1e-9)
    out: dict[str, Any] = {**n, "errors_s": [round(e, 4) for e in errors], "confidences": confidence}
    if errors:
        e = np.asarray(errors)
        out.update(median_error_s=float(np.median(e)), mean_absolute_error_s=float(np.abs(e).mean()),
                   max_absolute_error_s=float(np.abs(e).max()), label_inside_window=int(sum(inside)),
                   within_tolerance={f"{t:g}": int((np.abs(e) <= t + 1e-9).sum()) for t in tolerances})
    return out


def _annotated_phase(ann: ManualAnnotation, name: PhaseName) -> tuple[str, Optional[tuple[float, float]]]:
    """('span', interval), ('absent', None) or ('unknown', None)."""
    direct = next((p for p in ann.phases if p.name == name), None)
    if direct is not None:
        if direct.uncertain:
            return "unknown", None
        if direct.absent:
            return "absent", None
        if direct.start_s is not None and direct.end_s is not None:
            return "span", (direct.start_s, direct.end_s)
        return "unknown", None
    if name not in PHASE_BOUNDS:
        return "unknown", None
    ends = [next((e for e in ann.events if e.name == b), None) for b in PHASE_BOUNDS[name]]
    if any(e is None or e.uncertain for e in ends):
        return "unknown", None
    if any(e.absent for e in ends if e):
        return "absent", None
    times = [e.time_s for e in ends if e and e.time_s is not None]
    return ("span", (times[0], times[1])) if len(times) == 2 and times[1] > times[0] else ("unknown", None)


def interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def _phase_stats(name: PhaseName, pairs: list[ThrowPair]) -> dict[str, Any]:
    n = dict(found=0, missed=0, false_alarm=0, correctly_absent=0, not_labelled=0)
    ious = []
    for p in pairs:
        kind, span = _annotated_phase(p.annotation, name)
        pred = next(x for x in p.phases.phases if x.name == name)
        located = pred.start_s is not None and pred.end_s is not None
        if kind == "unknown":
            n["not_labelled"] += 1
        elif kind == "absent":
            n["false_alarm" if located else "correctly_absent"] += 1
        elif not located:
            n["missed"] += 1
        else:
            assert span is not None and pred.start_s is not None and pred.end_s is not None
            n["found"] += 1
            ious.append(interval_iou((pred.start_s, pred.end_s), span))
    return {**n, "ious": [round(i, 4) for i in ious], "mean_iou": float(np.mean(ious)) if ious else None}


def _group(pairs: list[ThrowPair], cfg: EvaluationConfig) -> dict[str, Any]:
    return {
        "n_throws": len(pairs),
        "throw_ids": [p.throw_id for p in pairs],
        "n_players": len({p.player_id for p in pairs if p.player_id}) or None,
        "n_labelled_after_seeing_predictions": sum(p.annotation.based_on_prediction is not None for p in pairs),
        "coarsest_frame_interval_s": max(p.frame_interval_s for p in pairs),
        "events": {n.value: _event_stats(n, pairs, cfg.tolerances_s) for n in EventName},
        "phases": {n.value: _phase_stats(n, pairs) for n in PhaseName},
    }


def evaluate(pairs: list[ThrowPair], cfg: EvaluationConfig) -> dict[str, Any]:
    """Separate statistics for new videos and for those used during development. None = no throws."""
    dev = set(cfg.development_videos_sha256)
    groups = {"new_videos": [p for p in pairs if p.events.source_video_sha256 not in dev],
              "development_videos": [p for p in pairs if p.events.source_video_sha256 in dev]}
    return {"tolerances_s": cfg.tolerances_s,
            "segmenters": sorted({f"{p.events.segmenter} {p.events.segmenter_version}" for p in pairs}),
            "config_sha256": sorted({p.events.config_sha256 for p in pairs}),
            **{k: _group(v, cfg) if v else None for k, v in groups.items()}}
