"""Does the throw fit the other hand better than the one the user gave?"""

from __future__ import annotations

from typing import Optional

from ..config import ProcessingConfig
from ..pipeline import features_from_pose
from ..pose.normalization import Direction
from ..schemas.common import Handedness
from ..schemas.features import FeatureSet
from ..schemas.pose import RawPose
from ..schemas.provenance import ThrowContext
from ..schemas.segmentation import HandednessCheck, SegmentationResult
from .heuristic import HeuristicSegmenter

_OTHER = {Handedness.RIGHT: Handedness.LEFT, Handedness.LEFT: Handedness.RIGHT}


def best_score(result: SegmentationResult) -> Optional[float]:
    """Score of the chosen release hypothesis: how well the event sequence fits. None if nothing fits."""
    return max((c["hypothesis_score"] for c in result.debug.get("release_candidates", []) if not c["re_extension"]),
               default=None)


def is_doubtful(given: Optional[float], other: Optional[float], min_score: float, margin: float) -> bool:
    return other is not None and other >= min_score and (given is None or other - given >= margin)


def check_handedness(raw: RawPose, context: ThrowContext, result: SegmentationResult, cfg: ProcessingConfig,
                     direction: Optional[Direction] = None) -> Optional[HandednessCheck]:
    """Segment again as if the other hand threw and compare the scores. ``result`` is never changed.

    ``direction`` is the throw direction if the user gave it; it holds for both hands. An estimated one
    depends on the hand, so it is estimated again. None if the hand is unknown.
    """
    if context.handedness not in _OTHER:
        return None
    swapped = context.model_copy(update={"handedness": _OTHER[context.handedness]})
    _, _, series = features_from_pose(raw, swapped, cfg, direction)
    other = best_score(HeuristicSegmenter(cfg.segmentation).segment(
        FeatureSet(source_video_sha256=raw.source_video_sha256, config_sha256=cfg.sha256(), series=series), swapped))
    given, s = best_score(result), cfg.segmentation
    return HandednessCheck(given=context.handedness, score_given=given, score_other=other,
                           doubtful=is_doubtful(given, other, s.other_hand_min_score, s.other_hand_margin))
