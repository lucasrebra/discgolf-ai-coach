"""Interface shared by heuristic and future learned segmenters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..schemas.features import FeatureSet
from ..schemas.provenance import ThrowContext
from ..schemas.segmentation import EventName as E, PhaseName as P, SegmentationResult

# Phases that are exactly the interval between two events.
PHASE_BOUNDS: dict[P, tuple[E, E]] = {
    P.REACH_BACK: (E.REACH_BACK_START, E.MAX_REACH_BACK),
    P.PLANT: (E.PLANT_FOOT_CONTACT, E.RELEASE_ESTIMATED),
    P.PULL_THROUGH: (E.MAX_REACH_BACK, E.RELEASE_ESTIMATED),
    P.FOLLOW_THROUGH: (E.RELEASE_ESTIMATED, E.MAX_FOLLOW_THROUGH),
    P.RECOVERY: (E.MAX_FOLLOW_THROUGH, E.MOVEMENT_END),
}


class Segmenter(ABC):
    name: str
    version: str

    @abstractmethod
    def segment(self, features: FeatureSet, context: ThrowContext) -> SegmentationResult:
        """Return every event and phase, using missing/not_applicable for what was not found."""
