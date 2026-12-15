"""Interface shared by heuristic and future learned segmenters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..schemas.features import FeatureSet
from ..schemas.provenance import ThrowContext
from ..schemas.segmentation import SegmentationResult


class Segmenter(ABC):
    name: str
    version: str

    @abstractmethod
    def segment(self, features: FeatureSet, context: ThrowContext) -> SegmentationResult:
        """Return every event and phase, using missing/not_applicable for what was not found."""
