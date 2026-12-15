"""Typed, versioned processing configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field

from .schemas.common import StrictModel

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class IngestionConfig(StrictModel):
    vfr_interval_cv_threshold: float = 0.05
    frame_count_tolerance: int = 2


class BlurConfig(StrictModel):
    analysis_width: int = 640
    n_samples: int = 30
    low_sharpness_threshold: float = 50.0


class QualityConfig(StrictModel):
    min_fps_critical: float = 24.0
    min_fps_recommended: float = 60.0
    min_short_side_px: int = 480
    min_duration_s: float = 1.0
    max_duration_s: float = 60.0
    blur: BlurConfig = Field(default_factory=BlurConfig)


class ProcessingConfig(StrictModel):
    config_version: str = "0.1.0"
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)

    def sha256(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[Path] = None, overrides: Optional[dict[str, Any]] = None) -> ProcessingConfig:
    """Load the default config, optionally layered with a user file and dict overrides."""
    data: dict[str, Any] = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()) or {}
    if path is not None:
        data = _deep_merge(data, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        data = _deep_merge(data, overrides)
    return ProcessingConfig.model_validate(data)
