"""Identity, context and provenance of a throw.

Player/session/source identifiers exist so that future dataset splits can be
made per player and per source, preventing leakage between train and test.
"""

from __future__ import annotations

from typing import Optional

from pydantic import Field

from .common import Approach, CameraView, Handedness, StrictModel, ThrowSubtype, ThrowType


class RecordingConditions(StrictModel):
    device: Optional[str] = None
    location: Optional[str] = None
    lighting: Optional[str] = None            # free text, e.g. "overcast", "direct sun"
    camera_distance_m: Optional[float] = None  # user-provided estimate only
    camera_height_m: Optional[float] = None
    tripod: Optional[bool] = None
    notes: Optional[str] = None


class Provenance(StrictModel):
    source: str = "user_upload"            # e.g. user_upload, coaching_session, public_video
    source_url: Optional[str] = None
    license: Optional[str] = None
    consent_obtained: Optional[bool] = None  # None = not recorded; never assume True
    usage_permissions: list[str] = Field(default_factory=list)  # e.g. ["analysis", "training"]
    collected_by: Optional[str] = None


class ThrowContext(StrictModel):
    """Manually supplied metadata (CLI / config). Unknowns stay unknown."""

    throw_id: str
    video_id: Optional[str] = None       # defaults to the video sha256 prefix
    session_id: Optional[str] = None
    player_id: Optional[str] = None      # pseudonymous; never a real name
    handedness: Handedness = Handedness.UNKNOWN
    camera_view: CameraView = CameraView.UNKNOWN
    throw_type: ThrowType = ThrowType.BACKHAND
    throw_subtype: ThrowSubtype = ThrowSubtype.UNKNOWN
    approach: Approach = Approach.UNKNOWN
    recording: RecordingConditions = Field(default_factory=RecordingConditions)
    provenance: Provenance = Field(default_factory=Provenance)
