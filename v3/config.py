"""V3 pipeline configuration — multivector extension."""

from __future__ import annotations

from dataclasses import dataclass

from v2.config import Config as V2Config


@dataclass
class Config(V2Config):
    """V3 config — extends V2 with multivector settings.

    Attributes:
        max_keyframes_per_scene: Max keyframes to encode per scene for multivector.
        multivector_hnsw_m: HNSW m parameter for multivector field (0 = disabled, rerank-only).
    """

    max_keyframes_per_scene: int = 5
    multivector_hnsw_m: int = 16
