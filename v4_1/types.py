"""Data types for v4.1 scene-first retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from v4_1.utils import combine_retrieval_text


@dataclass
class ShotUnit:
    """One shot-like unit extracted from the initial PySceneDetect pass."""

    shot_id: str
    title_id: str
    start_ms: int
    end_ms: int
    keyframe_paths: list[str] = field(default_factory=list)
    subtitle_text: str = ""
    ocr_text: str = ""
    scene_group_id: str = ""
    text_asr_vec: np.ndarray | None = None
    appearance_vec: np.ndarray | None = None
    mm_pooled_vec: np.ndarray | None = None
    multivec: np.ndarray | None = None

    @property
    def duration_sec(self) -> float:
        """Shot duration in seconds."""
        return (self.end_ms - self.start_ms) / 1000.0

    @property
    def scene_text(self) -> str:
        """Combined retrieval text for this shot."""
        return combine_retrieval_text(self.subtitle_text, self.ocr_text)


@dataclass
class SceneGroup:
    """A grouped scene made from contiguous shots."""

    scene_id: str
    title_id: str
    start_ms: int
    end_ms: int
    shot_ids: list[str] = field(default_factory=list)
    keyframe_paths: list[str] = field(default_factory=list)
    subtitle_text: str = ""
    ocr_text: str = ""
    mm_pooled_vec: np.ndarray | None = None
    multivec: np.ndarray | None = None

    @property
    def duration_sec(self) -> float:
        """Scene duration in seconds."""
        return (self.end_ms - self.start_ms) / 1000.0

    @property
    def scene_text(self) -> str:
        """Combined retrieval text for this scene."""
        return combine_retrieval_text(self.subtitle_text, self.ocr_text)
