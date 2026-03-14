"""V4.1 config: scene-first retrieval with dual Qwen3-VL channels."""

from __future__ import annotations

from dataclasses import dataclass

from v4.config import Config as V4Config


@dataclass
class Config(V4Config):
    """Configuration for scene grouping and scene-first retrieval."""

    appearance_encoder_enabled: bool = True
    appearance_frames_per_shot: int = 3

    scene_collection_name: str = "scene_groups"
    shot_collection_name: str = "shots"
    scene_search_limit: int = 5
    supporting_shot_limit: int = 3

    scene_boundary_window: int = 2
    scene_merge_min_votes: int = 2
    scene_postmerge_singleton_fix: bool = True
    scene_group_max_duration_sec: float | None = None

    scene_threshold_asr: float | None = None
    scene_threshold_appearance: float | None = None
    scene_threshold_mm: float | None = None
