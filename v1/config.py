"""Central pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    """Central pipeline configuration.

    Attributes:
        video_path: Path to the video file.
        subtitle_path: Path to SRT/VTT. None triggers ASR.
        output_dir: Directory for artifacts (keyframes, index).
        scene_detector: Detector type: adaptive | content | threshold.
        min_scene_len_sec: Minimum scene duration (seconds).
        max_scene_len_sec: Maximum scene duration (long scenes are split).
        keyframes_per_scene: Number of keyframes per scene.
        text_model_name: HF ID of the text embedding model.
        visual_model_name: HF ID of the visual embedding model.
        collection_name: Qdrant collection name.
        search_limit: Number of search results.
        prefetch_limit: Prefetch pool size per branch.
        gigaam_model_dir: Directory for GigaAM model files.
    """

    video_path: str = "./dataset/Vremya.Schastlivyh.2026.WEB-DLRip.ExKinoRay/Vremya.Schastlivyh.S01E01.avi"
    subtitle_path: str | None = None
    output_dir: str = "./output"

    scene_detector: str = "adaptive"
    min_scene_len_sec: float = 5.0
    max_scene_len_sec: float = 45.0
    keyframes_per_scene: int = 3

    text_model_name: str = "intfloat/multilingual-e5-large-instruct"
    visual_model_name: str = "google/siglip2-base-patch16-224"

    collection_name: str = "scenes"
    search_limit: int = 10
    prefetch_limit: int = 100

    gigaam_model_dir: str = "./gigaam_v3"
