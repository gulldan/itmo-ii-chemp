"""Full pipeline: video -> scene detection -> embeddings -> Qdrant index."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from v1.asr import get_subtitles, map_text_to_scenes
from v1.bm25 import SimpleBM25
from v1.config import Config
from v1.embeddings import TextEncoder, VisualEncoder, build_scene_visual_vectors
from v1.index import build_index
from v1.keyframes import extract_keyframes
from v1.scene import Scene, detect_scenes


class Pipeline:
    """Orchestrates the full video -> indexed scenes pipeline.

    Attributes:
        cfg: Pipeline configuration.
        scenes: Indexed scene objects.
        text_encoder: Text embedding model.
        visual_encoder: Visual embedding model.
        bm25: Fitted BM25 instance.
        qdrant: Qdrant client.
        text_vectors: Dense text embeddings.
        visual_vectors: Dense visual embeddings.
    """

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.scenes: list[Scene] = []
        self.text_encoder: TextEncoder | None = None
        self.visual_encoder: VisualEncoder | None = None
        self.bm25: SimpleBM25 | None = None
        self.qdrant: QdrantClient | None = None
        self.text_vectors: np.ndarray = np.array([])
        self.visual_vectors: np.ndarray = np.array([])

    def run(self) -> None:
        """Execute the full pipeline end-to-end."""
        cfg = self.cfg
        os.makedirs(f"{cfg.output_dir}/keyframes", exist_ok=True)

        # 1. Scene detection
        print("\n=== Scene Detection ===")
        scene_boundaries = detect_scenes(cfg.video_path, cfg.scene_detector, cfg.min_scene_len_sec, cfg.max_scene_len_sec)

        # 2. Keyframes
        print("\n=== Keyframe Extraction ===")
        kf_dir = f"{cfg.output_dir}/keyframes"
        keyframe_paths = extract_keyframes(cfg.video_path, scene_boundaries, kf_dir, cfg.keyframes_per_scene)

        # 3. ASR / Subtitles
        print("\n=== ASR / Subtitles ===")
        sub_entries = get_subtitles(cfg.video_path, cfg.subtitle_path, cfg.gigaam_model_dir)
        scene_texts = map_text_to_scenes(sub_entries, scene_boundaries)

        # 4. Build Scene objects
        title_id = Path(cfg.video_path).stem
        self.scenes = [
            Scene(
                scene_id=f"{title_id}_s{i:04d}",
                title_id=title_id,
                start_ms=s,
                end_ms=e,
                keyframe_paths=keyframe_paths[i],
                subtitle_text=scene_texts[i],
                ocr_text="",
            )
            for i, (s, e) in enumerate(scene_boundaries)
        ]
        print(f"\nScenes: {len(self.scenes)}, with text: {sum(1 for s in self.scenes if s.scene_text.strip())}")

        # 5. Text embeddings
        print("\n=== Text Embeddings ===")
        self.text_encoder = TextEncoder(cfg.text_model_name)
        texts_for_embed = [s.scene_text or "[no dialogue]" for s in self.scenes]
        self.text_vectors = self.text_encoder.encode_documents(texts_for_embed)
        print(f"Text vectors: {self.text_vectors.shape}")

        # 6. Visual embeddings
        print("\n=== Visual Embeddings ===")
        self.visual_encoder = VisualEncoder(cfg.visual_model_name)
        self.visual_vectors = build_scene_visual_vectors(keyframe_paths, self.visual_encoder)

        # 7. BM25
        print("\n=== BM25 ===")
        self.bm25 = SimpleBM25()
        self.bm25.fit([s.scene_text for s in self.scenes])

        # 8. Qdrant index
        print("\n=== Qdrant Indexing ===")
        self.qdrant = QdrantClient(":memory:")
        build_index(
            self.qdrant,
            cfg.collection_name,
            self.scenes,
            self.text_vectors,
            self.visual_vectors,
            self.bm25,
            self.text_encoder.dim,
            self.visual_encoder.dim,
        )

        print("\n=== Pipeline complete ===")
