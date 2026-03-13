"""V4 pipeline: v3 retrieval stack with lazy search models and vLLM RAG."""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import torch
from qdrant_client import QdrantClient

from v1.asr import get_subtitles, map_text_to_scenes
from v1.bm25 import SimpleBM25
from v1.keyframes import extract_keyframes
from v1.scene import Scene, detect_scenes
from v2.embeddings import MultimodalEncoder, TextEncoder
from v2.reranker import VLReranker
from v3.embeddings import build_scene_multivectors
from v3.index import build_index
from v4.config import Config
from v4.rag import VLLMRAGGenerator


def _free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class Pipeline:
    """V4 pipeline orchestrator — v3 retrieval, lazy models, external vLLM RAG."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.scenes: list[Scene] = []
        self.text_encoder: TextEncoder | None = None
        self.mm_encoder: MultimodalEncoder | None = None
        self.reranker: VLReranker | None = None
        self.rag: VLLMRAGGenerator | None = None
        self.bm25: SimpleBM25 | None = None
        self.qdrant: QdrantClient | None = None
        self.text_vectors: np.ndarray = np.array([])
        self.multivecs: list[np.ndarray] = []

    def run(self) -> None:
        """Execute the full v4 indexing pipeline end-to-end."""
        cfg = self.cfg
        os.makedirs(f"{cfg.output_dir}/keyframes", exist_ok=True)

        print("\n=== Scene Detection ===")
        boundaries = detect_scenes(cfg.video_path, cfg.scene_detector, cfg.min_scene_len_sec, cfg.max_scene_len_sec)

        print("\n=== Keyframe Extraction ===")
        kf_dir = f"{cfg.output_dir}/keyframes"
        keyframe_paths = extract_keyframes(cfg.video_path, boundaries, kf_dir, cfg.keyframes_per_scene)

        print("\n=== ASR / Subtitles ===")
        sub_entries = get_subtitles(cfg.video_path, cfg.subtitle_path, cfg.gigaam_model_dir)
        scene_texts = map_text_to_scenes(sub_entries, boundaries)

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
            for i, (s, e) in enumerate(boundaries)
        ]
        print(f"\nScenes: {len(self.scenes)}, with text: {sum(1 for s in self.scenes if s.scene_text.strip())}")

        print("\n=== Text Embeddings (e5) ===")
        text_encoder = TextEncoder(cfg.text_model_name)
        texts_for_embed = [s.scene_text or "[no dialogue]" for s in self.scenes]
        self.text_vectors = text_encoder.encode_documents(texts_for_embed)
        text_dim = text_encoder.dim
        print(f"Text vectors: {self.text_vectors.shape}")

        print("\n=== Multivector Embeddings (Qwen3-VL, all keyframes) ===")
        mm_encoder = MultimodalEncoder(cfg.multimodal_model_name)
        self.multivecs = build_scene_multivectors(keyframe_paths, scene_texts, mm_encoder, cfg.max_keyframes_per_scene)
        mm_dim = mm_encoder.dim

        print("Freeing embedding encoder VRAM...")
        del mm_encoder
        _free_gpu()

        print("\n=== BM25 ===")
        self.bm25 = SimpleBM25()
        self.bm25.fit([s.scene_text for s in self.scenes])

        print("\n=== Qdrant Indexing (multivector) ===")
        self.qdrant = QdrantClient(":memory:")
        build_index(
            self.qdrant,
            cfg.collection_name,
            self.scenes,
            self.text_vectors,
            self.multivecs,
            self.bm25,
            text_dim,
            mm_dim,
            cfg.multivector_hnsw_m,
        )

        # Drop retrieval and reranker models after indexing; v4 reloads them lazily.
        del text_encoder
        self.text_encoder = None
        self.mm_encoder = None
        self.reranker = None
        self.rag = None
        _free_gpu()

        print("\n=== V4 Pipeline complete ===")
