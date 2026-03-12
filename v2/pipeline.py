"""V2 pipeline: v1 base + Qwen3-VL-Embedding + VL reranker + RAG LLM."""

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
from v2.config import Config
from v2.embeddings import MultimodalEncoder, TextEncoder, build_scene_multimodal_vectors
from v2.index import build_index
from v2.rag import RAGGenerator
from v2.reranker import VLReranker


def _free_gpu() -> None:
    """Force garbage collection and free CUDA cache."""
    gc.collect()
    torch.cuda.empty_cache()


class Pipeline:
    """V2 pipeline orchestrator.

    Attributes:
        cfg: V2 configuration.
        scenes: Indexed scene objects.
        text_encoder: e5 text encoder.
        mm_encoder: Qwen3-VL-Embedding multimodal encoder.
        reranker: Qwen3-VL-Reranker cross-encoder (optional).
        rag: RAG answer generator (optional).
        bm25: Fitted BM25.
        qdrant: Qdrant client.
        text_vectors: e5 embeddings.
        mm_vectors: Qwen3-VL-Embedding vectors.
    """

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.scenes: list[Scene] = []
        self.text_encoder: TextEncoder | None = None
        self.mm_encoder: MultimodalEncoder | None = None
        self.reranker: VLReranker | None = None
        self.rag: RAGGenerator | None = None
        self.bm25: SimpleBM25 | None = None
        self.qdrant: QdrantClient | None = None
        self.text_vectors: np.ndarray = np.array([])
        self.mm_vectors: np.ndarray = np.array([])

    def run(self) -> None:
        """Execute the full v2 pipeline end-to-end."""
        cfg = self.cfg
        os.makedirs(f"{cfg.output_dir}/keyframes", exist_ok=True)

        # 1. Scene detection (from v1)
        print("\n=== Scene Detection ===")
        boundaries = detect_scenes(cfg.video_path, cfg.scene_detector, cfg.min_scene_len_sec, cfg.max_scene_len_sec)

        # 2. Keyframes (from v1)
        print("\n=== Keyframe Extraction ===")
        kf_dir = f"{cfg.output_dir}/keyframes"
        keyframe_paths = extract_keyframes(cfg.video_path, boundaries, kf_dir, cfg.keyframes_per_scene)

        # 3. ASR / Subtitles (from v1)
        print("\n=== ASR / Subtitles ===")
        sub_entries = get_subtitles(cfg.video_path, cfg.subtitle_path, cfg.gigaam_model_dir)
        scene_texts = map_text_to_scenes(sub_entries, boundaries)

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
            for i, (s, e) in enumerate(boundaries)
        ]
        print(f"\nScenes: {len(self.scenes)}, with text: {sum(1 for s in self.scenes if s.scene_text.strip())}")

        # 5. Text embeddings (e5, from v1)
        print("\n=== Text Embeddings (e5) ===")
        self.text_encoder = TextEncoder(cfg.text_model_name)
        texts_for_embed = [s.scene_text or "[no dialogue]" for s in self.scenes]
        self.text_vectors = self.text_encoder.encode_documents(texts_for_embed)
        print(f"Text vectors: {self.text_vectors.shape}")

        # 6. Multimodal embeddings (Qwen3-VL-Embedding-2B) — NEW in v2
        print("\n=== Multimodal Embeddings (Qwen3-VL) ===")
        mm_enc = MultimodalEncoder(cfg.multimodal_model_name)
        self.mm_vectors = build_scene_multimodal_vectors(keyframe_paths, scene_texts, mm_enc)
        mm_dim = mm_enc.dim

        # Free multimodal encoder to make room for reranker + RAG LLM
        print("Freeing multimodal encoder VRAM...")
        del mm_enc
        _free_gpu()

        # 7. BM25 (from v1)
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
            self.mm_vectors,
            self.bm25,
            self.text_encoder.dim,
            mm_dim,
        )

        # 9. Reranker (Qwen3-VL-Reranker-2B) — NEW in v2
        if cfg.reranker_enabled:
            print("\n=== VL Reranker ===")
            self.reranker = VLReranker(cfg.reranker_model_name)

        # 10. RAG LLM — NEW in v2
        print("\n=== RAG LLM ===")
        self.rag = RAGGenerator(cfg.llm_model_name, cfg.llm_max_new_tokens)

        # 11. Reload multimodal encoder for search queries (lightweight — only query encoding needed)
        print("\n=== Reloading multimodal encoder for search ===")
        self.mm_encoder = MultimodalEncoder(cfg.multimodal_model_name)

        print("\n=== V2 Pipeline complete ===")
