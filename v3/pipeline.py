"""V3 pipeline: v2 base + multivector (all keyframes per scene)."""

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
from v2.rag import RAGGenerator
from v2.reranker import VLReranker
from v3.config import Config
from v3.embeddings import build_scene_multivectors
from v3.index import build_index


def _free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class Pipeline:
    """V3 pipeline orchestrator — multivector.

    Attributes:
        cfg: V3 configuration.
        scenes: Indexed scene objects.
        text_encoder: e5 text encoder.
        mm_encoder: Qwen3-VL-Embedding multimodal encoder.
        reranker: Qwen3-VL-Reranker cross-encoder (optional).
        rag: RAG answer generator (optional).
        bm25: Fitted BM25.
        qdrant: Qdrant client.
        text_vectors: e5 embeddings.
        multivecs: List of per-scene multivector arrays.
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
        self.multivecs: list[np.ndarray] = []

    def run(self) -> None:
        """Execute the full v3 pipeline end-to-end."""
        cfg = self.cfg
        os.makedirs(f"{cfg.output_dir}/keyframes", exist_ok=True)

        # 1. Scene detection
        print("\n=== Scene Detection ===")
        boundaries = detect_scenes(cfg.video_path, cfg.scene_detector, cfg.min_scene_len_sec, cfg.max_scene_len_sec)

        # 2. Keyframes
        print("\n=== Keyframe Extraction ===")
        kf_dir = f"{cfg.output_dir}/keyframes"
        keyframe_paths = extract_keyframes(cfg.video_path, boundaries, kf_dir, cfg.keyframes_per_scene)

        # 3. ASR / Subtitles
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

        # 5. Text embeddings (e5)
        print("\n=== Text Embeddings (e5) ===")
        self.text_encoder = TextEncoder(cfg.text_model_name)
        texts_for_embed = [s.scene_text or "[no dialogue]" for s in self.scenes]
        self.text_vectors = self.text_encoder.encode_documents(texts_for_embed)
        print(f"Text vectors: {self.text_vectors.shape}")

        # 6. Multivector embeddings (ALL keyframes per scene) — NEW in v3
        print("\n=== Multivector Embeddings (Qwen3-VL, all keyframes) ===")
        mm_enc = MultimodalEncoder(cfg.multimodal_model_name)
        self.multivecs = build_scene_multivectors(keyframe_paths, scene_texts, mm_enc, cfg.max_keyframes_per_scene)
        mm_dim = mm_enc.dim

        # Free multimodal encoder for VRAM
        print("Freeing multimodal encoder VRAM...")
        del mm_enc
        _free_gpu()

        # 7. BM25
        print("\n=== BM25 ===")
        self.bm25 = SimpleBM25()
        self.bm25.fit([s.scene_text for s in self.scenes])

        # 8. Qdrant index with multivector
        print("\n=== Qdrant Indexing (multivector) ===")
        self.qdrant = QdrantClient(":memory:")
        build_index(
            self.qdrant,
            cfg.collection_name,
            self.scenes,
            self.text_vectors,
            self.multivecs,
            self.bm25,
            self.text_encoder.dim,
            mm_dim,
            cfg.multivector_hnsw_m,
        )

        # 9. Reranker
        if cfg.reranker_enabled:
            print("\n=== VL Reranker ===")
            self.reranker = VLReranker(cfg.reranker_model_name)

        # 10. RAG LLM
        print("\n=== RAG LLM ===")
        self.rag = RAGGenerator(cfg.llm_model_name, cfg.llm_max_new_tokens)

        # 11. Reload multimodal encoder for search
        print("\n=== Reloading multimodal encoder for search ===")
        self.mm_encoder = MultimodalEncoder(cfg.multimodal_model_name)

        print("\n=== V3 Pipeline complete ===")
