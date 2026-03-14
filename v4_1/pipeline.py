"""V4.1 pipeline: shot features, grouping, scene-first indexing."""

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
from v1.scene import detect_scenes
from v2.embeddings import MultimodalEncoder, TextEncoder
from v2.reranker import VLReranker
from v3.embeddings import build_scene_multivectors
from v4.rag import VLLMRAGGenerator
from v4_1.config import Config
from v4_1.grouping import BoundaryFeatures, group_shots_into_scenes
from v4_1.index import build_scene_index, build_shot_index
from v4_1.types import SceneGroup, ShotUnit
from v4_1.utils import mean_normalized


def _free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _encode_optional_documents(text_encoder: TextEncoder, texts: list[str]) -> list[np.ndarray | None]:
    non_empty_positions = [index for index, text in enumerate(texts) if text.strip()]
    if not non_empty_positions:
        return [None] * len(texts)

    encoded = text_encoder.encode_documents([texts[index] for index in non_empty_positions])
    output: list[np.ndarray | None] = [None] * len(texts)
    for offset, index in enumerate(non_empty_positions):
        output[index] = np.asarray(encoded[offset], dtype=np.float32)
    return output


def _sample_keyframes(keyframe_paths: list[str], n_frames: int) -> list[str]:
    """Pick evenly spaced keyframes from a shot."""
    if not keyframe_paths or n_frames <= 0:
        return []
    if len(keyframe_paths) <= n_frames:
        return list(keyframe_paths)
    positions = np.linspace(0, len(keyframe_paths) - 1, num=n_frames, dtype=int).tolist()
    return [keyframe_paths[index] for index in positions]


def _normalize_vector(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        return None
    return arr / norm


class Pipeline:
    """End-to-end v4.1 pipeline with scene-first retrieval artifacts."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.shots: list[ShotUnit] = []
        self.scenes: list[SceneGroup] = []
        self.boundary_features: list[BoundaryFeatures] = []
        self.merge_flags: list[bool] = []
        self.thresholds: dict[str, float] = {}

        self.text_encoder: TextEncoder | None = None
        self.mm_encoder: MultimodalEncoder | None = None
        self.reranker: VLReranker | None = None
        self.rag: VLLMRAGGenerator | None = None

        self.qdrant: QdrantClient | None = None
        self.shot_bm25: SimpleBM25 | None = None
        self.scene_bm25: SimpleBM25 | None = None
        self.shot_text_vectors: np.ndarray = np.array([])
        self.scene_text_vectors: np.ndarray = np.array([])
        self.shot_multivecs: list[np.ndarray] = []
        self.scene_multivecs: list[np.ndarray] = []

    def _build_shot_units(
        self,
        title_id: str,
        boundaries: list[tuple[int, int]],
        keyframe_paths: list[list[str]],
        shot_texts: list[str],
    ) -> None:
        self.shots = [
            ShotUnit(
                shot_id=f"{title_id}_sh{index:04d}",
                title_id=title_id,
                start_ms=start_ms,
                end_ms=end_ms,
                keyframe_paths=keyframe_paths[index],
                subtitle_text=shot_texts[index],
                ocr_text="",
            )
            for index, (start_ms, end_ms) in enumerate(boundaries)
        ]

    def _build_appearance_vectors(self, mm_encoder: MultimodalEncoder) -> None:
        cfg = self.cfg
        if not cfg.appearance_encoder_enabled or not self.shots:
            return
        for index, shot in enumerate(self.shots):
            sampled = _sample_keyframes(shot.keyframe_paths, cfg.appearance_frames_per_shot)
            vectors = [mm_encoder.encode_image(path) for path in sampled]
            if vectors:
                shot.appearance_vec = _normalize_vector(np.mean(np.stack(vectors), axis=0))
            else:
                shot.appearance_vec = None
            if (index + 1) % 50 == 0:
                print(f"  Appearance vectors: {index + 1}/{len(self.shots)}")

    def _build_shot_feature_vectors(
        self,
        text_encoder: TextEncoder,
        mm_encoder: MultimodalEncoder,
    ) -> tuple[int, int]:
        asr_vectors = _encode_optional_documents(text_encoder, [shot.subtitle_text for shot in self.shots])
        for shot, asr_vec in zip(self.shots, asr_vectors, strict=True):
            shot.text_asr_vec = asr_vec
        self._build_appearance_vectors(mm_encoder)

        self.shot_multivecs = build_scene_multivectors(
            [shot.keyframe_paths for shot in self.shots],
            [shot.subtitle_text for shot in self.shots],
            mm_encoder,
            self.cfg.max_keyframes_per_scene,
        )
        for shot, multivec in zip(self.shots, self.shot_multivecs, strict=True):
            shot.multivec = multivec.astype(np.float32)
            shot.mm_pooled_vec = mean_normalized(list(shot.multivec))

        return text_encoder.dim, mm_encoder.dim

    def _build_scene_feature_vectors(self, text_encoder: TextEncoder, mm_dim: int) -> int:
        if not self.scenes:
            self.scene_multivecs = []
            self.scene_text_vectors = np.zeros((0, text_encoder.dim), dtype=np.float32)
            return text_encoder.dim

        self.scene_text_vectors = np.asarray(
            text_encoder.encode_documents([scene.scene_text or "[no dialogue]" for scene in self.scenes]),
            dtype=np.float32,
        )
        self.scene_multivecs = []
        for scene in self.scenes:
            if scene.multivec is not None and scene.multivec.size:
                self.scene_multivecs.append(scene.multivec.astype(np.float32))
            else:
                self.scene_multivecs.append(np.zeros((1, mm_dim), dtype=np.float32))
        return text_encoder.dim

    def build_qdrant(self, text_dim: int, mm_dim: int) -> None:
        """Rebuild in-memory Qdrant collections from current artifacts."""
        if self.scene_bm25 is None or self.shot_bm25 is None:
            raise RuntimeError("BM25 models are not initialized.")

        self.qdrant = QdrantClient(":memory:")
        build_scene_index(
            self.qdrant,
            self.cfg,
            self.scenes,
            self.scene_text_vectors,
            self.scene_multivecs,
            self.scene_bm25,
            text_dim,
            mm_dim,
        )
        build_shot_index(
            self.qdrant,
            self.cfg,
            self.shots,
            self.shot_text_vectors,
            self.shot_multivecs,
            self.shot_bm25,
            text_dim,
            mm_dim,
        )

    def run(self) -> None:
        """Execute the full v4.1 indexing pipeline."""
        cfg = self.cfg
        os.makedirs(f"{cfg.output_dir}/keyframes", exist_ok=True)

        print("\n=== Shot Detection ===")
        boundaries = detect_scenes(cfg.video_path, cfg.scene_detector, cfg.min_scene_len_sec, cfg.max_scene_len_sec)

        print("\n=== Keyframe Extraction ===")
        keyframe_dir = f"{cfg.output_dir}/keyframes"
        keyframe_paths = extract_keyframes(cfg.video_path, boundaries, keyframe_dir, cfg.keyframes_per_scene)

        print("\n=== ASR / Subtitles ===")
        subtitle_entries = get_subtitles(cfg.video_path, cfg.subtitle_path, cfg.gigaam_model_dir)
        shot_texts = map_text_to_scenes(subtitle_entries, boundaries)

        title_id = Path(cfg.video_path).stem
        self._build_shot_units(title_id, boundaries, keyframe_paths, shot_texts)
        print(f"\nShots: {len(self.shots)}, with text: {sum(1 for shot in self.shots if shot.scene_text.strip())}")

        print("\n=== Text Embeddings (e5) ===")
        text_encoder = TextEncoder(cfg.text_model_name)

        print("\n=== Qwen3-VL Embeddings (appearance image-only + multivector image+ASR) ===")
        mm_encoder = MultimodalEncoder(cfg.multimodal_model_name)
        text_dim, mm_dim = self._build_shot_feature_vectors(text_encoder, mm_encoder)

        print("\n=== Scene Grouping ===")
        self.scenes, self.thresholds, self.boundary_features, self.merge_flags = group_shots_into_scenes(self.shots, cfg)
        print(f"Grouped {len(self.shots)} shots into {len(self.scenes)} scenes")
        print(f"Thresholds: {self.thresholds}")

        print("\n=== Scene / Shot Retrieval Text ===")
        self.shot_text_vectors = np.asarray(
            text_encoder.encode_documents([shot.scene_text or "[no dialogue]" for shot in self.shots]),
            dtype=np.float32,
        )
        self._build_scene_feature_vectors(text_encoder, mm_dim)

        print("\n=== BM25 ===")
        self.shot_bm25 = SimpleBM25()
        self.shot_bm25.fit([shot.scene_text for shot in self.shots])
        self.scene_bm25 = SimpleBM25()
        self.scene_bm25.fit([scene.scene_text for scene in self.scenes])

        print("\n=== Qdrant Indexing ===")
        self.build_qdrant(text_dim, mm_dim)

        del text_encoder
        del mm_encoder
        self.text_encoder = None
        self.mm_encoder = None
        self.reranker = None
        self.rag = None
        _free_gpu()
        print("\n=== V4.1 Pipeline complete ===")
