"""Persistence layer for the V5 baseline."""

from __future__ import annotations

import os
import pickle
import time

import numpy as np
from loguru import logger

from v5.auxiliary_retrieval import MemoryArtifacts, OcrArtifacts
from v5.contracts import FragmentRecord, SceneRecord
from v5.learned_fusion import LearnedFusionArtifacts
from v5.sparse import SparseBM25
from v5.topic_router import TopicRouterArtifacts


def save_index(  # noqa: PLR0913
    scenes: list[SceneRecord],
    fragments: list[FragmentRecord],
    scene_text_vectors: np.ndarray,
    fragment_text_vectors: np.ndarray,
    fragment_visual_vectors: np.ndarray,
    word_bm25: SparseBM25,
    char_bm25: SparseBM25,
    memory_artifacts: MemoryArtifacts | None,
    topic_router_artifacts: TopicRouterArtifacts | None,
    ocr_artifacts: OcrArtifacts | None,
    learned_fusion_artifacts: LearnedFusionArtifacts | None,
    path: str,
) -> None:
    """Save all V5 retrieval artifacts into a pickle.

    Args:
        scenes: Coarse scene records.
        fragments: Fragment-level retrieval records.
        scene_text_vectors: Dense embeddings for scene text.
        fragment_text_vectors: Dense embeddings for fragment text.
        fragment_visual_vectors: Dense visual fragment embeddings aligned with ``fragments``.
        word_bm25: Word-token BM25 encoder state.
        char_bm25: Character-trigram BM25 encoder state.
        memory_artifacts: Optional auxiliary memory-retrieval payload.
        topic_router_artifacts: Optional standalone topic-router payload.
        ocr_artifacts: Optional OCR lexical payload.
        learned_fusion_artifacts: Optional learned evidence-fusion model.
        path: Destination pickle path.
    """
    t0 = time.perf_counter()
    payload = {
        "version": "v5-fast",
        "scenes": scenes,
        "fragments": fragments,
        "scene_text_vectors": scene_text_vectors,
        "fragment_text_vectors": fragment_text_vectors,
        "fragment_visual_vectors": fragment_visual_vectors,
        "word_bm25": word_bm25,
        "char_bm25": char_bm25,
        "memory_artifacts": memory_artifacts,
        "topic_router_artifacts": topic_router_artifacts,
        "ocr_artifacts": ocr_artifacts,
        "learned_fusion_artifacts": learned_fusion_artifacts,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info("save_index: {:.2f}s, {:.1f} MB -> {}", time.perf_counter() - t0, size_mb, path)


def load_index(
    path: str,
) -> tuple[
    list[SceneRecord],
    list[FragmentRecord],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    SparseBM25,
    SparseBM25,
    MemoryArtifacts | None,
    TopicRouterArtifacts | None,
    OcrArtifacts | None,
    LearnedFusionArtifacts | None,
]:
    """Load all V5 retrieval artifacts from a pickle.

    Args:
        path: Serialized V5 index path.

    Returns:
        Scenes, fragments, scene vectors, text fragment vectors, visual fragment vectors,
        both sparse encoder states, and optional auxiliary retrieval payloads.
    """
    t0 = time.perf_counter()
    with open(path, "rb") as handle:
        payload = pickle.load(handle)  # noqa: S301

    scenes = payload["scenes"]
    fragments = payload["fragments"]
    scene_vectors = payload.get("scene_text_vectors", np.array([], dtype=np.float32))
    vectors = payload["fragment_text_vectors"]
    visual_vectors = payload.get("fragment_visual_vectors", np.array([], dtype=np.float32))
    logger.info(
        "load_index: {:.2f}s, {} scenes, {} fragments, scene_vectors={}, fragment_vectors={}, visual_vectors={} -> {}",
        time.perf_counter() - t0,
        len(scenes),
        len(fragments),
        scene_vectors.shape,
        vectors.shape,
        visual_vectors.shape,
        path,
    )

    return (
        scenes,
        fragments,
        scene_vectors,
        vectors,
        visual_vectors,
        payload["word_bm25"],
        payload["char_bm25"],
        payload.get("memory_artifacts"),
        payload.get("topic_router_artifacts"),
        payload.get("ocr_artifacts"),
        payload.get("learned_fusion_artifacts"),
    )
