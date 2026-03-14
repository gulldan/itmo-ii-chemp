"""Persistence layer for the V5 baseline."""

from __future__ import annotations

import os
import pickle
import time

import numpy as np
from loguru import logger

from v5.contracts import FragmentRecord, SceneRecord
from v5.sparse import SparseBM25


def save_index(
    scenes: list[SceneRecord],
    fragments: list[FragmentRecord],
    scene_text_vectors: np.ndarray,
    fragment_text_vectors: np.ndarray,
    word_bm25: SparseBM25,
    char_bm25: SparseBM25,
    path: str,
) -> None:
    """Save all V5 retrieval artifacts into a pickle.

    Args:
        scenes: Coarse scene records.
        fragments: Fragment-level retrieval records.
        scene_text_vectors: Dense embeddings for scene text.
        fragment_text_vectors: Dense embeddings for fragment text.
        word_bm25: Word-token BM25 encoder state.
        char_bm25: Character-trigram BM25 encoder state.
        path: Destination pickle path.
    """
    t0 = time.perf_counter()
    payload = {
        "version": "v5-fast",
        "scenes": scenes,
        "fragments": fragments,
        "scene_text_vectors": scene_text_vectors,
        "fragment_text_vectors": fragment_text_vectors,
        "word_bm25": word_bm25,
        "char_bm25": char_bm25,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    logger.info("save_index: {:.2f}s, {:.1f} MB -> {}", time.perf_counter() - t0, size_mb, path)


def load_index(
    path: str,
) -> tuple[list[SceneRecord], list[FragmentRecord], np.ndarray, np.ndarray, SparseBM25, SparseBM25]:
    """Load all V5 retrieval artifacts from a pickle.

    Args:
        path: Serialized V5 index path.

    Returns:
        Scenes, fragments, scene vectors, fragment vectors, and both sparse encoder states.
    """
    t0 = time.perf_counter()
    with open(path, "rb") as handle:
        payload = pickle.load(handle)  # noqa: S301

    scenes = payload["scenes"]
    fragments = payload["fragments"]
    scene_vectors = payload.get("scene_text_vectors", np.array([], dtype=np.float32))
    vectors = payload["fragment_text_vectors"]
    logger.info(
        "load_index: {:.2f}s, {} scenes, {} fragments, scene_vectors={}, fragment_vectors={} -> {}",
        time.perf_counter() - t0,
        len(scenes),
        len(fragments),
        scene_vectors.shape,
        vectors.shape,
        path,
    )

    return (
        scenes,
        fragments,
        scene_vectors,
        vectors,
        payload["word_bm25"],
        payload["char_bm25"],
    )
