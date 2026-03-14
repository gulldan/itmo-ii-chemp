"""Persistence layer for the V5 baseline."""

from __future__ import annotations

import pickle

import numpy as np

from v5.contracts import FragmentRecord, SceneRecord
from v5.sparse import SparseBM25


def save_index(
    scenes: list[SceneRecord],
    fragments: list[FragmentRecord],
    fragment_text_vectors: np.ndarray,
    word_bm25: SparseBM25,
    char_bm25: SparseBM25,
    path: str,
) -> None:
    """Save all V5 retrieval artifacts into a pickle.

    Args:
        scenes: Coarse scene records.
        fragments: Fragment-level retrieval records.
        fragment_text_vectors: Dense embeddings for fragment text.
        word_bm25: Word-token BM25 encoder state.
        char_bm25: Character-trigram BM25 encoder state.
        path: Destination pickle path.
    """
    payload = {
        "version": "v5-fast",
        "scenes": scenes,
        "fragments": fragments,
        "fragment_text_vectors": fragment_text_vectors,
        "word_bm25": word_bm25,
        "char_bm25": char_bm25,
    }
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_index(
    path: str,
) -> tuple[list[SceneRecord], list[FragmentRecord], np.ndarray, SparseBM25, SparseBM25]:
    """Load all V5 retrieval artifacts from a pickle.

    Args:
        path: Serialized V5 index path.

    Returns:
        Scenes, fragments, dense vectors, and both sparse encoder states.
    """
    with open(path, "rb") as handle:
        payload = pickle.load(handle)  # noqa: S301

    return (
        payload["scenes"],
        payload["fragments"],
        payload["fragment_text_vectors"],
        payload["word_bm25"],
        payload["char_bm25"],
    )
