"""Save / load v2 index to disk."""

from __future__ import annotations

import os
import pickle
from dataclasses import asdict

import numpy as np

from v1.bm25 import SimpleBM25
from v1.scene import Scene


def save_index(
    scenes: list[Scene],
    text_vectors: np.ndarray,
    mm_vectors: np.ndarray,
    bm25: SimpleBM25,
    path: str,
) -> None:
    """Save v2 index artifacts to a pickle file.

    Args:
        scenes: Scene objects.
        text_vectors: e5 text embeddings.
        mm_vectors: Qwen3-VL multimodal embeddings.
        bm25: Fitted BM25.
        path: Output .pkl path.
    """
    with open(path, "wb") as f:
        pickle.dump(
            {"scenes": [asdict(s) for s in scenes], "tv": text_vectors, "mm": mm_vectors, "bm25": bm25, "version": 2},
            f,
        )
    print(f"Saved -> {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def load_index(path: str) -> tuple[list[Scene], np.ndarray, np.ndarray, SimpleBM25]:
    """Load v2 index artifacts from a pickle file.

    Args:
        path: Path to .pkl file.

    Returns:
        ``(scenes, text_vectors, mm_vectors, bm25)``.
    """
    with open(path, "rb") as f:
        d = pickle.load(f)  # noqa: S301
    sc = [Scene(**s) for s in d["scenes"]]
    print(f"Loaded {len(sc)} scenes from {path} (v{d.get('version', 1)})")
    return sc, d["tv"], d["mm"], d["bm25"]
