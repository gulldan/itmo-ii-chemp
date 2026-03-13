"""V4 persistence — save/load multivector index artifacts."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from v1.bm25 import SimpleBM25
    from v1.scene import Scene


def save_index(
    scenes: list[Scene],
    text_vectors: np.ndarray,
    multivecs: list[np.ndarray],
    bm25: SimpleBM25,
    path: str,
) -> None:
    """Save v4 index to pickle."""
    data = {
        "version": "v4",
        "scenes": scenes,
        "text_vectors": text_vectors,
        "multivecs": multivecs,
        "bm25": bm25,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    total_kf = sum(mv.shape[0] for mv in multivecs)
    print(f"Saved v4 index: {len(scenes)} scenes, {total_kf} keyframe vectors -> {path}")


def load_index(path: str) -> tuple[list[Scene], np.ndarray, list[np.ndarray], SimpleBM25]:
    """Load v4 index from pickle."""
    with open(path, "rb") as f:
        data = pickle.load(f)  # noqa: S301

    version = data.get("version", "v4")
    print(f"Loaded {len(data['scenes'])} scenes from {path} ({version})")
    return data["scenes"], data["text_vectors"], data["multivecs"], data["bm25"]
