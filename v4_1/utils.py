"""Small helpers shared across v4.1 modules."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence

import numpy as np


def combine_text_parts(parts: Iterable[str], sep: str = " ") -> str:
    """Join non-empty text fragments."""
    return sep.join(part.strip() for part in parts if part and part.strip())


def combine_retrieval_text(subtitle_text: str, ocr_text: str = "") -> str:
    """Build the final retrieval text used for e5/BM25."""
    sections = [subtitle_text.strip(), ocr_text.strip()]
    return "\n\n".join(section for section in sections if section)


def dedupe_adjacent_strings(values: Sequence[str]) -> list[str]:
    """Drop empty and adjacent-duplicate strings while preserving order."""
    result: list[str] = []
    last = ""
    for value in values:
        clean = value.strip()
        if not clean or clean == last:
            continue
        result.append(clean)
        last = clean
    return result


def normalize_vector(vec: np.ndarray | None) -> np.ndarray | None:
    """L2-normalize a vector when present."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        return None
    return arr / norm


def mean_normalized(vectors: Sequence[np.ndarray | None]) -> np.ndarray | None:
    """Mean-pool vectors and renormalize."""
    valid = [normalize_vector(vec) for vec in vectors if vec is not None]
    valid = [vec for vec in valid if vec is not None]
    if not valid:
        return None
    mean = np.mean(np.stack(valid), axis=0)
    return normalize_vector(mean)


def cosine_similarity(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    """Cosine similarity for normalized or raw vectors."""
    left_norm = normalize_vector(left)
    right_norm = normalize_vector(right)
    if left_norm is None or right_norm is None:
        return None
    return float(np.dot(left_norm, right_norm))


_TOKEN_RE = re.compile(r"[\w]+")


def jaccard_overlap(left: str, right: str) -> float | None:
    """Simple lexical overlap tie-breaker."""
    left_tokens = {token for token in _TOKEN_RE.findall(left.lower()) if len(token) > 1}
    right_tokens = {token for token in _TOKEN_RE.findall(right.lower()) if len(token) > 1}
    if not left_tokens or not right_tokens:
        return None
    inter = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return inter / union if union else None


def estimate_two_cluster_threshold(values: Sequence[float]) -> float | None:
    """Estimate a separation threshold for 1D similarities via tiny k-means."""
    if not values:
        return None

    arr = np.asarray(values, dtype=np.float32)
    if arr.size < 4:
        return float(np.median(arr))

    c1 = float(np.quantile(arr, 0.25))
    c2 = float(np.quantile(arr, 0.75))
    if math.isclose(c1, c2, abs_tol=1e-6):
        return float(np.median(arr))

    for _ in range(12):
        dist1 = np.abs(arr - c1)
        dist2 = np.abs(arr - c2)
        left_mask = dist1 <= dist2
        right_mask = ~left_mask
        if not left_mask.any() or not right_mask.any():
            return float(np.median(arr))
        next_c1 = float(arr[left_mask].mean())
        next_c2 = float(arr[right_mask].mean())
        if math.isclose(c1, next_c1, abs_tol=1e-4) and math.isclose(c2, next_c2, abs_tol=1e-4):
            break
        c1, c2 = next_c1, next_c2

    lo, hi = sorted((c1, c2))
    if math.isclose(lo, hi, abs_tol=0.02):
        return float(np.median(arr))
    return (lo + hi) / 2.0
