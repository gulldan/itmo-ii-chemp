"""MomentSeeker-style evaluation for video retrieval."""

from __future__ import annotations

from collections.abc import Callable
from typing import Sequence

import numpy as np


def _hit_overlaps(hit: dict, gt_start: int, gt_end: int) -> bool:
    """Check if a hit's time range overlaps with ground truth."""
    return max(hit["start_ms"], gt_start) < min(hit["end_ms"], gt_end)


def recall_at_k(
    hits: Sequence[dict],
    gt_start: int,
    gt_end: int,
    k: int,
) -> float:
    """Recall@K: 1 if any of top-K hits overlap with ground truth, else 0.

    Args:
        hits: Ranked search results.
        gt_start: Ground truth start (ms).
        gt_end: Ground truth end (ms).
        k: Cutoff.

    Returns:
        1.0 or 0.0.
    """
    return 1.0 if any(_hit_overlaps(h, gt_start, gt_end) for h in hits[:k]) else 0.0


def mrr(hits: Sequence[dict], gt_start: int, gt_end: int) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant hit.

    Args:
        hits: Ranked search results.
        gt_start: Ground truth start (ms).
        gt_end: Ground truth end (ms).

    Returns:
        1/rank or 0.0 if no relevant hit found.
    """
    for i, h in enumerate(hits):
        if _hit_overlaps(h, gt_start, gt_end):
            return 1.0 / (i + 1)
    return 0.0


def average_precision(hits: Sequence[dict], gt_start: int, gt_end: int) -> float:
    """Average Precision for a single query.

    Args:
        hits: Ranked search results.
        gt_start: Ground truth start (ms).
        gt_end: Ground truth end (ms).

    Returns:
        AP score.
    """
    relevant = 0
    ap_sum = 0.0
    for i, h in enumerate(hits):
        if _hit_overlaps(h, gt_start, gt_end):
            relevant += 1
            ap_sum += relevant / (i + 1)
    return ap_sum / relevant if relevant > 0 else 0.0


def evaluate(
    search_fn: Callable[[str, int], list[dict]],
    ground_truth: Sequence[dict],
    k_values: Sequence[int] = (1, 3, 5, 10),
    max_hits: int = 20,
) -> dict[str, float]:
    """Run full evaluation over a ground truth dataset.

    Args:
        search_fn: Callable ``(query: str, limit: int) -> list[dict]``.
        ground_truth: List of ``{query, start_ms, end_ms}`` dicts.
        k_values: K values for Recall@K.
        max_hits: Max hits to fetch per query.

    Returns:
        Dict with R@K, MRR, mAP metrics.

    Example ground truth::

        [
            {"query": "hero enters the house", "start_ms": 120000, "end_ms": 150000},
            {"query": "car chase scene", "start_ms": 300000, "end_ms": 360000},
        ]
    """
    if not ground_truth:
        print("No ground truth provided — skipping evaluation.")
        return {}

    mk = max(k_values)
    recalls: dict[int, list[float]] = {k: [] for k in k_values}
    mrrs: list[float] = []
    aps: list[float] = []

    for item in ground_truth:
        query = item["query"]
        gs, ge = item["start_ms"], item["end_ms"]
        hits = search_fn(query, max(mk, max_hits))

        for k in k_values:
            recalls[k].append(recall_at_k(hits, gs, ge, k))
        mrrs.append(mrr(hits, gs, ge))
        aps.append(average_precision(hits, gs, ge))

    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"R@{k}"] = float(np.mean(recalls[k]))
    metrics["MRR"] = float(np.mean(mrrs))
    metrics["mAP"] = float(np.mean(aps))

    print(f"\nEvaluation ({len(ground_truth)} queries):")
    for name, val in metrics.items():
        print(f"  {name}: {val:.3f}")

    return metrics
