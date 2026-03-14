"""Evaluation stage for the V5 baseline."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from v5.contracts import QueryJudgement, SearchHit


def interval_iou(start_a: int, end_a: int, start_b: int, end_b: int) -> float:
    """Compute IoU between two 1D time intervals in milliseconds."""
    intersection = max(0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return intersection / union if union > 0 else 0.0


def success_rate_at_k(
    predictions: Sequence[SearchHit],
    judgement: QueryJudgement,
    k: int,
    iou_threshold: float = 0.5,
) -> float:
    """SuccessRate@K as described in the hackathon brief."""
    top_predictions = predictions[:k]
    if not top_predictions:
        return 0.0

    relevant_videos = {fragment.video_file for fragment in judgement.relevant_fragments}
    for prediction in top_predictions:
        video_file = prediction.video_file
        if video_file in relevant_videos:
            return 1.0
        start_ms = prediction.start_ms
        end_ms = prediction.end_ms
        if any(
            interval_iou(start_ms, end_ms, fragment.start_ms, fragment.end_ms) >= iou_threshold
            for fragment in judgement.relevant_fragments
        ):
            return 1.0
    return 0.0


def strict_success_rate_at_k(
    predictions: Sequence[SearchHit],
    judgement: QueryJudgement,
    k: int,
    iou_threshold: float = 0.5,
) -> float:
    """Diagnostic metric: correct video and IoU must both match."""
    top_predictions = predictions[:k]
    for prediction in top_predictions:
        video_file = prediction.video_file
        start_ms = prediction.start_ms
        end_ms = prediction.end_ms
        for fragment in judgement.relevant_fragments:
            if video_file != fragment.video_file:
                continue
            if interval_iou(start_ms, end_ms, fragment.start_ms, fragment.end_ms) >= iou_threshold:
                return 1.0
    return 0.0


def video_recall_at_k(predictions: Sequence[SearchHit], judgement: QueryJudgement, k: int) -> float:
    """VideoRecall@K as described in the hackathon brief."""
    relevant_videos = {fragment.video_file for fragment in judgement.relevant_fragments}
    return 1.0 if any(prediction.video_file in relevant_videos for prediction in predictions[:k]) else 0.0


def evaluate_predictions(
    ground_truth: Sequence[QueryJudgement],
    predictions_by_entry: Mapping[str, Sequence[SearchHit]],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Evaluate already-generated predictions using the official metric set."""
    if not ground_truth:
        return {}

    sr_scores: dict[int, list[float]] = {k: [] for k in k_values}
    strict_sr_scores: dict[int, list[float]] = {k: [] for k in k_values}
    vr_scores: dict[int, list[float]] = {k: [] for k in k_values}

    for judgement in ground_truth:
        predictions = list(predictions_by_entry.get(judgement.entry_id, []))
        for k in k_values:
            sr_scores[k].append(success_rate_at_k(predictions, judgement, k))
            strict_sr_scores[k].append(strict_success_rate_at_k(predictions, judgement, k))
            vr_scores[k].append(video_recall_at_k(predictions, judgement, k))

    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"SR@{k}"] = float(np.mean(sr_scores[k]))
        metrics[f"StrictSR@{k}"] = float(np.mean(strict_sr_scores[k]))
        metrics[f"VR@{k}"] = float(np.mean(vr_scores[k]))

    metrics["AvgSR"] = float(np.mean([metrics[f"SR@{k}"] for k in k_values]))
    metrics["AvgVR"] = float(np.mean([metrics[f"VR@{k}"] for k in k_values]))
    metrics["FinalScore"] = (metrics["AvgSR"] + metrics["AvgVR"]) / 2.0
    metrics["StrictAvgSR"] = float(np.mean([metrics[f"StrictSR@{k}"] for k in k_values]))
    return metrics


def evaluate_searcher(
    search_fn: Callable[[str, int], list[SearchHit]],
    ground_truth: Sequence[QueryJudgement],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Evaluate a live search function against the official metrics."""
    predictions_by_entry = {judgement.entry_id: search_fn(judgement.query, max(k_values)) for judgement in ground_truth}
    return evaluate_predictions(ground_truth, predictions_by_entry, k_values=k_values)
