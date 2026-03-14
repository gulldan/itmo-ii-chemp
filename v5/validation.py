"""Kaggle-realistic validation for the V5 baseline.

Provides stratified train/val splits, per-topic metric breakdown,
cross-validation, calibration tracking, and error analysis.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from tqdm.auto import tqdm

from v5.contracts import (
    FragmentRecord,
    QueryJudgement,
    RelevantFragment,
    SearchHit,
    _parse_time,
    _pick_first,
    _read_rows,
    canonical_video_file,
)
from v5.metrics import evaluate_predictions, success_rate_at_k, video_recall_at_k

type ValidationQueryMode = Literal["primary", "ru", "en", "fused_ru_en"]

# ---------------------------------------------------------------------------
# Ground-truth with topic information
# ---------------------------------------------------------------------------


@dataclass
class AnnotatedJudgement:
    """Ground-truth entry enriched with the topic label for stratification.

    Attributes:
        judgement: Core ground-truth data.
        topic: Topic label used for stratification.
        query_ru: Optional Russian query variant.
        query_en: Optional English query variant.
    """

    judgement: QueryJudgement
    topic: str
    query_ru: str = ""
    query_en: str = ""


def load_annotated_ground_truth(path: str) -> list[AnnotatedJudgement]:
    """Load ground truth with topic labels from a CSV/JSON/JSONL file.

    The loader reuses the same flexible column detection as
    ``contracts.load_ground_truth`` but additionally extracts the ``topic``
    column when present.

    Args:
        path: Path to the labelled dataset file.

    Returns:
        Annotated judgements grouped by entry_id.
    """
    rows = _read_rows(Path(path).resolve())
    grouped: dict[str, AnnotatedJudgement] = {}

    for index, row in enumerate(rows, start=1):
        entry_id = str(_pick_first(row, ("entry_id", "query_id", "question_id", "id")) or index)
        query = str(_pick_first(row, ("query", "text", "question", "question_ru", "question_en")) or "").strip()
        topic = str(_pick_first(row, ("topic",)) or "unknown").strip()
        query_ru = str(_pick_first(row, ("question_ru",)) or "").strip()
        query_en = str(_pick_first(row, ("question_en",)) or "").strip()

        if entry_id not in grouped:
            grouped[entry_id] = AnnotatedJudgement(
                judgement=QueryJudgement(entry_id=entry_id, query=query, relevant_fragments=[]),
                topic=topic,
                query_ru=query_ru,
                query_en=query_en,
            )
        else:
            if query and not grouped[entry_id].judgement.query:
                grouped[entry_id].judgement.query = query
            if query_ru and not grouped[entry_id].query_ru:
                grouped[entry_id].query_ru = query_ru
            if query_en and not grouped[entry_id].query_en:
                grouped[entry_id].query_en = query_en

        video_file = _pick_first(row, ("video_file", "video_name", "file"))
        start_value = _pick_first(row, ("start_ms", "start"))
        end_value = _pick_first(row, ("end_ms", "end"))
        if video_file is None or start_value is None or end_value is None:
            continue

        grouped[entry_id].judgement.relevant_fragments.append(
            RelevantFragment(
                video_file=str(video_file),
                start_ms=_parse_time(start_value, assume_ms="start_ms" in row),
                end_ms=_parse_time(end_value, assume_ms="end_ms" in row),
            )
        )

    return list(grouped.values())


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------


def stratified_topic_split(
    entries: Sequence[AnnotatedJudgement],
    val_ratio: float = 0.3,
    seed: int = 42,
) -> tuple[list[AnnotatedJudgement], list[AnnotatedJudgement]]:
    """Split annotated judgements into train/val with topic stratification.

    All fragments for a given question stay in the same fold.
    The split is stratified by topic so that each fold has roughly
    proportional topic representation.

    Args:
        entries: Annotated ground-truth entries.
        val_ratio: Fraction of questions to hold out for validation.
        seed: Random seed for reproducibility.

    Returns:
        ``(train, val)`` tuple of annotated judgements.
    """
    rng = np.random.default_rng(seed)

    by_topic: dict[str, list[AnnotatedJudgement]] = defaultdict(list)
    for entry in entries:
        by_topic[entry.topic].append(entry)

    train_entries: list[AnnotatedJudgement] = []
    val_entries: list[AnnotatedJudgement] = []

    for _topic, topic_entries in sorted(by_topic.items()):
        indices = rng.permutation(len(topic_entries))
        n_val = max(1, int(round(len(topic_entries) * val_ratio)))
        val_indices = set(indices[:n_val].tolist())
        for i, entry in enumerate(topic_entries):
            if i in val_indices:
                val_entries.append(entry)
            else:
                train_entries.append(entry)

    return train_entries, val_entries


def stratified_kfold_splits(
    entries: Sequence[AnnotatedJudgement],
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list[AnnotatedJudgement], list[AnnotatedJudgement]]]:
    """Generate K stratified train/val folds.

    Args:
        entries: Annotated ground-truth entries.
        n_folds: Number of folds.
        seed: Random seed for reproducibility.

    Returns:
        List of ``(train, val)`` pairs for each fold.
    """
    rng = np.random.default_rng(seed)

    by_topic: dict[str, list[AnnotatedJudgement]] = defaultdict(list)
    for entry in entries:
        by_topic[entry.topic].append(entry)

    # Assign each entry to a fold within its topic
    fold_assignments: dict[str, int] = {}
    for _topic, topic_entries in sorted(by_topic.items()):
        indices = rng.permutation(len(topic_entries))
        for rank, idx in enumerate(indices):
            entry = topic_entries[int(idx)]
            fold_assignments[entry.judgement.entry_id] = rank % n_folds

    folds: list[tuple[list[AnnotatedJudgement], list[AnnotatedJudgement]]] = []
    for fold_idx in range(n_folds):
        train_fold: list[AnnotatedJudgement] = []
        val_fold: list[AnnotatedJudgement] = []
        for entry in entries:
            if fold_assignments[entry.judgement.entry_id] == fold_idx:
                val_fold.append(entry)
            else:
                train_fold.append(entry)
        folds.append((train_fold, val_fold))

    return folds


# ---------------------------------------------------------------------------
# Per-topic metric breakdown
# ---------------------------------------------------------------------------


@dataclass
class TopicMetrics:
    """Evaluation metrics for a single topic.

    Attributes:
        topic: Topic label.
        n_queries: Number of queries in this topic.
        metrics: Aggregated metric dict from ``evaluate_predictions``.
    """

    topic: str
    n_queries: int
    metrics: dict[str, float]


def evaluate_per_topic(
    entries: Sequence[AnnotatedJudgement],
    predictions_by_entry: dict[str, Sequence[SearchHit]],
    k_values: Sequence[int] = (1, 3, 5),
) -> list[TopicMetrics]:
    """Compute metrics broken down by topic.

    Args:
        entries: Annotated ground-truth entries with topics.
        predictions_by_entry: Predictions keyed by entry_id.
        k_values: K values for SR@K and VR@K.

    Returns:
        Per-topic metric breakdown sorted by FinalScore ascending (worst first).
    """
    by_topic: dict[str, list[AnnotatedJudgement]] = defaultdict(list)
    for entry in entries:
        by_topic[entry.topic].append(entry)

    results: list[TopicMetrics] = []
    for topic, topic_entries in sorted(by_topic.items()):
        judgements = [e.judgement for e in topic_entries]
        topic_preds = {j.entry_id: list(predictions_by_entry.get(j.entry_id, [])) for j in judgements}
        metrics = evaluate_predictions(judgements, topic_preds, k_values=k_values)
        results.append(TopicMetrics(topic=topic, n_queries=len(judgements), metrics=metrics))

    results.sort(key=lambda r: r.metrics.get("FinalScore", 0.0))
    return results


@dataclass
class SliceMetrics:
    """Metrics for one named slice of the validation set."""

    label: str
    n_queries: int
    metrics: dict[str, float]


def _query_texts_for_mode(entry: AnnotatedJudgement, mode: ValidationQueryMode) -> list[str]:
    """Return one or more query texts for the requested validation mode."""
    texts: list[str] = []
    if mode == "primary":
        candidate_texts = (entry.judgement.query,)
    elif mode == "ru":
        candidate_texts = (entry.query_ru,)
    elif mode == "en":
        candidate_texts = (entry.query_en,)
    else:
        candidate_texts = (entry.query_ru, entry.query_en)

    for text in candidate_texts:
        cleaned = text.strip()
        if cleaned and cleaned not in texts:
            texts.append(cleaned)
    return texts


def _merge_hit_lists(hit_lists: Sequence[Sequence[SearchHit]]) -> list[SearchHit]:
    """Merge multiple ranked hit lists by fragment_id and keep the best score."""
    merged: dict[str, SearchHit] = {}
    for hits in hit_lists:
        for hit in hits:
            current = merged.get(hit.fragment_id)
            if current is None or hit.score > current.score:
                merged[hit.fragment_id] = hit
    return sorted(merged.values(), key=lambda item: item.score, reverse=True)


def _predict_for_mode(
    entries: Sequence[AnnotatedJudgement],
    search_fn: Callable[[str, int], list[SearchHit]],
    *,
    query_mode: ValidationQueryMode,
    top_k: int,
    show_progress: bool,
    progress_label: str,
) -> tuple[list[AnnotatedJudgement], dict[str, Sequence[SearchHit]]]:
    """Run retrieval for one query-mode view of the validation data."""
    predictions: dict[str, Sequence[SearchHit]] = {}
    used_entries: list[AnnotatedJudgement] = []

    for entry in tqdm(entries, desc=progress_label, unit="query", disable=not show_progress):
        query_texts = _query_texts_for_mode(entry, query_mode)
        if not query_texts:
            continue
        hit_lists = [search_fn(text, top_k) for text in query_texts]
        predictions[entry.judgement.entry_id] = _merge_hit_lists(hit_lists)[:top_k]
        used_entries.append(entry)

    return used_entries, predictions


def _interval_iou(start_a: int, end_a: int, start_b: int, end_b: int) -> float:
    """Compute IoU between two time intervals in milliseconds."""
    intersection = max(0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return intersection / union if union > 0 else 0.0


def compute_matchability(
    entries: Sequence[AnnotatedJudgement],
    indexed_fragments: Sequence[FragmentRecord],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, bool]:
    """Estimate whether each query is satisfiable by the current fragment inventory."""
    fragments_by_video: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for fragment in indexed_fragments:
        fragments_by_video[canonical_video_file(fragment.video_file)].append((fragment.start_ms, fragment.end_ms))

    result: dict[str, bool] = {}
    for entry in entries:
        matchable = False
        for gt_fragment in entry.judgement.relevant_fragments:
            intervals = fragments_by_video.get(canonical_video_file(gt_fragment.video_file), [])
            if any(
                _interval_iou(gt_fragment.start_ms, gt_fragment.end_ms, start_ms, end_ms) >= iou_threshold
                for start_ms, end_ms in intervals
            ):
                matchable = True
                break
        result[entry.judgement.entry_id] = matchable
    return result


def evaluate_by_matchability(
    entries: Sequence[AnnotatedJudgement],
    predictions_by_entry: Mapping[str, Sequence[SearchHit]],
    matchability_by_entry: Mapping[str, bool],
    k_values: Sequence[int] = (1, 3, 5),
) -> list[SliceMetrics]:
    """Compute metrics separately for matchable and unmatchable queries."""
    slices: list[SliceMetrics] = []
    for label, is_matchable in (("matchable", True), ("unmatchable", False)):
        subset = [entry for entry in entries if matchability_by_entry.get(entry.judgement.entry_id, False) is is_matchable]
        if not subset:
            continue
        judgements = [entry.judgement for entry in subset]
        subset_predictions = {j.entry_id: list(predictions_by_entry.get(j.entry_id, [])) for j in judgements}
        slices.append(
            SliceMetrics(
                label=label,
                n_queries=len(judgements),
                metrics=evaluate_predictions(judgements, subset_predictions, k_values=k_values),
            )
        )
    return slices


# ---------------------------------------------------------------------------
# Per-query error analysis
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    """Detailed result for a single query.

    Attributes:
        entry_id: Query identifier.
        query: Query text.
        topic: Topic label.
        sr_at_1: SR@1 value (0 or 1).
        vr_at_1: VR@1 value (0 or 1).
        sr_at_5: SR@5 value (0 or 1).
        vr_at_5: VR@5 value (0 or 1).
        n_gt_fragments: Number of ground-truth fragments.
        top_hit_video: Video file of the top-1 prediction.
        top_hit_score: Score of the top-1 prediction.
        matchable: Whether the current index can theoretically satisfy the query.
    """

    entry_id: str
    query: str
    topic: str
    sr_at_1: float
    vr_at_1: float
    sr_at_5: float
    vr_at_5: float
    n_gt_fragments: int
    top_hit_video: str
    top_hit_score: float
    matchable: bool | None = None


def analyze_errors(
    entries: Sequence[AnnotatedJudgement],
    predictions_by_entry: dict[str, Sequence[SearchHit]],
    *,
    matchability_by_entry: Mapping[str, bool] | None = None,
) -> list[QueryResult]:
    """Produce per-query error analysis.

    Args:
        entries: Annotated ground-truth entries.
        predictions_by_entry: Predictions keyed by entry_id.
        matchability_by_entry: Optional theoretical satisfiability flag per query.

    Returns:
        Per-query results sorted by difficulty (failures first).
    """
    results: list[QueryResult] = []
    for entry in entries:
        j = entry.judgement
        preds = list(predictions_by_entry.get(j.entry_id, []))
        top_video = preds[0].video_file if preds else ""
        top_score = preds[0].score if preds else 0.0
        results.append(
            QueryResult(
                entry_id=j.entry_id,
                query=j.query,
                topic=entry.topic,
                sr_at_1=success_rate_at_k(preds, j, 1),
                vr_at_1=video_recall_at_k(preds, j, 1),
                sr_at_5=success_rate_at_k(preds, j, 5),
                vr_at_5=video_recall_at_k(preds, j, 5),
                n_gt_fragments=len(j.relevant_fragments),
                top_hit_video=top_video,
                top_hit_score=top_score,
                matchable=None if matchability_by_entry is None else matchability_by_entry.get(j.entry_id, False),
            )
        )
    # Failures first: sort by sr_at_5, then vr_at_5
    results.sort(key=lambda r: (r.sr_at_5, r.vr_at_5, r.sr_at_1))
    return results


# ---------------------------------------------------------------------------
# Full validation report
# ---------------------------------------------------------------------------


@dataclass
class FoldResult:
    """Metrics for one cross-validation fold.

    Attributes:
        fold_index: Zero-based fold index.
        n_val: Number of validation queries.
        metrics: Aggregated metrics for this fold.
        per_topic: Per-topic breakdown for this fold.
    """

    fold_index: int
    n_val: int
    metrics: dict[str, float]
    per_topic: list[TopicMetrics]


@dataclass
class ValidationReport:
    """Complete validation report with all levels of analysis.

    Attributes:
        full_eval: Metrics on the full dataset (baseline).
        single_split: Metrics on the single 70/30 split.
        single_split_per_topic: Per-topic breakdown for the single split.
        cross_validation: Per-fold results from K-fold CV.
        cv_mean: Mean metrics across folds.
        cv_std: Std of metrics across folds.
        calibration: Calibration info comparing local to known leaderboard.
        full_eval_by_query_mode: Full-dataset metrics for each query-mode view.
        val_split_by_query_mode: Holdout metrics for each query-mode view.
        matchability_summary: Theoretical coverage summary for the current fragment set.
        val_split_by_matchability: Holdout metrics for matchable vs unmatchable queries.
        errors: Per-query error analysis on the single split val set.
    """

    full_eval: dict[str, float] = field(default_factory=dict)
    single_split: dict[str, float] = field(default_factory=dict)
    single_split_per_topic: list[TopicMetrics] = field(default_factory=list)
    cross_validation: list[FoldResult] = field(default_factory=list)
    cv_mean: dict[str, float] = field(default_factory=dict)
    cv_std: dict[str, float] = field(default_factory=dict)
    calibration: dict[str, float] = field(default_factory=dict)
    full_eval_by_query_mode: list[SliceMetrics] = field(default_factory=list)
    val_split_by_query_mode: list[SliceMetrics] = field(default_factory=list)
    matchability_summary: dict[str, float] = field(default_factory=dict)
    val_split_by_matchability: list[SliceMetrics] = field(default_factory=list)
    errors: list[QueryResult] = field(default_factory=list)


def run_validation(
    search_fn: Callable[[str, int], list[SearchHit]],
    ground_truth_path: str,
    *,
    n_folds: int = 5,
    val_ratio: float = 0.3,
    top_k: int = 5,
    seed: int = 42,
    known_leaderboard_score: float | None = None,
    show_progress: bool = True,
    query_modes: Sequence[ValidationQueryMode] = ("primary", "ru", "en", "fused_ru_en"),
    indexed_fragments: Sequence[FragmentRecord] | None = None,
) -> ValidationReport:
    """Run the full multi-level validation pipeline.

    Args:
        search_fn: Search callable ``(query, top_k) -> list[SearchHit]``.
        ground_truth_path: Path to annotated ground-truth file with topics.
        n_folds: Number of cross-validation folds.
        val_ratio: Fraction for the single train/val split.
        top_k: Number of predictions per query.
        seed: Random seed.
        known_leaderboard_score: Optional known Kaggle score for calibration.
        show_progress: Whether to display progress bars.
        query_modes: Query-text views to evaluate in addition to the primary one.
        indexed_fragments: Optional fragment inventory for matchability analysis.

    Returns:
        Complete validation report.
    """
    report = ValidationReport()

    # Load data
    entries = load_annotated_ground_truth(ground_truth_path)
    if not entries:
        return report

    requested_modes = list(dict.fromkeys(("primary", *query_modes)))

    mode_predictions: dict[ValidationQueryMode, tuple[list[AnnotatedJudgement], dict[str, Sequence[SearchHit]]]] = {}
    for mode in requested_modes:
        used_entries, predictions = _predict_for_mode(
            entries,
            search_fn,
            query_mode=mode,
            top_k=top_k,
            show_progress=show_progress,
            progress_label=f"{mode} eval",
        )
        mode_predictions[mode] = (used_entries, predictions)
        if not used_entries:
            continue
        metrics = evaluate_predictions([entry.judgement for entry in used_entries], predictions)
        report.full_eval_by_query_mode.append(SliceMetrics(label=mode, n_queries=len(used_entries), metrics=metrics))

    # --- Level 0: Full eval (baseline, same as current cli eval) ---
    all_entries, all_predictions = mode_predictions["primary"]
    all_judgements = [entry.judgement for entry in all_entries]
    report.full_eval = evaluate_predictions(all_judgements, all_predictions)

    # --- Level 1: Single stratified split ---
    _train_entries, val_entries = stratified_topic_split(entries, val_ratio=val_ratio, seed=seed)
    val_judgements = [e.judgement for e in val_entries]

    # Predictions are already computed above, reuse them
    val_predictions = {j.entry_id: list(all_predictions.get(j.entry_id, [])) for j in val_judgements}
    report.single_split = evaluate_predictions(val_judgements, val_predictions)

    val_entry_ids = {entry.judgement.entry_id for entry in val_entries}
    for mode in requested_modes:
        mode_entries, predictions = mode_predictions[mode]
        mode_val_entries = [entry for entry in mode_entries if entry.judgement.entry_id in val_entry_ids]
        if not mode_val_entries:
            continue
        mode_val_judgements = [entry.judgement for entry in mode_val_entries]
        mode_val_predictions = {j.entry_id: list(predictions.get(j.entry_id, [])) for j in mode_val_judgements}
        report.val_split_by_query_mode.append(
            SliceMetrics(
                label=mode,
                n_queries=len(mode_val_judgements),
                metrics=evaluate_predictions(mode_val_judgements, mode_val_predictions),
            )
        )

    # --- Level 2: Per-topic breakdown on val split ---
    report.single_split_per_topic = evaluate_per_topic(val_entries, all_predictions)

    # --- Level 3: Error analysis on val split ---
    matchability_by_entry: dict[str, bool] | None = None
    if indexed_fragments is not None:
        matchability_by_entry = compute_matchability(entries, indexed_fragments)
        report.matchability_summary = {
            "total_queries": float(len(entries)),
            "matchable_queries": float(sum(matchability_by_entry.values())),
            "matchable_query_rate": float(np.mean(list(matchability_by_entry.values()))),
            "val_queries": float(len(val_entries)),
            "val_matchable_queries": float(sum(matchability_by_entry.get(j.entry_id, False) for j in val_judgements)),
            "val_matchable_query_rate": float(np.mean([matchability_by_entry.get(j.entry_id, False) for j in val_judgements])),
        }
        report.val_split_by_matchability = evaluate_by_matchability(val_entries, all_predictions, matchability_by_entry)

    report.errors = analyze_errors(val_entries, all_predictions, matchability_by_entry=matchability_by_entry)

    # --- Level 4: Calibration ---
    if known_leaderboard_score is not None and report.full_eval.get("FinalScore", 0) > 0:
        local_score = report.full_eval["FinalScore"]
        report.calibration = {
            "local_full": local_score,
            "leaderboard": known_leaderboard_score,
            "ratio": known_leaderboard_score / local_score,
            "val_split_score": report.single_split.get("FinalScore", 0.0),
            "val_split_calibrated": report.single_split.get("FinalScore", 0.0) * (known_leaderboard_score / local_score),
        }

    # --- Level 5: K-fold cross-validation ---
    folds = stratified_kfold_splits(entries, n_folds=n_folds, seed=seed)
    fold_metrics_list: list[dict[str, float]] = []

    for fold_idx, (_train_fold, val_fold) in enumerate(folds):
        fold_judgements = [e.judgement for e in val_fold]
        fold_preds = {j.entry_id: list(all_predictions.get(j.entry_id, [])) for j in fold_judgements}
        fold_metrics = evaluate_predictions(fold_judgements, fold_preds)
        fold_per_topic = evaluate_per_topic(val_fold, all_predictions)
        report.cross_validation.append(
            FoldResult(
                fold_index=fold_idx,
                n_val=len(val_fold),
                metrics=fold_metrics,
                per_topic=fold_per_topic,
            )
        )
        fold_metrics_list.append(fold_metrics)

    # Aggregate CV stats
    if fold_metrics_list:
        all_keys = fold_metrics_list[0].keys()
        report.cv_mean = {key: float(np.mean([fm[key] for fm in fold_metrics_list])) for key in all_keys}
        report.cv_std = {key: float(np.std([fm[key] for fm in fold_metrics_list])) for key in all_keys}

    return report


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------


def format_report(report: ValidationReport) -> str:
    """Format a validation report as human-readable text.

    Args:
        report: Completed validation report.

    Returns:
        Formatted multi-line string.
    """
    lines: list[str] = []

    def _fmt_metrics(metrics: dict[str, float], prefix: str = "") -> None:
        key_order = ["SR@1", "SR@3", "SR@5", "AvgSR", "VR@1", "VR@3", "VR@5", "AvgVR", "FinalScore"]
        for key in key_order:
            if key in metrics:
                lines.append(f"{prefix}{key:>14s}: {metrics[key]:.5f}")

    # Full eval
    lines.append("=" * 60)
    lines.append("FULL EVAL (all train queries)")
    lines.append("=" * 60)
    _fmt_metrics(report.full_eval)

    # Single split
    lines.append("")
    lines.append("=" * 60)
    lines.append("SINGLE SPLIT (val holdout)")
    lines.append("=" * 60)
    _fmt_metrics(report.single_split)

    # Calibration
    if report.calibration:
        lines.append("")
        lines.append("-" * 60)
        lines.append("CALIBRATION")
        lines.append("-" * 60)
        lines.append(f"  Local (full):        {report.calibration['local_full']:.5f}")
        lines.append(f"  Kaggle leaderboard:  {report.calibration['leaderboard']:.5f}")
        lines.append(f"  Ratio (LB/local):    {report.calibration['ratio']:.3f}x")
        lines.append(f"  Val split score:     {report.calibration['val_split_score']:.5f}")
        lines.append(f"  Val calibrated est:  {report.calibration['val_split_calibrated']:.5f}")

    if report.full_eval_by_query_mode:
        lines.append("")
        lines.append("=" * 60)
        lines.append("QUERY MODES (full eval)")
        lines.append("=" * 60)
        lines.append(f"{'Mode':<18s} {'N':>6s} {'SR@5':>8s} {'VR@5':>8s} {'Final':>8s}")
        lines.append("-" * 60)
        for item in report.full_eval_by_query_mode:
            metrics = item.metrics
            lines.append(
                f"{item.label:<18s} {item.n_queries:>6d}"
                f" {metrics.get('SR@5', 0):>8.4f}"
                f" {metrics.get('VR@5', 0):>8.4f}"
                f" {metrics.get('FinalScore', 0):>8.4f}"
            )

    # Per-topic breakdown
    if report.single_split_per_topic:
        lines.append("")
        lines.append("=" * 60)
        lines.append("PER-TOPIC BREAKDOWN (val split, worst first)")
        lines.append("=" * 60)
        lines.append(f"{'Topic':<24s} {'N':>4s} {'SR@1':>6s} {'SR@5':>6s} {'VR@1':>6s} {'VR@5':>6s} {'Final':>7s}")
        lines.append("-" * 60)
        for tm in report.single_split_per_topic:
            m = tm.metrics
            lines.append(
                f"{tm.topic:<24s} {tm.n_queries:>4d}"
                f" {m.get('SR@1', 0):>6.3f}"
                f" {m.get('SR@5', 0):>6.3f}"
                f" {m.get('VR@1', 0):>6.3f}"
                f" {m.get('VR@5', 0):>6.3f}"
                f" {m.get('FinalScore', 0):>7.4f}"
            )

    if report.val_split_by_query_mode:
        lines.append("")
        lines.append("=" * 60)
        lines.append("QUERY MODES (val split)")
        lines.append("=" * 60)
        lines.append(f"{'Mode':<18s} {'N':>6s} {'SR@5':>8s} {'VR@5':>8s} {'Final':>8s}")
        lines.append("-" * 60)
        for item in report.val_split_by_query_mode:
            metrics = item.metrics
            lines.append(
                f"{item.label:<18s} {item.n_queries:>6d}"
                f" {metrics.get('SR@5', 0):>8.4f}"
                f" {metrics.get('VR@5', 0):>8.4f}"
                f" {metrics.get('FinalScore', 0):>8.4f}"
            )

    if report.matchability_summary:
        lines.append("")
        lines.append("=" * 60)
        lines.append("MATCHABILITY")
        lines.append("=" * 60)
        lines.append(
            "  Full: "
            f"{int(report.matchability_summary['matchable_queries'])}/{int(report.matchability_summary['total_queries'])} "
            f"queries matchable ({report.matchability_summary['matchable_query_rate']:.3f})"
        )
        lines.append(
            "  Val:  "
            f"{int(report.matchability_summary['val_matchable_queries'])}/{int(report.matchability_summary['val_queries'])} "
            f"queries matchable ({report.matchability_summary['val_matchable_query_rate']:.3f})"
        )

    if report.val_split_by_matchability:
        lines.append("")
        lines.append("=" * 60)
        lines.append("VAL SPLIT BY MATCHABILITY")
        lines.append("=" * 60)
        lines.append(f"{'Slice':<18s} {'N':>6s} {'SR@5':>8s} {'VR@5':>8s} {'Final':>8s}")
        lines.append("-" * 60)
        for item in report.val_split_by_matchability:
            metrics = item.metrics
            lines.append(
                f"{item.label:<18s} {item.n_queries:>6d}"
                f" {metrics.get('SR@5', 0):>8.4f}"
                f" {metrics.get('VR@5', 0):>8.4f}"
                f" {metrics.get('FinalScore', 0):>8.4f}"
            )

    # Cross-validation
    if report.cross_validation:
        lines.append("")
        lines.append("=" * 60)
        lines.append(f"CROSS-VALIDATION ({len(report.cross_validation)}-fold)")
        lines.append("=" * 60)
        for fold in report.cross_validation:
            lines.append(f"  Fold {fold.fold_index}: n_val={fold.n_val:>4d}  FinalScore={fold.metrics.get('FinalScore', 0):.5f}")
        lines.append("")
        lines.append("  CV Mean:")
        _fmt_metrics(report.cv_mean, prefix="    ")
        lines.append("  CV Std:")
        _fmt_metrics(report.cv_std, prefix="    ")

    # Error analysis summary
    if report.errors:
        total = len(report.errors)
        sr5_failures = sum(1 for e in report.errors if e.sr_at_5 == 0.0)
        vr5_failures = sum(1 for e in report.errors if e.vr_at_5 == 0.0)
        sr1_failures = sum(1 for e in report.errors if e.sr_at_1 == 0.0)
        vr1_failures = sum(1 for e in report.errors if e.vr_at_1 == 0.0)

        lines.append("")
        lines.append("=" * 60)
        lines.append(f"ERROR ANALYSIS (val split, {total} queries)")
        lines.append("=" * 60)
        lines.append(f"  SR@1 failures: {sr1_failures:>4d} / {total} ({100 * sr1_failures / total:.1f}%)")
        lines.append(f"  VR@1 failures: {vr1_failures:>4d} / {total} ({100 * vr1_failures / total:.1f}%)")
        lines.append(f"  SR@5 failures: {sr5_failures:>4d} / {total} ({100 * sr5_failures / total:.1f}%)")
        lines.append(f"  VR@5 failures: {vr5_failures:>4d} / {total} ({100 * vr5_failures / total:.1f}%)")

        # Show top-10 hardest queries (SR@5=0 and VR@5=0)
        hardest = [e for e in report.errors if e.vr_at_5 == 0.0][:10]
        if hardest:
            lines.append("")
            lines.append("  Hardest queries (VR@5=0, top 10):")
            for q in hardest:
                lines.append(f"    [{q.topic}] id={q.entry_id}: {q.query[:80]}")

        # Show queries with VR@5=1 but SR@5=0 (video found but bad timecodes)
        timecode_issues = [e for e in report.errors if e.vr_at_5 == 1.0 and e.sr_at_5 == 0.0][:10]
        if timecode_issues:
            lines.append("")
            lines.append("  Timecode issues (VR@5=1 but SR@5=0, top 10):")
            for q in timecode_issues:
                lines.append(f"    [{q.topic}] id={q.entry_id}: {q.query[:80]}")

    return "\n".join(lines)


def save_report_json(report: ValidationReport, path: str) -> None:
    """Save the validation report as JSON for programmatic consumption.

    Args:
        report: Completed validation report.
        path: Output JSON path.
    """
    data: dict[str, object] = {
        "full_eval": report.full_eval,
        "single_split": report.single_split,
        "calibration": report.calibration,
        "cv_mean": report.cv_mean,
        "cv_std": report.cv_std,
        "full_eval_by_query_mode": [
            {"label": item.label, "n_queries": item.n_queries, "metrics": item.metrics} for item in report.full_eval_by_query_mode
        ],
        "val_split_by_query_mode": [
            {"label": item.label, "n_queries": item.n_queries, "metrics": item.metrics} for item in report.val_split_by_query_mode
        ],
        "matchability_summary": report.matchability_summary,
        "val_split_by_matchability": [
            {"label": item.label, "n_queries": item.n_queries, "metrics": item.metrics}
            for item in report.val_split_by_matchability
        ],
        "cross_validation": [
            {"fold_index": f.fold_index, "n_val": f.n_val, "metrics": f.metrics} for f in report.cross_validation
        ],
        "per_topic": [{"topic": t.topic, "n_queries": t.n_queries, "metrics": t.metrics} for t in report.single_split_per_topic],
        "error_summary": {
            "total": len(report.errors),
            "sr5_failures": sum(1 for e in report.errors if e.sr_at_5 == 0.0),
            "vr5_failures": sum(1 for e in report.errors if e.vr_at_5 == 0.0),
            "sr1_failures": sum(1 for e in report.errors if e.sr_at_1 == 0.0),
            "vr1_failures": sum(1 for e in report.errors if e.vr_at_1 == 0.0),
        },
    }

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def save_errors_csv(errors: Sequence[QueryResult], path: str) -> None:
    """Save per-query error analysis to CSV for manual inspection.

    Args:
        errors: Per-query results from ``analyze_errors``.
        path: Output CSV path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "entry_id",
        "topic",
        "sr_at_1",
        "vr_at_1",
        "sr_at_5",
        "vr_at_5",
        "n_gt_fragments",
        "top_hit_video",
        "top_hit_score",
        "matchable",
        "query",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for error in errors:
            writer.writerow(
                {
                    "entry_id": error.entry_id,
                    "topic": error.topic,
                    "sr_at_1": error.sr_at_1,
                    "vr_at_1": error.vr_at_1,
                    "sr_at_5": error.sr_at_5,
                    "vr_at_5": error.vr_at_5,
                    "n_gt_fragments": error.n_gt_fragments,
                    "top_hit_video": error.top_hit_video,
                    "top_hit_score": f"{error.top_hit_score:.4f}",
                    "matchable": "" if error.matchable is None else str(error.matchable).lower(),
                    "query": error.query,
                }
            )
