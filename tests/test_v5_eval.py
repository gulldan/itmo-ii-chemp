"""Tests for official V5 metrics."""

# ruff: noqa: S101

from v5.contracts import QueryJudgement, RelevantFragment, SearchHit
from v5.metrics import evaluate_predictions, interval_iou, strict_success_rate_at_k, success_rate_at_k, video_recall_at_k


def test_interval_iou() -> None:
    assert interval_iou(0, 10, 5, 15) == 5 / 15
    assert interval_iou(0, 10, 10, 20) == 0.0


def test_success_rate_requires_both_video_and_iou_match() -> None:
    judgement = QueryJudgement(
        entry_id="1",
        query="hero enters the room",
        relevant_fragments=[RelevantFragment(video_file="movie.mp4", start_ms=1000, end_ms=5000)],
    )
    predictions = [SearchHit(video_file="movie.mp4", start_ms=9000, end_ms=12000)]

    assert success_rate_at_k(predictions, judgement, 1) == 0.0
    assert strict_success_rate_at_k(predictions, judgement, 1) == 0.0
    assert video_recall_at_k(predictions, judgement, 1) == 1.0


def test_metrics_compare_video_identity_by_submission_stem() -> None:
    judgement = QueryJudgement(
        entry_id="1",
        query="spaceship launch",
        relevant_fragments=[RelevantFragment(video_file="videos/movie.webm", start_ms=1000, end_ms=5000)],
    )
    predictions = [SearchHit(video_file="archive/movie.mp4", start_ms=1200, end_ms=4500)]

    assert success_rate_at_k(predictions, judgement, 1) == 1.0
    assert video_recall_at_k(predictions, judgement, 1) == 1.0


def test_evaluate_predictions_outputs_final_score() -> None:
    judgement = QueryJudgement(
        entry_id="1",
        query="car chase",
        relevant_fragments=[RelevantFragment(video_file="movie.mp4", start_ms=1000, end_ms=4000)],
    )
    predictions = {"1": [SearchHit(video_file="movie.mp4", start_ms=1200, end_ms=3500)]}

    metrics = evaluate_predictions([judgement], predictions)

    assert metrics["SR@1"] == 1.0
    assert metrics["StrictSR@1"] == 1.0
    assert metrics["VR@1"] == 1.0
    assert metrics["FinalScore"] == 1.0
