"""Tests for the V5 Kaggle-realistic validation module."""

# ruff: noqa: S101

from collections.abc import Sequence

from v5.contracts import FragmentRecord, QueryJudgement, RelevantFragment, SearchHit
from v5.validation import (
    AnnotatedJudgement,
    analyze_errors,
    compute_matchability,
    evaluate_per_topic,
    format_report,
    load_annotated_ground_truth,
    run_validation,
    stratified_kfold_splits,
    stratified_topic_split,
)


def _make_entry(entry_id: str, topic: str, video: str = "movie.mp4") -> AnnotatedJudgement:
    return AnnotatedJudgement(
        judgement=QueryJudgement(
            entry_id=entry_id,
            query=f"query for {entry_id}",
            relevant_fragments=[RelevantFragment(video_file=video, start_ms=1000, end_ms=5000)],
        ),
        topic=topic,
    )


def _make_entries(n_per_topic: int, topics: list[str]) -> list[AnnotatedJudgement]:
    entries: list[AnnotatedJudgement] = []
    idx = 0
    for topic in topics:
        for _ in range(n_per_topic):
            entries.append(_make_entry(str(idx), topic))
            idx += 1
    return entries


def test_stratified_split_preserves_all_entries() -> None:
    entries = _make_entries(10, ["A", "B", "C"])
    train, val = stratified_topic_split(entries, val_ratio=0.3, seed=42)
    assert len(train) + len(val) == len(entries)
    all_ids = {e.judgement.entry_id for e in train} | {e.judgement.entry_id for e in val}
    assert len(all_ids) == len(entries)


def test_stratified_split_has_all_topics_in_val() -> None:
    entries = _make_entries(10, ["A", "B", "C"])
    _, val = stratified_topic_split(entries, val_ratio=0.3, seed=42)
    val_topics = {e.topic for e in val}
    assert val_topics == {"A", "B", "C"}


def test_stratified_split_val_ratio() -> None:
    entries = _make_entries(20, ["X", "Y"])
    _, val = stratified_topic_split(entries, val_ratio=0.3, seed=42)
    # 40 entries total, ~30% = 12
    assert 8 <= len(val) <= 16


def test_kfold_all_entries_appear_in_val_exactly_once() -> None:
    entries = _make_entries(10, ["A", "B"])
    folds = stratified_kfold_splits(entries, n_folds=5, seed=42)
    assert len(folds) == 5

    all_val_ids: list[str] = []
    for _train, val in folds:
        all_val_ids.extend(e.judgement.entry_id for e in val)

    assert sorted(all_val_ids) == sorted(e.judgement.entry_id for e in entries)


def test_kfold_no_overlap_between_train_and_val() -> None:
    entries = _make_entries(10, ["A", "B"])
    folds = stratified_kfold_splits(entries, n_folds=3, seed=42)
    for train, val in folds:
        train_ids = {e.judgement.entry_id for e in train}
        val_ids = {e.judgement.entry_id for e in val}
        assert not train_ids & val_ids


def test_evaluate_per_topic_returns_all_topics() -> None:
    entries = _make_entries(5, ["cooking", "travel", "music"])
    predictions: dict[str, Sequence[SearchHit]] = {
        e.judgement.entry_id: (SearchHit(video_file="movie.mp4", start_ms=1200, end_ms=4500),) for e in entries
    }
    results = evaluate_per_topic(entries, predictions)
    topics = {r.topic for r in results}
    assert topics == {"cooking", "travel", "music"}


def test_evaluate_per_topic_sorted_worst_first() -> None:
    entry_good = _make_entry("1", "easy", video="movie.mp4")
    entry_bad = _make_entry("2", "hard", video="other.mp4")
    entries = [entry_good, entry_bad]
    predictions: dict[str, Sequence[SearchHit]] = {
        "1": (SearchHit(video_file="movie.mp4", start_ms=1200, end_ms=4500),),
        "2": (SearchHit(video_file="wrong.mp4", start_ms=0, end_ms=1000),),
    }
    results = evaluate_per_topic(entries, predictions)
    assert results[0].topic == "hard"
    assert results[1].topic == "easy"


def test_analyze_errors_identifies_failures() -> None:
    entry = _make_entry("1", "topic_a", video="correct.mp4")
    predictions: dict[str, Sequence[SearchHit]] = {
        "1": (SearchHit(video_file="wrong.mp4", start_ms=0, end_ms=1000),),
    }
    results = analyze_errors([entry], predictions)
    assert len(results) == 1
    assert results[0].vr_at_1 == 0.0
    assert results[0].sr_at_1 == 0.0


def test_analyze_errors_identifies_timecode_issues() -> None:
    entry = _make_entry("1", "topic_a", video="movie.mp4")
    predictions: dict[str, Sequence[SearchHit]] = {
        "1": (SearchHit(video_file="movie.mp4", start_ms=90000, end_ms=95000),),
    }
    results = analyze_errors([entry], predictions)
    assert results[0].vr_at_1 == 1.0
    assert results[0].sr_at_1 == 0.0


def test_format_report_does_not_crash() -> None:
    from v5.validation import ValidationReport

    report = ValidationReport()
    report.full_eval = {"SR@1": 0.5, "FinalScore": 0.5}
    text = format_report(report)
    assert "FULL EVAL" in text
    assert "0.50000" in text


def test_run_validation_end_to_end(tmp_path: str) -> None:
    """Smoke test for the full validation pipeline using synthetic data."""
    import csv
    from pathlib import Path

    gt_path = Path(tmp_path) / "gt.csv"
    with gt_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "question_ru", "topic", "video_file", "start", "end"])
        writer.writeheader()
        for i in range(20):
            topic = "topicA" if i < 10 else "topicB"
            writer.writerow(
                {
                    "question_id": str(i),
                    "question_ru": f"вопрос {i}",
                    "topic": topic,
                    "video_file": f"videos/video_{i:04d}.webm",
                    "start": 10,
                    "end": 70,
                }
            )

    def fake_search(_query: str, _top_k: int) -> list[SearchHit]:
        return [SearchHit(video_file="videos/video_0000.webm", start_ms=10000, end_ms=70000)]

    report = run_validation(
        fake_search,
        str(gt_path),
        n_folds=3,
        val_ratio=0.3,
        top_k=5,
        seed=42,
        known_leaderboard_score=0.26,
        show_progress=False,
    )

    assert report.full_eval
    assert "FinalScore" in report.full_eval
    assert report.single_split
    assert report.single_split_per_topic
    assert len(report.cross_validation) == 3
    assert report.cv_mean
    assert report.cv_std
    assert report.calibration
    assert report.errors


def test_load_annotated_ground_truth_keeps_multilingual_queries(tmp_path: str) -> None:
    import csv
    from pathlib import Path

    gt_path = Path(tmp_path) / "gt.csv"
    with gt_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question_id", "question_ru", "question_en", "topic", "video_file", "start", "end"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "question_id": "1",
                "question_ru": "русский вопрос",
                "question_en": "english question",
                "topic": "topicA",
                "video_file": "videos/video_0000.webm",
                "start": 10,
                "end": 70,
            }
        )

    entries = load_annotated_ground_truth(str(gt_path))

    assert len(entries) == 1
    assert entries[0].query_ru == "русский вопрос"
    assert entries[0].query_en == "english question"


def test_compute_matchability_marks_queries_without_covering_window() -> None:
    entries = [
        AnnotatedJudgement(
            judgement=QueryJudgement(
                entry_id="1",
                query="query",
                relevant_fragments=[RelevantFragment(video_file="videos/video_0000.webm", start_ms=10_000, end_ms=20_000)],
            ),
            topic="topic",
        ),
        AnnotatedJudgement(
            judgement=QueryJudgement(
                entry_id="2",
                query="query",
                relevant_fragments=[RelevantFragment(video_file="videos/video_0001.webm", start_ms=10_000, end_ms=20_000)],
            ),
            topic="topic",
        ),
    ]
    fragments = [
        FragmentRecord(
            fragment_id="f1",
            scene_id="s1",
            video_file="videos/video_0000.webm",
            start_ms=11_000,
            end_ms=19_000,
            text="match",
        ),
    ]

    matchability = compute_matchability(entries, fragments)

    assert matchability == {"1": True, "2": False}
