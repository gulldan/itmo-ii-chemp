"""Tests for submission row formatting."""

# ruff: noqa: S101

from v5.contracts import QueryEntry, SearchHit
from v5.submission import build_submission_rows, submission_columns


def test_build_submission_rows_always_outputs_five_predictions() -> None:
    queries = [QueryEntry(entry_id="42", query="spaceship launch", id_column="query_id")]

    rows = build_submission_rows(
        queries,
        lambda _query, _top_k: [
            SearchHit(video_file="videos/movie.mp4", start_ms=1000, end_ms=2500),
            SearchHit(video_file="archive/movie2.webm", start_ms=5000, end_ms=7000),
        ],
        top_k=2,
    )

    assert list(rows[0].keys()) == submission_columns("query_id")
    assert rows[0]["query_id"] == "42"
    assert rows[0]["video_file_1"] == "movie"
    assert rows[0]["video_file_2"] == "movie2"
    assert rows[0]["video_file_3"] == "movie2"
    assert rows[0]["video_file_5"] == "movie2"
    assert rows[0]["start_1"] == 1.0
    assert rows[0]["end_2"] == 7.0
    assert rows[0]["start_5"] == 5.0
