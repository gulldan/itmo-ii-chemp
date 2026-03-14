"""Tests for submission row formatting."""

# ruff: noqa: S101

from v5.contracts import QueryEntry, SearchHit
from v5.submission import SUBMISSION_COLUMNS, build_submission_rows


def test_build_submission_rows_always_outputs_five_predictions() -> None:
    queries = [QueryEntry(entry_id="42", query="spaceship launch")]

    rows = build_submission_rows(
        queries,
        lambda _query, _top_k: [
            SearchHit(video_file="movie.mp4", start_ms=1000, end_ms=2500),
            SearchHit(video_file="movie2.mp4", start_ms=5000, end_ms=7000),
        ],
        top_k=2,
    )

    assert list(rows[0].keys()) == SUBMISSION_COLUMNS
    assert rows[0]["entry_id"] == "42"
    assert rows[0]["video_file_1"] == "movie.mp4"
    assert rows[0]["video_file_2"] == "movie2.mp4"
    assert rows[0]["video_file_3"] == ""
    assert rows[0]["start_5"] == 0
