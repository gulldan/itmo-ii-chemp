"""Submission writer stage for the V5 baseline."""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence

from tqdm.auto import tqdm

from v5.contracts import QueryEntry, SearchHit, canonical_video_file


def submission_columns(id_column: str = "entry_id") -> list[str]:
    """Return the flat submission CSV columns for one identifier field."""
    return [id_column] + [field for index in range(1, 6) for field in (f"video_file_{index}", f"start_{index}", f"end_{index}")]


SUBMISSION_COLUMNS = submission_columns()


def _empty_submission_time(time_unit: str) -> float | int:
    """Return the empty timestamp placeholder for the requested unit."""
    return 0.0 if time_unit == "sec" else 0


def _resolve_id_column(queries: Sequence[QueryEntry], id_column: str | None) -> str:
    """Resolve which identifier column the submission should emit."""
    if id_column is not None:
        return id_column
    if not queries:
        return "entry_id"
    return queries[0].id_column


def _submission_video_file(video_file: str) -> str:
    """Convert an internal video reference into the Kaggle submission value."""
    return canonical_video_file(video_file)


def _submission_time(value_ms: int, time_unit: str) -> float | int:
    """Convert millisecond timestamps into the requested submission unit.

    Args:
        value_ms: Timestamp in milliseconds.
        time_unit: Output unit, either ``"ms"`` or ``"sec"``.

    Returns:
        Timestamp formatted for the submission row.
    """
    if time_unit == "sec":
        return round(value_ms / 1000.0, 3)
    return value_ms


def build_submission_rows(
    queries: Sequence[QueryEntry],
    search_fn: Callable[[str, int], list[SearchHit]],
    *,
    top_k: int = 5,
    time_unit: str = "sec",
    id_column: str | None = None,
    show_progress: bool = False,
    progress_desc: str = "submit queries",
) -> list[dict[str, object]]:
    """Build rows for the required hackathon submission format.

    Args:
        queries: Query entries to resolve.
        search_fn: Search callable that returns ranked hits for a query.
        top_k: Number of predictions to request per query.
        time_unit: Output timestamp unit, either ``"ms"`` or ``"sec"``.
        id_column: Override the leading identifier column name.
        show_progress: Whether to render a tqdm progress bar.
        progress_desc: Description shown next to the progress bar.

    Returns:
        Submission rows in the official flat CSV shape.
    """
    rows: list[dict[str, object]] = []
    requested_k = min(top_k, 5)
    resolved_id_column = _resolve_id_column(queries, id_column)
    empty_time = _empty_submission_time(time_unit)
    query_iterator = tqdm(queries, desc=progress_desc, unit="query", disable=not show_progress)
    for query in query_iterator:
        hits = list(search_fn(query.query, requested_k))[:requested_k]
        row: dict[str, object] = {resolved_id_column: query.entry_id}
        padded_hits = list(hits)
        if padded_hits:
            padded_hits.extend([padded_hits[-1]] * (5 - len(padded_hits)))

        for index in range(5):
            if index < len(padded_hits):
                hit = padded_hits[index]
                row[f"video_file_{index + 1}"] = _submission_video_file(hit.video_file)
                row[f"start_{index + 1}"] = _submission_time(hit.start_ms, time_unit)
                row[f"end_{index + 1}"] = _submission_time(hit.end_ms, time_unit)
            else:
                row[f"video_file_{index + 1}"] = ""
                row[f"start_{index + 1}"] = empty_time
                row[f"end_{index + 1}"] = empty_time

        rows.append(row)

    query_iterator.close()
    return rows


def write_submission_csv(rows: Sequence[dict[str, object]], output_path: str, *, id_column: str | None = None) -> None:
    """Write submission rows to disk in CSV format.

    Args:
        rows: Submission rows to persist.
        output_path: Destination CSV path.
        id_column: Override the leading identifier column name.
    """
    resolved_id_column = id_column
    if resolved_id_column is None and rows:
        first_key = next(iter(rows[0]))
        resolved_id_column = first_key
    fieldnames = submission_columns(resolved_id_column or "entry_id")

    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
