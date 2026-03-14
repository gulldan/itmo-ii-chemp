"""Submission writer stage for the V5 baseline."""

from __future__ import annotations

import csv
from collections.abc import Callable, Sequence

from v5.contracts import QueryEntry, SearchHit

SUBMISSION_COLUMNS = ["entry_id"] + [
    field
    for index in range(1, 6)
    for field in (f"video_file_{index}", f"start_{index}", f"end_{index}")
]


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
    time_unit: str = "ms",
) -> list[dict[str, object]]:
    """Build rows for the required hackathon submission format.

    Args:
        queries: Query entries to resolve.
        search_fn: Search callable that returns ranked hits for a query.
        top_k: Number of predictions to request per query.
        time_unit: Output timestamp unit, either ``"ms"`` or ``"sec"``.

    Returns:
        Submission rows in the official flat CSV shape.
    """
    rows: list[dict[str, object]] = []
    requested_k = min(top_k, 5)
    for query in queries:
        hits = list(search_fn(query.query, requested_k))[:requested_k]
        row: dict[str, object] = {"entry_id": query.entry_id}

        for index in range(5):
            if index < len(hits):
                hit = hits[index]
                row[f"video_file_{index + 1}"] = hit.video_file
                row[f"start_{index + 1}"] = _submission_time(hit.start_ms, time_unit)
                row[f"end_{index + 1}"] = _submission_time(hit.end_ms, time_unit)
            else:
                row[f"video_file_{index + 1}"] = ""
                row[f"start_{index + 1}"] = 0
                row[f"end_{index + 1}"] = 0

        rows.append(row)

    return rows


def write_submission_csv(rows: Sequence[dict[str, object]], output_path: str) -> None:
    """Write submission rows to disk in CSV format.

    Args:
        rows: Submission rows to persist.
        output_path: Destination CSV path.
    """
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUBMISSION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
