"""Lightweight subtitle parsers used by the V5 preprocessing pipeline."""

from __future__ import annotations

import pysrt
import webvtt


def parse_srt(srt_path: str) -> list[dict[str, int | str]]:
    """Parse an SRT subtitle file into timestamped rows.

    Args:
        srt_path: Path to the ``.srt`` subtitle file.

    Returns:
        Parsed subtitle rows with millisecond timestamps.
    """
    subs = pysrt.open(srt_path)
    entries: list[dict[str, int | str]] = []
    for sub in subs:
        entries.append(
            {
                "start_ms": (sub.start.hours * 3_600 + sub.start.minutes * 60 + sub.start.seconds) * 1000
                + sub.start.milliseconds,
                "end_ms": (sub.end.hours * 3_600 + sub.end.minutes * 60 + sub.end.seconds) * 1000 + sub.end.milliseconds,
                "text": sub.text.replace("\n", " ").strip(),
            }
        )
    return entries


def parse_vtt(vtt_path: str) -> list[dict[str, int | str]]:
    """Parse a WebVTT subtitle file into timestamped rows.

    Args:
        vtt_path: Path to the ``.vtt`` subtitle file.

    Returns:
        Parsed subtitle rows with millisecond timestamps.
    """

    def to_ms(timestamp: str) -> int:
        parts = timestamp.replace(".", ":").split(":")
        return int((float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])) * 1000)

    return [
        {"start_ms": to_ms(chunk.start), "end_ms": to_ms(chunk.end), "text": chunk.text.strip()}
        for chunk in webvtt.read(vtt_path)
    ]
