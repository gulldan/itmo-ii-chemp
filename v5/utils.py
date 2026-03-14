"""Small shared utilities for V5."""

from __future__ import annotations


def fmt_time(ms: int) -> str:
    """Format milliseconds as ``H:MM:SS`` or ``M:SS``."""
    total = ms // 1000
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
