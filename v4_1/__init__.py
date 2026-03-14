"""V4.1 scene-first retrieval package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from v4_1.config import Config

if TYPE_CHECKING:
    from v4_1.pipeline import Pipeline

__all__ = ["Config", "Pipeline"]


def __getattr__(name: str) -> Any:
    """Lazy-load heavy objects only when requested."""
    if name == "Pipeline":
        from v4_1.pipeline import Pipeline

        return Pipeline
    raise AttributeError(name)
