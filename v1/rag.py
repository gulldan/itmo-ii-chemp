"""RAG context building from search results."""

from __future__ import annotations

from typing import Sequence

from v1.index import fmt_time
from v1.scene import Scene


def build_rag_context(
    hits: Sequence[dict],
    all_scenes: Sequence[Scene],
    expand: int = 1,
) -> str:
    """Build context from search hits plus neighbor scenes.

    Args:
        hits: Search results.
        all_scenes: All scenes.
        expand: Number of neighbor scenes on each side.

    Returns:
        Formatted string with timecodes for LLM.
    """
    idx_map = {s.scene_id: i for i, s in enumerate(all_scenes)}
    seen: set[str] = set()
    parts: list[str] = []
    for h in hits:
        c = idx_map.get(h["scene_id"])
        if c is None:
            continue
        for off in range(-expand, expand + 1):
            ni = c + off
            if 0 <= ni < len(all_scenes) and all_scenes[ni].scene_id not in seen:
                seen.add(all_scenes[ni].scene_id)
                s = all_scenes[ni]
                tag = " << HIT" if ni == c else ""
                parts.append(f"[{fmt_time(s.start_ms)}-{fmt_time(s.end_ms)}]{tag}: {s.scene_text or '[no dialogue]'}")
        parts.append("")
    return "\n".join(parts)


def build_rag_prompt(query: str, context: str) -> str:
    """Build a RAG prompt for an LLM.

    Args:
        query: User question.
        context: Scene context string.

    Returns:
        Complete prompt string.
    """
    return (
        "You are a movie assistant. Answer based on the context, cite timecodes.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    )
