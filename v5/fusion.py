"""Residual late-fusion helpers for combining heterogeneous retrieval heads."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from v5.config import Config
from v5.contracts import SearchHit
from v5.search_runtime import same_fragment


def residual_fuse_hits(
    primary_hits: list[SearchHit],
    secondary_hits: list[SearchHit],
    *,
    cfg: Config,
    top_k: int = 5,
    primary_weight: float = 1.0,
    secondary_weight: float = 0.7,
    rrf_k: int = 60,
    secondary_fill_budget: int = 1,
    max_hits_per_video: int | None = None,
) -> list[SearchHit]:
    """Fuse two ranked hit lists while preserving the primary list as the anchor.

    The fusion is deliberately conservative:

    - primary hits remain the main ranked backbone
    - overlapping secondary hits only boost the matching primary candidate
    - unmatched secondary hits can fill a small residual budget after primary selection

    Args:
        primary_hits: Strong anchor list, usually the best leaderboard-aligned system.
        secondary_hits: Auxiliary list used for confirmation and limited residual fill-in.
        cfg: Shared retrieval config with dedupe thresholds.
        top_k: Final number of hits to return.
        primary_weight: Rank-fusion weight for primary hits.
        secondary_weight: Rank-fusion weight for secondary hits.
        rrf_k: Reciprocal-rank fusion offset.
        secondary_fill_budget: Maximum number of secondary-only hits in the final list.
        max_hits_per_video: Optional per-video cap override.

    Returns:
        Fused ranked hits with same-video dedupe applied.
    """
    if top_k <= 0:
        return []

    per_video_cap = max_hits_per_video or cfg.max_hits_per_video
    midpoint_ms_threshold = int(cfg.dedupe_midpoint_sec * 1000)

    boosted_primary: list[SearchHit] = [
        replace(hit, score=primary_weight / (rrf_k + rank)) for rank, hit in enumerate(primary_hits[:top_k], start=1)
    ]
    residual_candidates: list[SearchHit] = []

    for rank, hit in enumerate(secondary_hits[:top_k], start=1):
        fused_score = secondary_weight / (rrf_k + rank)
        matched_primary_index = _find_matching_hit(
            hit,
            boosted_primary,
            cfg,
            midpoint_ms_threshold=midpoint_ms_threshold,
        )
        if matched_primary_index is not None:
            primary_hit = boosted_primary[matched_primary_index]
            boosted_primary[matched_primary_index] = replace(primary_hit, score=primary_hit.score + fused_score)
            continue
        residual_candidates.append(replace(hit, score=fused_score))

    boosted_primary.sort(key=lambda item: item.score, reverse=True)
    selected_primary = _select_distinct_hits(
        boosted_primary,
        cfg,
        limit=max(top_k - max(secondary_fill_budget, 0), 1),
        per_video_cap=per_video_cap,
        midpoint_ms_threshold=midpoint_ms_threshold,
    )

    selected: list[SearchHit] = list(selected_primary)
    remaining_slots = top_k - len(selected)
    if remaining_slots <= 0:
        return selected[:top_k]

    selected_residual = _select_distinct_hits(
        residual_candidates,
        cfg,
        limit=min(remaining_slots, max(secondary_fill_budget, 0)),
        per_video_cap=per_video_cap,
        midpoint_ms_threshold=midpoint_ms_threshold,
        existing_hits=selected,
    )
    selected.extend(selected_residual)

    if len(selected) >= top_k:
        return selected[:top_k]

    backfill_pool = [hit for hit in boosted_primary if hit.fragment_id not in {item.fragment_id for item in selected}]
    backfill_hits = _select_distinct_hits(
        backfill_pool,
        cfg,
        limit=top_k - len(selected),
        per_video_cap=per_video_cap,
        midpoint_ms_threshold=midpoint_ms_threshold,
        existing_hits=selected,
    )
    selected.extend(backfill_hits)
    return selected[:top_k]


def _find_matching_hit(
    candidate: SearchHit,
    hits: list[SearchHit],
    cfg: Config,
    *,
    midpoint_ms_threshold: int,
) -> int | None:
    """Return the matching hit index when two results point to the same local event."""
    for index, hit in enumerate(hits):
        if same_fragment(
            candidate,
            hit,
            iou_threshold=cfg.dedupe_iou_threshold,
            containment_threshold=cfg.dedupe_containment_threshold,
            midpoint_ms_threshold=midpoint_ms_threshold,
        ):
            return index
    return None


def _select_distinct_hits(
    hits: list[SearchHit],
    cfg: Config,
    *,
    limit: int,
    per_video_cap: int,
    midpoint_ms_threshold: int,
    existing_hits: list[SearchHit] | None = None,
) -> list[SearchHit]:
    """Greedily select non-duplicate hits under a per-video cap."""
    if limit <= 0 or per_video_cap <= 0:
        return []

    selected = list(existing_hits or [])
    selected_new: list[SearchHit] = []
    hits_per_video: defaultdict[str, int] = defaultdict(int)
    for hit in selected:
        hits_per_video[hit.video_file] += 1

    for hit in hits:
        if hits_per_video[hit.video_file] >= per_video_cap:
            continue
        if any(
            same_fragment(
                hit,
                existing,
                iou_threshold=cfg.dedupe_iou_threshold,
                containment_threshold=cfg.dedupe_containment_threshold,
                midpoint_ms_threshold=midpoint_ms_threshold,
            )
            for existing in selected
            if existing.video_file == hit.video_file
        ):
            continue
        selected.append(hit)
        selected_new.append(hit)
        hits_per_video[hit.video_file] += 1
        if len(selected_new) >= limit:
            break

    return selected_new
