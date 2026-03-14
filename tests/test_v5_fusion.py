"""Tests for residual late fusion of heterogeneous retrieval heads."""

# ruff: noqa: S101

from v5.config import Config
from v5.contracts import SearchHit
from v5.fusion import residual_fuse_hits


def test_residual_fusion_boosts_primary_hit_from_secondary_confirmation() -> None:
    cfg = Config()
    primary = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=0.9, fragment_id="p1"),
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=0.8, fragment_id="p2"),
    ]
    secondary = [
        SearchHit(video_file="a.mp4", start_ms=5_000, end_ms=65_000, score=0.7, fragment_id="s1"),
    ]

    fused = residual_fuse_hits(primary, secondary, cfg=cfg, top_k=2, secondary_fill_budget=1)

    assert [hit.video_file for hit in fused] == ["a.mp4", "b.mp4"]
    assert fused[0].fragment_id == "p1"
    assert fused[0].score > fused[1].score


def test_residual_fusion_can_fill_tail_with_secondary_only_hit() -> None:
    cfg = Config(max_hits_per_video=2)
    primary = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=0.9, fragment_id="p1"),
        SearchHit(video_file="a.mp4", start_ms=70_000, end_ms=130_000, score=0.8, fragment_id="p2"),
    ]
    secondary = [
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=0.85, fragment_id="s1"),
    ]

    fused = residual_fuse_hits(primary, secondary, cfg=cfg, top_k=3, secondary_fill_budget=1)

    assert [hit.fragment_id for hit in fused] == ["p1", "p2", "s1"]


def test_residual_fusion_respects_zero_secondary_budget() -> None:
    cfg = Config()
    primary = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=0.9, fragment_id="p1"),
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=0.8, fragment_id="p2"),
    ]
    secondary = [
        SearchHit(video_file="c.mp4", start_ms=0, end_ms=60_000, score=0.95, fragment_id="s1"),
    ]

    fused = residual_fuse_hits(primary, secondary, cfg=cfg, top_k=2, secondary_fill_budget=0)

    assert [hit.fragment_id for hit in fused] == ["p1", "p2"]
