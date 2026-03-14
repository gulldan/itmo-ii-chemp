"""Tests for V5 fragment construction."""

# ruff: noqa: S101

from v5.config import Config
from v5.contracts import SubtitleEntry, VideoAsset
from v5.fragment_builder import FragmentBuilder


def test_fragment_builder_produces_short_adjacent_windows() -> None:
    builder = FragmentBuilder(Config(fragment_window_sec=10.0, fragment_stride_sec=5.0, max_span_entries=2))
    asset = VideoAsset(video_file="clip.mp4")
    entries = [
        SubtitleEntry(start_ms=0, end_ms=2_000, text="first line"),
        SubtitleEntry(start_ms=2_100, end_ms=4_000, text="second line"),
        SubtitleEntry(start_ms=8_000, end_ms=10_000, text="third line"),
    ]

    built = builder.build(asset, entries)

    assert built is not None
    assert built.scene.start_ms == 0
    assert built.scene.end_ms == 10_000
    assert any(fragment.text == "first line second line" for fragment in built.fragments)
    assert any(fragment.start_ms == 8_000 and fragment.end_ms == 10_000 for fragment in built.fragments)
