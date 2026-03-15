"""Tests for fragment midpoint keyframe caching."""

# ruff: noqa: S101

from pathlib import Path

import pytest

from v5.contracts import FragmentRecord
from v5.keyframes import extract_fragment_keyframes


class _ClosedCapture:
    def isOpened(self) -> bool:  # noqa: N802
        return False

    def release(self) -> None:
        return None


class _FailingCapture:
    def isOpened(self) -> bool:  # noqa: N802
        return True

    def set(self, prop_id: int, value: float) -> bool:
        del prop_id, value
        return True

    def read(self) -> tuple[bool, None]:
        return False, None

    def release(self) -> None:
        return None


def test_extract_fragment_keyframes_skips_cached_missing_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fragment = FragmentRecord(
        fragment_id="f1",
        scene_id="s1",
        video_file="a.mp4",
        start_ms=0,
        end_ms=10_000,
        text="alpha",
    )
    cache_dir = tmp_path / "frames"
    cache_dir.mkdir()
    (cache_dir / "placeholder.missing").touch()

    def fail_if_called(video_path: str) -> _ClosedCapture:
        raise AssertionError(f"VideoCapture should not be used when missing markers are cached: {video_path}")

    monkeypatch.setattr("v5.keyframes._frame_cache_key", lambda _video_path, _fragment_id: "placeholder")
    monkeypatch.setattr("v5.keyframes.cv2.VideoCapture", fail_if_called)

    paths = extract_fragment_keyframes("video.mp4", [fragment], cache_dir=str(cache_dir))

    assert paths == [None]


def test_extract_fragment_keyframes_persists_missing_marker_on_read_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fragment = FragmentRecord(
        fragment_id="f1",
        scene_id="s1",
        video_file="a.mp4",
        start_ms=0,
        end_ms=10_000,
        text="alpha",
    )
    cache_dir = tmp_path / "frames"
    monkeypatch.setattr("v5.keyframes.cv2.VideoCapture", lambda _video_path: _FailingCapture())

    paths = extract_fragment_keyframes("video.mp4", [fragment], cache_dir=str(cache_dir))

    assert paths == [None]
    assert list(cache_dir.glob("*.missing"))
