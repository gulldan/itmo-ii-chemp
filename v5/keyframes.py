"""Offline keyframe extraction for fragment-level visual retrieval."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
from loguru import logger

from v5.contracts import FragmentRecord


def extract_fragment_keyframes(
    video_path: str,
    fragments: list[FragmentRecord],
    *,
    cache_dir: str,
    jpeg_quality: int = 85,
) -> list[str | None]:
    """Extract one midpoint keyframe per fragment and cache it on disk.

    Args:
        video_path: Absolute path to the source video file.
        fragments: Fragment records whose midpoint frames should be extracted.
        cache_dir: Directory where cached JPEG frames are stored.
        jpeg_quality: JPEG quality passed to OpenCV.

    Returns:
        List aligned with ``fragments``. Each item is a cached JPEG path or
        ``None`` when extraction failed for that fragment.
    """
    if not fragments:
        return []

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    cached_paths: list[str | None] = [None] * len(fragments)
    missing_indexes: list[int] = []

    for index, fragment in enumerate(fragments):
        cache_key = _frame_cache_key(video_path, fragment.fragment_id)
        frame_path = cache_root / f"{cache_key}.jpg"
        missing_marker = cache_root / f"{cache_key}.missing"
        if frame_path.is_file() and frame_path.stat().st_size > 0:
            cached_paths[index] = str(frame_path)
        elif missing_marker.is_file():
            cached_paths[index] = None
        else:
            missing_indexes.append(index)

    if not missing_indexes:
        return cached_paths

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        logger.warning("failed to open video for keyframe extraction: {}", video_path)
        return cached_paths

    try:
        for index in missing_indexes:
            fragment = fragments[index]
            midpoint_ms = (fragment.start_ms + fragment.end_ms) // 2
            cache_key = _frame_cache_key(video_path, fragment.fragment_id)
            frame_path = cache_root / f"{cache_key}.jpg"
            missing_marker = cache_root / f"{cache_key}.missing"

            capture.set(cv2.CAP_PROP_POS_MSEC, float(midpoint_ms))
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                logger.warning("failed to read midpoint frame: {}@{}ms", video_path, midpoint_ms)
                missing_marker.touch()
                continue

            written = cv2.imwrite(
                str(frame_path),
                frame_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)],
            )
            if not written or not frame_path.is_file() or frame_path.stat().st_size == 0:
                logger.warning("failed to write keyframe jpeg: {}", frame_path)
                missing_marker.touch()
                continue
            if missing_marker.exists():
                missing_marker.unlink()
            cached_paths[index] = str(frame_path)
    finally:
        capture.release()

    return cached_paths


def _frame_cache_key(video_path: str, fragment_id: str) -> str:
    """Return a stable cache key for one fragment midpoint frame."""
    digest = hashlib.sha256()
    digest.update(video_path.encode("utf-8"))
    digest.update(b"\0")
    digest.update(fragment_id.encode("utf-8"))
    return digest.hexdigest()
