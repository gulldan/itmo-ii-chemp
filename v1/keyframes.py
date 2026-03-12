"""Keyframe extraction from video scenes."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def extract_keyframes(
    video_path: str,
    scenes: Sequence[tuple[int, int]],
    output_dir: str,
    n_frames: int = 3,
) -> list[list[str]]:
    """Extract evenly-spaced keyframes from each scene.

    Takes ``n_frames`` evenly distributed frames with a 10% margin
    from scene edges.

    Args:
        video_path: Path to the video file.
        scenes: ``(start_ms, end_ms)`` intervals.
        output_dir: Directory for JPEG files.
        n_frames: Frames per scene.

    Returns:
        Paths to frames, grouped by scene.
    """
    cap = cv2.VideoCapture(video_path)
    all_paths: list[list[str]] = []

    for idx, (start_ms, end_ms) in enumerate(scenes):
        margin = int((end_ms - start_ms) * 0.1)
        s, e = start_ms + margin, end_ms - margin
        if s >= e:
            s, e = start_ms, end_ms

        positions = [(s + e) // 2] if n_frames == 1 else np.linspace(s, e, n_frames, dtype=int).tolist()

        frame_paths: list[str] = []
        for fi, pos_ms in enumerate(positions):
            cap.set(cv2.CAP_PROP_POS_MSEC, pos_ms)
            ret, frame = cap.read()
            if not ret:
                continue
            path = f"{output_dir}/s{idx:04d}_kf{fi}.jpg"
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_paths.append(path)
        all_paths.append(frame_paths)

    cap.release()
    print(f"Extracted {sum(len(p) for p in all_paths)} keyframes for {len(scenes)} scenes")
    return all_paths
