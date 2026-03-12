"""Scene dataclass and scene detection via PySceneDetect."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scenedetect import SceneManager, open_video
from scenedetect.detectors import AdaptiveDetector, ContentDetector, ThresholdDetector


@dataclass
class Scene:
    """Atomic index unit — a single scene.

    Attributes:
        scene_id: Unique identifier.
        title_id: Movie/episode identifier.
        start_ms: Scene start (ms).
        end_ms: Scene end (ms).
        keyframe_paths: Paths to keyframe images.
        subtitle_text: Dialogue text.
        ocr_text: OCR text from frames.
    """

    scene_id: str = ""
    title_id: str = ""
    start_ms: int = 0
    end_ms: int = 0
    keyframe_paths: list[str] = field(default_factory=list)
    subtitle_text: str = ""
    ocr_text: str = ""

    @property
    def duration_sec(self) -> float:
        """Scene duration in seconds."""
        return (self.end_ms - self.start_ms) / 1000.0

    @property
    def scene_text(self) -> str:
        """Combined text (subtitles + OCR) for embedding."""
        parts = [p for p in (self.subtitle_text, self.ocr_text) if p.strip()]
        return " ".join(parts)


def detect_scenes(
    video_path: str,
    detector_type: str = "adaptive",
    min_sec: float = 5.0,
    max_sec: float = 45.0,
) -> list[tuple[int, int]]:
    """Detect scene boundaries, merge short scenes, split long ones.

    Args:
        video_path: Path to the video file.
        detector_type: adaptive, content, or threshold.
        min_sec: Minimum scene duration.
        max_sec: Maximum scene duration.

    Returns:
        List of ``(start_ms, end_ms)`` tuples.
    """
    video = open_video(video_path)
    fps = video.frame_rate
    sm = SceneManager()

    detectors = {
        "adaptive": lambda: AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=int(min_sec * fps)),
        "content": lambda: ContentDetector(threshold=27.0, min_scene_len=int(min_sec * fps)),
        "threshold": lambda: ThresholdDetector(threshold=12),
    }
    sm.add_detector(detectors[detector_type]())
    sm.detect_scenes(video, show_progress=True)

    raw = [(int(s.get_seconds() * 1000), int(e.get_seconds() * 1000)) for s, e in sm.get_scene_list()]

    # Merge short scenes
    merged: list[tuple[int, int]] = []
    for s, e in raw:
        if merged and (e - merged[-1][0]) / 1000 < min_sec:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Split long scenes
    max_ms = int(max_sec * 1000)
    final: list[tuple[int, int]] = []
    for s, e in merged:
        if (e - s) <= max_ms:
            final.append((s, e))
        else:
            pos = s
            while pos < e:
                final.append((pos, min(pos + max_ms, e)))
                pos += max_ms

    durations = [(e - s) / 1000 for s, e in final]
    print(
        f"{len(raw)} raw -> {len(merged)} merged -> {len(final)} final | "
        f"dur: {min(durations):.1f}-{max(durations):.1f}s, mean={np.mean(durations):.1f}s"
    )
    return final
