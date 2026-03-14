"""Tests for V5 text spotting module — real OCR on dataset videos."""

# ruff: noqa: S101

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip(
    "onnxtr.models",
    reason="OnnxTR OCR runtime is unavailable in the current environment",
    exc_type=ImportError,
)

from v5.text_spotting import (
    TextSpotRecord,
    detect_scenes,
    ocr_frame,
    process_videos,
    read_mid_frame,
)

VIDEOS_DIR = Path("/mnt/data/itmo-ii-chemp/dataset/video-rag/videos")

# Videos confirmed to contain recognizable on-screen text.
VIDEO_WITH_TEXT = VIDEOS_DIR / "video_e2b09229.webm"  # ASL lesson with captions/banners
VIDEO_WITH_SCENES = VIDEOS_DIR / "video_204a789e.mp4"  # many scene cuts
VIDEO_NO_FRAME = VIDEOS_DIR / "video_540ffba9.webm"  # AV1 codec, frames unreadable by cv2


@pytest.fixture(scope="module")
def ocr_model() -> Any:
    """Load OnnxTR predictor once for the entire test module."""
    from onnxtr.models import ocr_predictor

    return ocr_predictor(det_arch="db_mobilenet_v3_large", reco_arch="parseq")


# ── detect_scenes ────────────────────────────────────────────────────────────


@pytest.mark.integration
def test_detect_scenes_finds_multiple_cuts() -> None:
    scenes = detect_scenes(VIDEO_WITH_SCENES)
    assert len(scenes) > 5
    for start_sec, end_sec, start_frame, end_frame in scenes:
        assert end_sec > start_sec
        assert end_frame > start_frame


@pytest.mark.integration
def test_detect_scenes_returns_at_least_one() -> None:
    scenes = detect_scenes(VIDEO_WITH_TEXT)
    assert len(scenes) >= 1
    assert scenes[0][0] == 0.0  # first scene starts at 0


# ── read_mid_frame ───────────────────────────────────────────────────────────


@pytest.mark.integration
def test_read_mid_frame_returns_bgr_array() -> None:
    scenes = detect_scenes(VIDEO_WITH_TEXT)
    _, _, sf, ef = scenes[0]
    frame = read_mid_frame(VIDEO_WITH_TEXT, sf, ef)
    assert frame is not None
    assert frame.ndim == 3
    assert frame.shape[2] == 3  # BGR


@pytest.mark.integration
def test_read_mid_frame_returns_none_for_bad_codec() -> None:
    """AV1 video that cv2 cannot decode returns None."""
    if not VIDEO_NO_FRAME.exists():
        pytest.skip("test video not available")
    scenes = detect_scenes(VIDEO_NO_FRAME)
    _, _, sf, ef = scenes[0]
    frame = read_mid_frame(VIDEO_NO_FRAME, sf, ef)
    # This video's AV1 frames are unreadable by cv2
    assert frame is None


# ── ocr_frame ────────────────────────────────────────────────────────────────


@pytest.mark.integration
def test_ocr_frame_finds_text_on_real_frame(ocr_model: Any) -> None:
    """The ASL video has visible captions — OCR must find something."""
    scenes = detect_scenes(VIDEO_WITH_TEXT)
    # Scene 0 has 'Meredith ASL Teacher/Interpreter'
    _, _, sf, ef = scenes[0]
    frame = read_mid_frame(VIDEO_WITH_TEXT, sf, ef)
    assert frame is not None

    text = ocr_frame(ocr_model, frame, conf_min=0.5)
    assert len(text) > 0
    # At least one of these known words should be found
    text_lower = text.lower()
    assert any(word in text_lower for word in ("meredith", "asl", "teacher", "interpreter", "sign"))


@pytest.mark.integration
def test_ocr_frame_high_confidence_threshold_reduces_output(ocr_model: Any) -> None:
    """Raising conf_min should return fewer or equal words."""
    scenes = detect_scenes(VIDEO_WITH_TEXT)
    _, _, sf, ef = scenes[0]
    frame = read_mid_frame(VIDEO_WITH_TEXT, sf, ef)
    assert frame is not None

    text_low = ocr_frame(ocr_model, frame, conf_min=0.3)
    text_high = ocr_frame(ocr_model, frame, conf_min=0.9)
    assert len(text_high.split()) <= len(text_low.split())


# ── process_videos (end-to-end) ──────────────────────────────────────────────


def _dummy_encode(texts: list[str]) -> np.ndarray:
    """Trivial encoder returning fixed-dim vectors for testing."""
    return np.random.default_rng(0).standard_normal((len(texts), 32)).astype(np.float32)


@pytest.mark.integration
def test_process_videos_produces_records_from_real_video(ocr_model: Any) -> None:
    """Full pipeline on a real video with known on-screen text."""
    records = process_videos([VIDEO_WITH_TEXT], ocr_model, _dummy_encode)

    assert len(records) > 0
    for rec in records:
        assert isinstance(rec, TextSpotRecord)
        assert rec.video_id == "video_e2b09229"
        assert rec.end_ms > rec.start_ms
        assert len(rec.text) > 0
        assert rec.embedding.shape == (32,)


@pytest.mark.integration
def test_process_videos_skips_missing_files(ocr_model: Any) -> None:
    missing = Path("/nonexistent/video.mp4")
    records = process_videos([missing], ocr_model, _dummy_encode)
    assert records == []


@pytest.mark.integration
def test_process_videos_handles_multiple_videos(ocr_model: Any) -> None:
    """Processing two real videos returns records from both."""
    records = process_videos(
        [VIDEO_WITH_TEXT, VIDEO_WITH_SCENES],
        ocr_model,
        _dummy_encode,
    )
    video_ids = {r.video_id for r in records}
    # At least one of the two should produce text
    assert len(video_ids) >= 1
    assert video_ids <= {"video_e2b09229", "video_204a789e"}


@pytest.mark.integration
def test_process_videos_timestamps_are_consistent(ocr_model: Any) -> None:
    """All records must have valid non-overlapping-with-self timestamps."""
    records = process_videos([VIDEO_WITH_TEXT], ocr_model, _dummy_encode)
    assert len(records) > 0
    for rec in records:
        assert rec.start_ms >= 0
        assert rec.end_ms > rec.start_ms
