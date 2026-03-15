"""Tests for V5 runtime orchestration."""

# ruff: noqa: S101

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from v5.config import (
    DEFAULT_VISUAL_FRAME_CACHE_DIR,
    LEGACY_VISUAL_FRAME_CACHE_DIR,
    Config,
    resolve_visual_frame_cache_dir,
)
from v5.contracts import SceneRecord
from v5.runtime import Pipeline


class _FakeTextEncoder:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(texts)
        return self.vectors


class _FakeSearchService:
    def search(self, query: str, text_encoder: object, **kwargs: object) -> list[object]:
        del query, text_encoder, kwargs
        return []


def _scene() -> SceneRecord:
    return SceneRecord(
        scene_id="scene-1",
        title_id="video-1",
        video_file="videos/video_1.mp4",
        start_ms=0,
        end_ms=10_000,
        subtitle_text="alpha beta gamma",
    )


def test_pipeline_skips_scene_vector_warmup_for_fragment_only() -> None:
    pipe = Pipeline(Config(dense_search_strategy="fragment_only"))
    pipe.scenes = [_scene()]
    pipe.text_encoder = cast("Any", _FakeTextEncoder(np.ones((1, 2), dtype=np.float32)))

    pipe.warm_text_encoder()

    assert pipe.scene_text_vectors.size == 0
    assert pipe.text_encoder is not None
    fake_encoder = cast("Any", pipe.text_encoder)
    assert fake_encoder.calls == []


def test_pipeline_encodes_scene_vectors_for_scene_then_fragment() -> None:
    pipe = Pipeline(Config(dense_search_strategy="scene_then_fragment"))
    pipe.scenes = [_scene()]
    fake = _FakeTextEncoder(np.ones((1, 2), dtype=np.float32))
    pipe.text_encoder = cast("Any", fake)

    pipe.warm_text_encoder()

    assert fake.calls == [["alpha beta gamma"]]
    assert pipe.scene_text_vectors.shape == (1, 2)


def test_pipeline_passes_show_progress_into_text_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _RecorderTextEncoder:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            captured["model_name"] = model_name
            captured.update(kwargs)

    monkeypatch.setattr("v5.runtime.TextEncoder", _RecorderTextEncoder)

    pipe = Pipeline(Config(text_model_name="Qwen/Qwen3-VL-Embedding-2B", show_progress=False))
    pipe.warm_text_encoder()

    assert captured["model_name"] == "Qwen/Qwen3-VL-Embedding-2B"
    assert captured["show_progress"] is False


def test_pipeline_search_trace_logging_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[str] = []

    def _record(message: str, *args: object) -> None:
        del args
        recorded.append(message)

    monkeypatch.setattr("v5.runtime.logger.info", _record)

    quiet_pipe = Pipeline(Config(trace_search_logging=False))
    quiet_pipe.text_encoder = cast("Any", object())
    quiet_pipe.search_service = cast("Any", _FakeSearchService())
    quiet_pipe.search("alpha")
    assert recorded == []

    recorded.clear()
    verbose_pipe = Pipeline(Config(trace_search_logging=True))
    verbose_pipe.text_encoder = cast("Any", object())
    verbose_pipe.search_service = cast("Any", _FakeSearchService())
    verbose_pipe.search("alpha")
    assert recorded == ["search: {:.4f}s (encoder_init={:.4f}s), query={!r}, {} results"]


def test_resolve_visual_frame_cache_dir_reuses_legacy_shared_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output_dir = tmp_path / "output"
    shared = output_dir / "v5_fragment_keyframes_shared"
    legacy = output_dir / "v5_fragment_keyframes"
    output_dir.mkdir()
    legacy.mkdir()
    monkeypatch.chdir(tmp_path)

    assert resolve_visual_frame_cache_dir(DEFAULT_VISUAL_FRAME_CACHE_DIR) == str(Path(LEGACY_VISUAL_FRAME_CACHE_DIR))

    shared.mkdir()
    assert resolve_visual_frame_cache_dir(DEFAULT_VISUAL_FRAME_CACHE_DIR) == str(Path(DEFAULT_VISUAL_FRAME_CACHE_DIR))
