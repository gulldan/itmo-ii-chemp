"""Tests for V5 runtime orchestration."""

# ruff: noqa: S101

import numpy as np

from v5.config import Config
from v5.contracts import SceneRecord
from v5.runtime import Pipeline


class _FakeTextEncoder:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(texts)
        return self.vectors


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
    pipe.text_encoder = _FakeTextEncoder(np.ones((1, 2), dtype=np.float32))

    pipe.warm_text_encoder()

    assert pipe.scene_text_vectors.size == 0
    assert pipe.text_encoder.calls == []


def test_pipeline_encodes_scene_vectors_for_scene_then_fragment() -> None:
    pipe = Pipeline(Config(dense_search_strategy="scene_then_fragment"))
    pipe.scenes = [_scene()]
    fake = _FakeTextEncoder(np.ones((1, 2), dtype=np.float32))
    pipe.text_encoder = fake

    pipe.warm_text_encoder()

    assert fake.calls == [["alpha beta gamma"]]
    assert pipe.scene_text_vectors.shape == (1, 2)
