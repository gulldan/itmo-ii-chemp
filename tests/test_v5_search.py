"""Tests for V5 dense retrieval."""

# ruff: noqa: S101

from typing import Any, cast

import numpy as np
import pytest

from v5.auxiliary_retrieval import MemoryArtifacts, MemoryDocument, OcrArtifacts
from v5.config import Config
from v5.contracts import FragmentRecord, SceneRecord, SearchHit, SubtitleEntry
from v5.index_store import dense_search_fragments
from v5.search_runtime import SearchArtifacts, SearchService
from v5.sparse import SparseBM25, char_trigram_tokenizer, word_tokenizer
from v5.text_encoder import TextEncoder
from v5.topic_router import TopicRouterArtifacts


def test_dense_search_fragments_returns_highest_inner_product_hits() -> None:
    fragments = [
        FragmentRecord(fragment_id="f1", scene_id="s1", video_file="a.mp4", start_ms=0, end_ms=60_000, text="alpha"),
        FragmentRecord(fragment_id="f2", scene_id="s2", video_file="b.mp4", start_ms=0, end_ms=60_000, text="beta"),
        FragmentRecord(fragment_id="f3", scene_id="s3", video_file="c.mp4", start_ms=0, end_ms=60_000, text="gamma"),
    ]
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.6, 0.8],
        ],
        dtype=np.float32,
    )
    query_vectors = np.asarray([[0.9, 0.1]], dtype=np.float32)

    hits = dense_search_fragments(
        Config(retrieval_backend="dense_flat"),
        fragments,
        vectors,
        ["alpha query"],
        query_vectors,
        2,
    )

    assert [hit.fragment_id for hit in hits[:2]] == ["f1", "f3"]


class _DummyEncoder:
    def encode_queries(self, queries: list[str]) -> np.ndarray:
        del queries
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


def _empty_artifacts() -> SearchArtifacts:
    return SearchArtifacts(
        qdrant=None,
        word_bm25=SparseBM25(word_tokenizer),
        char_bm25=SparseBM25(char_trigram_tokenizer),
        scene_word_bm25=SparseBM25(word_tokenizer),
        scene_char_bm25=SparseBM25(char_trigram_tokenizer),
        scenes=[],
        fragments=[],
        scene_text_vectors=np.array([], dtype=np.float32),
        fragment_text_vectors=np.array([], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={},
        fragment_index_by_id={},
        fragment_indexes_by_scene_id={},
        fragment_indexes_by_video_id={},
    )


def test_sparse_bm25_top_k_search_returns_matching_docs() -> None:
    bm25 = SparseBM25(word_tokenizer)
    bm25.fit(["alpha beta", "beta gamma", "alpha piano lesson"])

    hits = bm25.top_k_search("piano alpha", limit=2)

    assert hits[0][0] == 2
    assert len(hits) == 2


def test_scene_then_fragment_search_can_promote_video_level_match() -> None:
    scenes = [
        SceneRecord(scene_id="s1", title_id="a", video_file="a.mp4", start_ms=0, end_ms=120_000, subtitle_text="alpha"),
        SceneRecord(scene_id="s2", title_id="b", video_file="b.mp4", start_ms=0, end_ms=120_000, subtitle_text="beta"),
    ]
    fragments = [
        FragmentRecord(fragment_id="f1", scene_id="s1", video_file="a.mp4", start_ms=0, end_ms=60_000, text="alpha fragment"),
        FragmentRecord(fragment_id="f2", scene_id="s2", video_file="b.mp4", start_ms=0, end_ms=60_000, text="beta fragment"),
    ]
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit(["alpha fragment", "beta fragment"])
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit(["alpha fragment", "beta fragment"])
    scene_word_bm25 = SparseBM25(word_tokenizer)
    scene_word_bm25.fit(["alpha", "beta"])
    scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
    scene_char_bm25.fit(["alpha", "beta"])
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=word_bm25,
        char_bm25=char_bm25,
        scene_word_bm25=scene_word_bm25,
        scene_char_bm25=scene_char_bm25,
        scenes=scenes,
        fragments=fragments,
        scene_text_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        fragment_text_vectors=np.asarray([[0.7, 0.3], [0.8, 0.2]], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1},
        fragment_indexes_by_scene_id={"s1": [0], "s2": [1]},
        fragment_indexes_by_video_id={"a": [0], "b": [1]},
    )
    cfg = Config(
        retrieval_backend="dense_flat",
        dense_search_strategy="scene_then_fragment",
        fragment_lexical_hybrid_enabled=True,
        query_variant_limit=1,
        candidate_limit=4,
        scene_candidate_limit=1,
        scene_fragment_limit=1,
        secondary_rerank_enabled=False,
    )
    service = SearchService(cfg, artifacts)

    hits = service.search("alpha", cast("TextEncoder", _DummyEncoder()), top_k=1, use_secondary_rerank=False)

    assert hits[0].video_file == "a.mp4"


def test_scene_then_fragment_search_works_without_fragment_dense_vectors() -> None:
    scenes = [
        SceneRecord(
            scene_id="s1",
            title_id="a",
            video_file="a.mp4",
            start_ms=0,
            end_ms=120_000,
            subtitle_text="play piano lesson",
        ),
        SceneRecord(
            scene_id="s2",
            title_id="b",
            video_file="b.mp4",
            start_ms=0,
            end_ms=120_000,
            subtitle_text="street interview",
        ),
    ]
    fragments = [
        FragmentRecord(
            fragment_id="f1",
            scene_id="s1",
            video_file="a.mp4",
            start_ms=0,
            end_ms=20_000,
            text="hands on piano keys",
        ),
        FragmentRecord(
            fragment_id="f2",
            scene_id="s1",
            video_file="a.mp4",
            start_ms=20_000,
            end_ms=40_000,
            text="play piano with both hands",
        ),
        FragmentRecord(
            fragment_id="f3",
            scene_id="s2",
            video_file="b.mp4",
            start_ms=0,
            end_ms=20_000,
            text="city crowd talking",
        ),
    ]
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit([fragment.fragment_text for fragment in fragments])
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit([fragment.fragment_text for fragment in fragments])
    scene_word_bm25 = SparseBM25(word_tokenizer)
    scene_word_bm25.fit([scene.scene_text for scene in scenes])
    scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
    scene_char_bm25.fit([scene.scene_text for scene in scenes])
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=word_bm25,
        char_bm25=char_bm25,
        scene_word_bm25=scene_word_bm25,
        scene_char_bm25=scene_char_bm25,
        scenes=scenes,
        fragments=fragments,
        scene_text_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        fragment_text_vectors=np.array([], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1, "f3": 2},
        fragment_indexes_by_scene_id={"s1": [0, 1], "s2": [2]},
        fragment_indexes_by_video_id={"a": [0, 1], "b": [2]},
    )
    cfg = Config(
        retrieval_backend="dense_flat",
        dense_search_strategy="scene_then_fragment",
        fragment_lexical_hybrid_enabled=True,
        query_variant_limit=1,
        candidate_limit=4,
        scene_candidate_limit=1,
        scene_fragment_limit=2,
        secondary_rerank_enabled=False,
    )
    service = SearchService(cfg, artifacts)

    hits = service.search("play piano", cast("TextEncoder", _DummyEncoder()), top_k=1, use_secondary_rerank=False)

    assert hits[0].fragment_id == "f2"


def test_search_caps_results_per_video() -> None:
    scenes = [SceneRecord(scene_id="s1", title_id="a", video_file="a.mp4", start_ms=0, end_ms=120_000, subtitle_text="alpha")]
    fragments = [
        FragmentRecord(fragment_id="f1", scene_id="s1", video_file="a.mp4", start_ms=0, end_ms=20_000, text="alpha"),
        FragmentRecord(fragment_id="f2", scene_id="s1", video_file="a.mp4", start_ms=25_000, end_ms=45_000, text="alpha"),
        FragmentRecord(fragment_id="f3", scene_id="s1", video_file="a.mp4", start_ms=50_000, end_ms=70_000, text="alpha"),
    ]
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit([fragment.fragment_text for fragment in fragments])
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit([fragment.fragment_text for fragment in fragments])
    scene_word_bm25 = SparseBM25(word_tokenizer)
    scene_word_bm25.fit(["alpha"])
    scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
    scene_char_bm25.fit(["alpha"])
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=word_bm25,
        char_bm25=char_bm25,
        scene_word_bm25=scene_word_bm25,
        scene_char_bm25=scene_char_bm25,
        scenes=scenes,
        fragments=fragments,
        scene_text_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        fragment_text_vectors=np.asarray([[1.0, 0.0], [0.99, 0.01], [0.98, 0.02]], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={"s1": 0},
        fragment_index_by_id={"f1": 0, "f2": 1, "f3": 2},
        fragment_indexes_by_scene_id={"s1": [0, 1, 2]},
        fragment_indexes_by_video_id={"a": [0, 1, 2]},
    )
    cfg = Config(
        retrieval_backend="dense_flat",
        dense_search_strategy="fragment_only",
        query_variant_limit=1,
        candidate_limit=5,
        secondary_rerank_enabled=False,
        max_hits_per_video=2,
    )
    service = SearchService(cfg, artifacts)

    hits = service.search("alpha", cast("TextEncoder", _DummyEncoder()), top_k=5, use_secondary_rerank=False)

    assert len(hits) == 2


def test_search_suppresses_same_video_near_duplicates_by_midpoint() -> None:
    scenes = [
        SceneRecord(scene_id="s1", title_id="a", video_file="a.mp4", start_ms=0, end_ms=140_000, subtitle_text="alpha"),
        SceneRecord(scene_id="s2", title_id="b", video_file="b.mp4", start_ms=0, end_ms=140_000, subtitle_text="alpha"),
    ]
    fragments = [
        FragmentRecord(fragment_id="f1", scene_id="s1", video_file="a.mp4", start_ms=0, end_ms=60_000, text="alpha"),
        FragmentRecord(fragment_id="f2", scene_id="s1", video_file="a.mp4", start_ms=5_000, end_ms=65_000, text="alpha"),
        FragmentRecord(fragment_id="f3", scene_id="s2", video_file="b.mp4", start_ms=70_000, end_ms=130_000, text="alpha"),
    ]
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit([fragment.fragment_text for fragment in fragments])
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit([fragment.fragment_text for fragment in fragments])
    scene_word_bm25 = SparseBM25(word_tokenizer)
    scene_word_bm25.fit([scene.scene_text for scene in scenes])
    scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
    scene_char_bm25.fit([scene.scene_text for scene in scenes])
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=word_bm25,
        char_bm25=char_bm25,
        scene_word_bm25=scene_word_bm25,
        scene_char_bm25=scene_char_bm25,
        scenes=scenes,
        fragments=fragments,
        scene_text_vectors=np.asarray([[1.0, 0.0], [0.8, 0.2]], dtype=np.float32),
        fragment_text_vectors=np.asarray([[1.0, 0.0], [0.99, 0.01], [0.8, 0.2]], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1, "f3": 2},
        fragment_indexes_by_scene_id={"s1": [0, 1], "s2": [2]},
        fragment_indexes_by_video_id={"a": [0, 1], "b": [2]},
    )
    cfg = Config(
        retrieval_backend="dense_flat",
        dense_search_strategy="fragment_only",
        query_variant_limit=1,
        candidate_limit=5,
        candidate_hits_per_video=5,
        max_hits_per_video=5,
        secondary_rerank_enabled=False,
        dedupe_midpoint_sec=10.0,
    )
    service = SearchService(cfg, artifacts)

    hits = service.search("alpha", cast("TextEncoder", _DummyEncoder()), top_k=5, use_secondary_rerank=False)

    assert [hit.fragment_id for hit in hits] == ["f1", "f3"]


def test_cluster_support_can_promote_dense_plateau_over_single_spike() -> None:
    service = SearchService(Config(), _empty_artifacts())
    hits = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=1.00, fragment_id="a1"),
        SearchHit(video_file="a.mp4", start_ms=20_000, end_ms=80_000, score=0.99, fragment_id="a2"),
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=1.01, fragment_id="b1"),
    ]

    selected = service._select_diverse_hits(hits, limit=1, per_video_cap=2)  # noqa: SLF001

    assert [hit.fragment_id for hit in selected] == ["a1"]


def test_staged_video_cap_prefers_new_video_before_second_hit_from_same_video() -> None:
    service = SearchService(Config(), _empty_artifacts())
    hits = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=1.00, fragment_id="a1"),
        SearchHit(video_file="a.mp4", start_ms=80_000, end_ms=140_000, score=0.97, fragment_id="a2"),
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=0.95, fragment_id="b1"),
    ]

    selected = service._select_diverse_hits(hits, limit=2, per_video_cap=2)  # noqa: SLF001

    assert [hit.fragment_id for hit in selected] == ["a1", "b1"]


def test_visual_branch_can_add_one_residual_hit_without_overwriting_text_anchor() -> None:
    scenes = [
        SceneRecord(scene_id="s1", title_id="a", video_file="a.mp4", start_ms=0, end_ms=60_000, subtitle_text="alpha"),
        SceneRecord(scene_id="s2", title_id="b", video_file="b.mp4", start_ms=0, end_ms=60_000, subtitle_text="beta"),
    ]
    fragments = [
        FragmentRecord(fragment_id="f1", scene_id="s1", video_file="a.mp4", start_ms=0, end_ms=60_000, text="alpha"),
        FragmentRecord(fragment_id="f2", scene_id="s2", video_file="b.mp4", start_ms=0, end_ms=60_000, text="beta"),
    ]
    fragment_texts = [fragment.fragment_text for fragment in fragments]
    scene_texts = [scene.scene_text for scene in scenes]
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit(fragment_texts)
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit(fragment_texts)
    scene_word_bm25 = SparseBM25(word_tokenizer)
    scene_word_bm25.fit(scene_texts)
    scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
    scene_char_bm25.fit(scene_texts)
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=word_bm25,
        char_bm25=char_bm25,
        scene_word_bm25=scene_word_bm25,
        scene_char_bm25=scene_char_bm25,
        scenes=scenes,
        fragments=fragments,
        scene_text_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        fragment_text_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        fragment_visual_vectors=np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1},
        fragment_indexes_by_scene_id={"s1": [0], "s2": [1]},
        fragment_indexes_by_video_id={"a": [0], "b": [1]},
    )
    cfg = Config(
        retrieval_backend="dense_flat",
        dense_search_strategy="fragment_only",
        query_variant_limit=1,
        candidate_limit=2,
        secondary_rerank_enabled=False,
        visual_branch_enabled=True,
        visual_candidate_limit=2,
        visual_secondary_weight=0.8,
        visual_secondary_fill_budget=1,
        candidate_hits_per_video=1,
        max_hits_per_video=1,
    )
    service = SearchService(cfg, artifacts)

    hits = service.search("alpha", cast("TextEncoder", _DummyEncoder()), top_k=2, use_secondary_rerank=False)

    assert [hit.fragment_id for hit in hits] == ["f1", "f2"]


def test_memory_retriever_localizes_top_video_and_returns_topic_scores() -> None:
    fragments = [
        FragmentRecord(fragment_id="fa", scene_id="sa", video_file="a.mp4", start_ms=0, end_ms=60_000, text="alpha memory"),
        FragmentRecord(fragment_id="fb", scene_id="sb", video_file="b.mp4", start_ms=0, end_ms=60_000, text="beta travel"),
    ]
    memory_docs = [
        MemoryDocument(
            document_id="q1:a",
            question_id="q1",
            topic="learn-urdu",
            video_id="a",
            question_en="alpha memory",
            answer_en="answer alpha",
            question_answer_text="alpha memory answer alpha",
            text="alpha memory answer alpha",
        ),
        MemoryDocument(
            document_id="q2:b",
            question_id="q2",
            topic="travel-usa",
            video_id="b",
            question_en="beta travel",
            answer_en="answer beta",
            question_answer_text="beta travel answer beta",
            text="beta travel answer beta",
        ),
    ]
    memory_vectors = {"question_en": np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)}
    memory_word = SparseBM25(word_tokenizer)
    memory_word.fit(["alpha memory", "beta travel"])
    memory_char = SparseBM25(char_trigram_tokenizer)
    memory_char.fit(["alpha memory", "beta travel"])
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=SparseBM25(word_tokenizer),
        char_bm25=SparseBM25(char_trigram_tokenizer),
        scene_word_bm25=SparseBM25(word_tokenizer),
        scene_char_bm25=SparseBM25(char_trigram_tokenizer),
        scenes=[],
        fragments=fragments,
        scene_text_vectors=np.array([], dtype=np.float32),
        fragment_text_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=MemoryArtifacts(
            documents=memory_docs,
            dense_vectors_by_field=memory_vectors,
            word_bm25_by_field={"question_en": memory_word},
            char_bm25_by_field={"question_en": memory_char},
            exact_question_lookup={"alpha memory": [0], "beta travel": [1]},
            video_primary_topic={"a": "learn-urdu", "b": "travel-usa"},
        ),
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={},
        fragment_index_by_id={"fa": 0, "fb": 1},
        fragment_indexes_by_scene_id={},
        fragment_indexes_by_video_id={"a": [0], "b": [1]},
    )
    cfg = Config(
        memory_retriever_enabled=True,
        memory_candidate_limit=4,
        memory_video_limit=2,
        memory_fragment_limit=1,
    )
    service = SearchService(cfg, artifacts)

    hits, topic_scores = service._memory_fragment_hits(  # noqa: SLF001
        ["alpha memory"],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        2,
        topic_predictions=[],
    )

    assert hits[0].fragment_id == "fa"
    assert max(topic_scores.items(), key=lambda item: item[1])[0] == "learn-urdu"
    assert "MEMORY: Q: alpha memory | A: answer alpha" in hits[0].text


def test_memory_interval_guidance_promotes_train_aligned_segment() -> None:
    fragments = [
        FragmentRecord(fragment_id="fa", scene_id="sa", video_file="a.mp4", start_ms=0, end_ms=60_000, text="alpha memory"),
        FragmentRecord(
            fragment_id="fb",
            scene_id="sa",
            video_file="a.mp4",
            start_ms=60_000,
            end_ms=120_000,
            text="alpha memory",
        ),
    ]
    scenes = [
        SceneRecord(
            scene_id="sa",
            title_id="a",
            video_file="a.mp4",
            start_ms=0,
            end_ms=120_000,
            subtitle_text="alpha memory",
            transcript_entries=[
                SubtitleEntry(start_ms=0, end_ms=60_000, text="alpha early"),
                SubtitleEntry(start_ms=60_000, end_ms=90_000, text="alpha target"),
                SubtitleEntry(start_ms=90_000, end_ms=120_000, text="alpha tail"),
            ],
        )
    ]
    memory_docs = [
        MemoryDocument(
            document_id="q1:a",
            question_id="q1",
            topic="learn-urdu",
            video_id="a",
            question_en="alpha memory",
            answer_en="answer alpha",
            question_answer_text="alpha memory answer alpha",
            text="alpha memory answer alpha",
            intervals_ms=((60_000, 90_000),),
        )
    ]
    identical_vectors = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    memory_vectors = {"question_en": np.asarray([[1.0, 0.0]], dtype=np.float32)}
    memory_word = SparseBM25(word_tokenizer)
    memory_word.fit(["alpha memory"])
    memory_char = SparseBM25(char_trigram_tokenizer)
    memory_char.fit(["alpha memory"])
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit(["alpha memory", "alpha memory"])
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit(["alpha memory", "alpha memory"])
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=word_bm25,
        char_bm25=char_bm25,
        scene_word_bm25=SparseBM25(word_tokenizer),
        scene_char_bm25=SparseBM25(char_trigram_tokenizer),
        scenes=scenes,
        fragments=fragments,
        scene_text_vectors=np.array([], dtype=np.float32),
        fragment_text_vectors=identical_vectors,
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=MemoryArtifacts(
            documents=memory_docs,
            dense_vectors_by_field=memory_vectors,
            word_bm25_by_field={"question_en": memory_word},
            char_bm25_by_field={"question_en": memory_char},
            exact_question_lookup={"alpha memory": [0]},
            video_primary_topic={"a": "learn-urdu"},
        ),
        topic_router_artifacts=None,
        ocr_artifacts=None,
        learned_fusion_artifacts=None,
        scene_index_by_id={"sa": 0},
        fragment_index_by_id={"fa": 0, "fb": 1},
        fragment_indexes_by_scene_id={"sa": [0, 1]},
        fragment_indexes_by_video_id={"a": [0, 1]},
    )
    cfg = Config(
        memory_retriever_enabled=True,
        memory_candidate_limit=4,
        memory_video_limit=1,
        memory_fragment_limit=1,
        memory_interval_prior_weight=0.4,
    )
    service = SearchService(cfg, artifacts)

    hits, _ = service._memory_fragment_hits(  # noqa: SLF001
        ["alpha memory"],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        1,
        topic_predictions=[],
    )

    assert hits[0].fragment_id == "fb"
    assert hits[0].start_ms == 60_000
    assert hits[0].end_ms == 90_000
    assert "alpha target" in hits[0].text


def test_topic_prior_boosts_hits_from_top_predicted_topic() -> None:
    artifacts = _empty_artifacts()
    artifacts.topic_router_artifacts = TopicRouterArtifacts(
        vectorizer=cast("Any", object()),
        classifier=cast("Any", object()),
        labels=("learn-urdu", "travel-usa"),
        video_primary_topic={"a": "learn-urdu", "b": "travel-usa"},
    )
    service = SearchService(
        Config(
            topic_prior_enabled=True,
            topic_prior_weight=0.5,
            topic_prior_min_confidence=0.4,
            topic_group_prior_weight=0.1,
        ),
        artifacts,
    )
    hits = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=1.0, fragment_id="fa"),
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=1.0, fragment_id="fb"),
    ]

    boosted = service._apply_topic_prior(hits, [("learn-urdu", 0.9), ("travel-usa", 0.1)])  # noqa: SLF001

    assert boosted[0].fragment_id == "fa"
    assert boosted[0].score > boosted[1].score


def test_memory_entity_guard_prefers_matching_travel_entity() -> None:
    artifacts = MemoryArtifacts(
        documents=[
            MemoryDocument(
                document_id="q1:usa",
                question_id="q1",
                topic="travel-usa",
                video_id="usa",
                question_en="guided walk through the USA hidden gems",
                question_answer_text="guided walk through the USA hidden gems",
                text="guided walk through the USA hidden gems",
            ),
            MemoryDocument(
                document_id="q2:uae",
                question_id="q2",
                topic="travel-uae",
                video_id="uae",
                question_en="guided walk through the UAE hidden gems",
                question_answer_text="guided walk through the UAE hidden gems",
                text="guided walk through the UAE hidden gems",
            ),
        ],
        dense_vectors_by_field={},
        word_bm25_by_field={},
        char_bm25_by_field={},
        exact_question_lookup={},
        video_primary_topic={"usa": "travel-usa", "uae": "travel-uae"},
    )
    service = SearchService(Config(memory_entity_guard_penalty=0.2), _empty_artifacts())

    assert (
        service._memory_entity_guard_multiplier(  # noqa: SLF001
            "guided walk through the UAE hidden gems",
            artifacts.documents[0],
        )
        == 0.2
    )
    assert (
        service._memory_entity_guard_multiplier(  # noqa: SLF001
            "guided walk through the UAE hidden gems",
            artifacts.documents[1],
        )
        == 1.0
    )


def test_ocr_branch_is_topic_gated() -> None:
    artifacts = _empty_artifacts()
    artifacts.ocr_artifacts = OcrArtifacts(
        fragment_texts=["headline breaking news"],
        word_bm25=SparseBM25(word_tokenizer),
        char_bm25=SparseBM25(char_trigram_tokenizer),
    )
    service = SearchService(Config(ocr_lexical_enabled=True, ocr_topic_gate_enabled=True), artifacts)

    assert service._ocr_branch_enabled([("news", 0.6)]) is True  # noqa: SLF001
    assert service._ocr_branch_enabled([("self-defense", 0.9)]) is False  # noqa: SLF001


def test_ocr_fragment_hits_use_ocr_text_without_dense_embeddings() -> None:
    fragments = [
        FragmentRecord(fragment_id="f1", scene_id="s1", video_file="a.mp4", start_ms=0, end_ms=60_000, text="plain transcript"),
        FragmentRecord(fragment_id="f2", scene_id="s2", video_file="b.mp4", start_ms=0, end_ms=60_000, text="other transcript"),
    ]
    ocr_texts = ["cabinet number 42", ""]
    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit(ocr_texts)
    ocr_artifacts = OcrArtifacts(
        fragment_texts=ocr_texts,
        word_bm25=word_bm25,
        char_bm25=SparseBM25(char_trigram_tokenizer),
    )
    artifacts = SearchArtifacts(
        qdrant=None,
        word_bm25=SparseBM25(word_tokenizer),
        char_bm25=SparseBM25(char_trigram_tokenizer),
        scene_word_bm25=SparseBM25(word_tokenizer),
        scene_char_bm25=SparseBM25(char_trigram_tokenizer),
        scenes=[],
        fragments=fragments,
        scene_text_vectors=np.array([], dtype=np.float32),
        fragment_text_vectors=np.array([], dtype=np.float32),
        fragment_visual_vectors=np.array([], dtype=np.float32),
        memory_artifacts=None,
        topic_router_artifacts=None,
        ocr_artifacts=ocr_artifacts,
        learned_fusion_artifacts=None,
        scene_index_by_id={},
        fragment_index_by_id={"f1": 0, "f2": 1},
        fragment_indexes_by_scene_id={},
        fragment_indexes_by_video_id={"a": [0], "b": [1]},
    )
    service = SearchService(Config(), artifacts)

    hits = service._ocr_fragment_hits(word_bm25, ocr_texts, ["42"], 2)  # noqa: SLF001

    assert hits[0].fragment_id == "f1"
    assert "OCR: cabinet number 42" in hits[0].text


def test_search_trace_logging_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    fragment = FragmentRecord(
        fragment_id="f1",
        scene_id="s1",
        video_file="a.mp4",
        start_ms=0,
        end_ms=60_000,
        text="alpha",
    )
    artifacts = _empty_artifacts()
    artifacts.fragments = [fragment]
    artifacts.fragment_text_vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
    artifacts.fragment_index_by_id = {"f1": 0}
    artifacts.fragment_indexes_by_scene_id = {"s1": [0]}
    artifacts.fragment_indexes_by_video_id = {"a": [0]}

    recorded: list[str] = []

    def _record(message: str, *args: object) -> None:
        del args
        recorded.append(message)

    monkeypatch.setattr("v5.search_runtime.logger.info", _record)
    monkeypatch.setattr("v5.index_store.logger.info", _record)

    quiet_service = SearchService(Config(trace_search_logging=False), artifacts)
    quiet_service.search("alpha", cast("TextEncoder", _DummyEncoder()), top_k=1, use_secondary_rerank=False)
    assert recorded == []

    recorded.clear()
    verbose_service = SearchService(Config(trace_search_logging=True), artifacts)
    verbose_service.search("alpha", cast("TextEncoder", _DummyEncoder()), top_k=1, use_secondary_rerank=False)

    assert "query encode: {:.4f}s, {} variants" in recorded
    assert "dense flat retrieval: {:.4f}s, {} hits" in recorded
    assert "search total: {:.4f}s, query={!r}" in recorded


def test_local_refinement_can_snap_anchor_to_supported_transcript_boundaries() -> None:
    scene = SceneRecord(
        scene_id="s1",
        title_id="a",
        video_file="a.mp4",
        start_ms=0,
        end_ms=70_000,
        subtitle_text="noise alpha alpha alpha noise",
        transcript_entries=[
            SubtitleEntry(start_ms=0, end_ms=10_000, text="noise"),
            SubtitleEntry(start_ms=10_000, end_ms=25_000, text="alpha"),
            SubtitleEntry(start_ms=25_000, end_ms=40_000, text="alpha"),
            SubtitleEntry(start_ms=40_000, end_ms=55_000, text="alpha"),
            SubtitleEntry(start_ms=55_000, end_ms=70_000, text="noise"),
        ],
    )
    artifacts = _empty_artifacts()
    artifacts.scenes = [scene]
    artifacts.scene_index_by_id = {"s1": 0}
    service = SearchService(
        Config(
            local_refinement_enabled=True,
            local_refinement_top_hits=1,
            local_refinement_radius_sec=20.0,
            local_refinement_target_durations_sec=(45.0,),
            local_refinement_duration_tolerance_sec=0.0,
            local_refinement_support_limit=3,
            local_refinement_lexical_weight=0.0,
        ),
        artifacts,
    )
    anchor = SearchHit(
        video_file="a.mp4",
        scene_id="s1",
        start_ms=0,
        end_ms=60_000,
        score=1.0,
        fragment_id="anchor",
        text="noise alpha alpha alpha noise",
        duration_sec=60.0,
    )
    support_hits = [
        anchor,
        SearchHit(video_file="a.mp4", scene_id="s1", start_ms=10_000, end_ms=55_000, score=0.99, fragment_id="s1"),
        SearchHit(video_file="a.mp4", scene_id="s1", start_ms=10_000, end_ms=55_000, score=0.98, fragment_id="s2"),
    ]

    refined = service._refine_selected_hits([anchor], support_hits, ["alpha"])  # noqa: SLF001

    assert refined[0].start_ms == 10_000
    assert refined[0].end_ms == 55_000


def test_local_refinement_keeps_anchor_when_gain_is_too_small() -> None:
    scene = SceneRecord(
        scene_id="s1",
        title_id="a",
        video_file="a.mp4",
        start_ms=0,
        end_ms=70_000,
        subtitle_text="noise alpha alpha alpha noise",
        transcript_entries=[
            SubtitleEntry(start_ms=0, end_ms=10_000, text="noise"),
            SubtitleEntry(start_ms=10_000, end_ms=25_000, text="alpha"),
            SubtitleEntry(start_ms=25_000, end_ms=40_000, text="alpha"),
            SubtitleEntry(start_ms=40_000, end_ms=55_000, text="alpha"),
            SubtitleEntry(start_ms=55_000, end_ms=70_000, text="noise"),
        ],
    )
    artifacts = _empty_artifacts()
    artifacts.scenes = [scene]
    artifacts.scene_index_by_id = {"s1": 0}
    service = SearchService(
        Config(
            local_refinement_enabled=True,
            local_refinement_top_hits=1,
            local_refinement_radius_sec=20.0,
            local_refinement_target_durations_sec=(45.0,),
            local_refinement_duration_tolerance_sec=0.0,
            local_refinement_support_limit=3,
            local_refinement_lexical_weight=0.0,
            local_refinement_min_gain=0.30,
        ),
        artifacts,
    )
    anchor = SearchHit(
        video_file="a.mp4",
        scene_id="s1",
        start_ms=0,
        end_ms=60_000,
        score=1.0,
        fragment_id="anchor",
        text="noise alpha alpha alpha noise",
        duration_sec=60.0,
    )
    support_hits = [
        anchor,
        SearchHit(video_file="a.mp4", scene_id="s1", start_ms=10_000, end_ms=55_000, score=0.99, fragment_id="s1"),
        SearchHit(video_file="a.mp4", scene_id="s1", start_ms=10_000, end_ms=55_000, score=0.98, fragment_id="s2"),
    ]

    refined = service._refine_selected_hits([anchor], support_hits, ["alpha"])  # noqa: SLF001

    assert refined[0].start_ms == 0
    assert refined[0].end_ms == 60_000


def test_segment_aware_rerank_can_promote_video_with_better_localized_segment() -> None:
    scene_a = SceneRecord(
        scene_id="sa",
        title_id="a",
        video_file="a.mp4",
        start_ms=0,
        end_ms=120_000,
        subtitle_text="noise alpha alpha target noise",
        transcript_entries=[
            SubtitleEntry(start_ms=0, end_ms=20_000, text="noise"),
            SubtitleEntry(start_ms=20_000, end_ms=35_000, text="alpha"),
            SubtitleEntry(start_ms=35_000, end_ms=50_000, text="alpha"),
            SubtitleEntry(start_ms=50_000, end_ms=65_000, text="target alpha"),
            SubtitleEntry(start_ms=65_000, end_ms=120_000, text="noise"),
        ],
    )
    scene_b = SceneRecord(
        scene_id="sb",
        title_id="b",
        video_file="b.mp4",
        start_ms=0,
        end_ms=120_000,
        subtitle_text="alpha noise alpha noise",
        transcript_entries=[
            SubtitleEntry(start_ms=0, end_ms=30_000, text="alpha"),
            SubtitleEntry(start_ms=30_000, end_ms=60_000, text="noise"),
            SubtitleEntry(start_ms=60_000, end_ms=90_000, text="alpha"),
            SubtitleEntry(start_ms=90_000, end_ms=120_000, text="noise"),
        ],
    )
    artifacts = _empty_artifacts()
    artifacts.scenes = [scene_a, scene_b]
    artifacts.scene_index_by_id = {"sa": 0, "sb": 1}
    service = SearchService(
        Config(
            segment_rerank_enabled=True,
            segment_rerank_top_videos=2,
            segment_rerank_hits_per_video=1,
            segment_rerank_weight=0.8,
            segment_rerank_min_score=0.2,
            segment_rerank_min_margin=0.0,
            segment_rerank_target_durations_sec=(15.0, 30.0),
            local_refinement_radius_sec=30.0,
            local_refinement_support_limit=2,
            local_refinement_lexical_weight=0.2,
        ),
        artifacts,
    )
    hits = [
        SearchHit(
            video_file="b.mp4",
            scene_id="sb",
            start_ms=0,
            end_ms=60_000,
            score=1.0,
            fragment_id="b1",
            text="alpha noise alpha noise",
            duration_sec=60.0,
        ),
        SearchHit(
            video_file="a.mp4",
            scene_id="sa",
            start_ms=0,
            end_ms=60_000,
            score=0.95,
            fragment_id="a1",
            text="noise alpha alpha target",
            duration_sec=60.0,
        ),
    ]

    reranked = service._segment_aware_rerank(hits, ["target alpha"])  # noqa: SLF001

    assert reranked[0].fragment_id == "a1"
    assert reranked[0].segment_score > 0.0
    assert reranked[0].score > hits[1].score


class _DummyReranker:
    def score_documents(self, query: str, documents: list[str]) -> list[float]:
        assert query == "alpha"
        assert documents == ["weak evidence", "strong evidence"]
        return [0.1, 0.9]


def test_cross_encoder_rerank_can_promote_pairwise_match() -> None:
    service = SearchService(
        Config(
            cross_encoder_rerank_enabled=True,
            cross_encoder_rerank_limit=2,
            cross_encoder_rerank_weight=0.8,
        ),
        _empty_artifacts(),
    )
    hits = [
        SearchHit(video_file="a.mp4", start_ms=0, end_ms=60_000, score=1.0, fragment_id="a1", text="weak evidence"),
        SearchHit(video_file="b.mp4", start_ms=0, end_ms=60_000, score=0.95, fragment_id="b1", text="strong evidence"),
    ]

    reranked = service._cross_encoder_rerank("alpha", hits, cast("Any", _DummyReranker()))  # noqa: SLF001

    assert [hit.fragment_id for hit in reranked[:2]] == ["b1", "a1"]
    assert reranked[0].cross_encoder_score == 0.9
