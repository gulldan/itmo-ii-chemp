"""Tests for V5 dense retrieval."""

# ruff: noqa: S101

from typing import cast

import numpy as np

from v5.config import Config
from v5.contracts import FragmentRecord, SceneRecord, SearchHit, SubtitleEntry
from v5.index_store import dense_search_fragments
from v5.search_runtime import SearchArtifacts, SearchService
from v5.sparse import SparseBM25, char_trigram_tokenizer, word_tokenizer
from v5.text_encoder import TextEncoder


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
        scene_index_by_id={},
        fragment_index_by_id={},
        fragment_indexes_by_scene_id={},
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
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1},
        fragment_indexes_by_scene_id={"s1": [0], "s2": [1]},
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
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1, "f3": 2},
        fragment_indexes_by_scene_id={"s1": [0, 1], "s2": [2]},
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
        scene_index_by_id={"s1": 0},
        fragment_index_by_id={"f1": 0, "f2": 1, "f3": 2},
        fragment_indexes_by_scene_id={"s1": [0, 1, 2]},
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
        scene_index_by_id={"s1": 0, "s2": 1},
        fragment_index_by_id={"f1": 0, "f2": 1, "f3": 2},
        fragment_indexes_by_scene_id={"s1": [0, 1], "s2": [2]},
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

    reranked = service._cross_encoder_rerank("alpha", hits, _DummyReranker())  # noqa: SLF001

    assert [hit.fragment_id for hit in reranked[:2]] == ["b1", "a1"]
    assert reranked[0].cross_encoder_score == 0.9
