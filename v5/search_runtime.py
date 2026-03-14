"""Query-time runtime stage for the V5 baseline."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient

from v5.config import Config
from v5.contracts import FragmentRecord, SceneRecord, SearchHit
from v5.index_store import dense_search_fragments, search_fragments
from v5.normalize import char_ngrams, generate_query_variants, normalize_text, tokenize_words
from v5.sparse import SparseBM25
from v5.text_encoder import TextEncoder


def lexical_match_score(query: str, document: str) -> float:
    """Compute a lightweight lexical similarity for final reranking.

    Args:
        query: One normalized query variant.
        document: Candidate fragment text.

    Returns:
        Weighted lexical overlap score in the ``[0, 1]`` range.
    """
    query_tokens = set(tokenize_words(query))
    doc_tokens = set(tokenize_words(document))
    token_score = len(query_tokens & doc_tokens) / len(query_tokens) if query_tokens else 0.0

    query_ngrams = set(char_ngrams(query))
    doc_ngrams = set(char_ngrams(document))
    denom = len(query_ngrams) + len(doc_ngrams)
    char_score = (2.0 * len(query_ngrams & doc_ngrams) / denom) if denom else 0.0
    return 0.6 * token_score + 0.4 * char_score


def same_fragment(
    a: SearchHit,
    b: SearchHit,
    *,
    iou_threshold: float,
    containment_threshold: float,
    midpoint_ms_threshold: int,
) -> bool:
    """Deduplicate heavily overlapping hits from the same video.

    Args:
        a: First search hit.
        b: Second search hit.
        iou_threshold: Maximum allowed IoU overlap.
        containment_threshold: Containment threshold for nested windows.
        midpoint_ms_threshold: Midpoint distance threshold in milliseconds.

    Returns:
        ``True`` if the hits should be treated as duplicates.
    """
    if a.video_file != b.video_file:
        return False
    len_a = max(a.end_ms - a.start_ms, 1)
    len_b = max(b.end_ms - b.start_ms, 1)
    intersection = max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))
    union = max(a.end_ms, b.end_ms) - min(a.start_ms, b.start_ms)
    iou = (intersection / union) if union > 0 else 0.0
    containment = intersection / max(min(len_a, len_b), 1)
    midpoint_delta_ms = abs(((a.start_ms + a.end_ms) // 2) - ((b.start_ms + b.end_ms) // 2))
    return iou >= iou_threshold or containment >= containment_threshold or midpoint_delta_ms <= midpoint_ms_threshold


@dataclass
class SearchArtifacts:
    """All state needed for fast query-time retrieval."""

    qdrant: QdrantClient | None
    word_bm25: SparseBM25
    char_bm25: SparseBM25
    scene_word_bm25: SparseBM25
    scene_char_bm25: SparseBM25
    scenes: list[SceneRecord]
    fragments: list[FragmentRecord]
    scene_text_vectors: np.ndarray
    fragment_text_vectors: np.ndarray
    scene_index_by_id: dict[str, int]
    fragment_index_by_id: dict[str, int]
    fragment_indexes_by_scene_id: dict[str, list[int]]


class SearchService:
    """Own the query-time path over a ready-made V5 index."""

    def __init__(self, cfg: Config, artifacts: SearchArtifacts) -> None:
        self.cfg = cfg
        self.artifacts = artifacts

    def search(
        self,
        query: str,
        text_encoder: TextEncoder,
        top_k: int | None = None,
        use_secondary_rerank: bool | None = None,
    ) -> list[SearchHit]:
        """Search the fragment index and return top-k submission-ready hits.

        Args:
            query: User query text.
            text_encoder: Shared text encoder instance.
            top_k: Optional result count override.
            use_secondary_rerank: Optional secondary rerank toggle override.

        Returns:
            Ranked top-k search hits.
        """
        search_t0 = time.perf_counter()
        final_top_k = top_k or self.cfg.top_k

        t0 = time.perf_counter()
        query_variants = self._query_variants(query)
        query_vectors = text_encoder.encode_queries(query_variants)
        logger.info("query encode: {:.4f}s, {} variants", time.perf_counter() - t0, len(query_variants))

        candidate_limit = max(final_top_k, self.cfg.candidate_limit)
        t0 = time.perf_counter()
        if self.cfg.retrieval_backend == "dense_flat":
            if self.cfg.dense_search_strategy == "scene_then_fragment":
                hits = self._dense_scene_then_fragment_search(query_variants, query_vectors, candidate_limit)
            else:
                hits = self._dense_fragment_hybrid_search(query_variants, query_vectors, candidate_limit)
            logger.info("dense flat retrieval: {:.4f}s, {} hits", time.perf_counter() - t0, len(hits))
        else:
            if self.artifacts.qdrant is None:
                msg = "Qdrant search backend is not initialized."
                raise RuntimeError(msg)
            hits = search_fragments(
                self.artifacts.qdrant,
                self.cfg,
                self.artifacts.word_bm25,
                self.artifacts.char_bm25,
                query_variants,
                query_vectors,
                candidate_limit,
            )
            logger.info("qdrant retrieval: {:.4f}s, {} hits", time.perf_counter() - t0, len(hits))
        if not hits:
            return []

        prefilter_limit = max(candidate_limit, self.cfg.secondary_rerank_limit)
        hits = self._select_diverse_hits(hits, limit=prefilter_limit, per_video_cap=self.cfg.candidate_hits_per_video)

        apply_secondary_rerank = self.cfg.secondary_rerank_enabled if use_secondary_rerank is None else use_secondary_rerank
        reranked_hits = hits
        if apply_secondary_rerank:
            t0 = time.perf_counter()
            reranked_hits = self._secondary_rerank(hits, query_variants, query_vectors)
            logger.info("secondary rerank: {:.4f}s", time.perf_counter() - t0)

        selected = self._select_diverse_hits(reranked_hits, limit=final_top_k, per_video_cap=self.cfg.max_hits_per_video)

        logger.info("search total: {:.4f}s, query={!r}", time.perf_counter() - search_t0, query[:80])
        return selected

    def _select_diverse_hits(self, hits: list[SearchHit], *, limit: int, per_video_cap: int) -> list[SearchHit]:
        """Suppress overlapping windows and cap slots per video."""
        selected: list[SearchHit] = []
        hits_per_video: defaultdict[str, int] = defaultdict(int)
        midpoint_ms_threshold = int(self.cfg.dedupe_midpoint_sec * 1000)

        for hit in hits:
            if hits_per_video[hit.video_file] >= per_video_cap:
                continue
            if any(
                same_fragment(
                    hit,
                    existing,
                    iou_threshold=self.cfg.dedupe_iou_threshold,
                    containment_threshold=self.cfg.dedupe_containment_threshold,
                    midpoint_ms_threshold=midpoint_ms_threshold,
                )
                for existing in selected
                if existing.video_file == hit.video_file
            ):
                continue
            selected.append(hit)
            hits_per_video[hit.video_file] += 1
            if len(selected) >= limit:
                break

        return selected

    def _dense_fragment_hybrid_search(
        self,
        query_variants: list[str],
        query_vectors: np.ndarray,
        limit: int,
    ) -> list[SearchHit]:
        """Fuse dense and lexical fragment retrieval for dense_flat backend."""
        pool_limit = max(limit, self.cfg.candidate_limit, self.cfg.secondary_rerank_limit)
        ranked_lists: list[list[SearchHit]] = []
        if self.artifacts.fragment_text_vectors.size != 0:
            ranked_lists.append(
                dense_search_fragments(
                    self.cfg,
                    self.artifacts.fragments,
                    self.artifacts.fragment_text_vectors,
                    query_variants,
                    query_vectors,
                    pool_limit,
                )
            )
        if self.cfg.fragment_lexical_hybrid_enabled:
            ranked_lists.append(self._lexical_fragment_hits(self.artifacts.word_bm25, query_variants, pool_limit))
            ranked_lists.append(self._lexical_fragment_hits(self.artifacts.char_bm25, query_variants, pool_limit))
        return self._rrf_fuse_hits(*ranked_lists)

    def _dense_scene_then_fragment_search(
        self,
        query_variants: list[str],
        query_vectors: np.ndarray,
        limit: int,
    ) -> list[SearchHit]:
        """Fuse direct fragment retrieval with scene-first localization."""
        direct_hits = self._dense_fragment_hybrid_search(query_variants, query_vectors, limit)
        scene_hits = self._scene_guided_fragment_candidates(query_variants, query_vectors, limit)
        return self._rrf_fuse_hits(direct_hits, scene_hits)

    def _scene_guided_fragment_candidates(
        self,
        query_variants: list[str],
        query_vectors: np.ndarray,
        limit: int,
    ) -> list[SearchHit]:
        """Retrieve strong videos first, then localize fragments inside them."""
        if not self.artifacts.scenes or self.artifacts.scene_text_vectors.size == 0:
            return []

        scene_fetch_limit = min(max(self.cfg.scene_candidate_limit, 1), len(self.artifacts.scenes))
        ranked_scenes = self._hybrid_scene_hits(query_variants, query_vectors, scene_fetch_limit)
        if not ranked_scenes:
            return []

        fragment_limit_per_scene = max(self.cfg.scene_fragment_limit, 1)
        candidate_hits: list[SearchHit] = []
        pool_limit = max(limit, self.cfg.secondary_rerank_limit)

        for scene_id, scene_score, fallback_variant in ranked_scenes[:scene_fetch_limit]:
            fragment_indexes = self.artifacts.fragment_indexes_by_scene_id.get(scene_id, [])
            if not fragment_indexes:
                continue

            take_count = min(fragment_limit_per_scene, len(fragment_indexes))
            local_rankings: list[list[SearchHit]] = []
            local_limit = max(take_count * 3, take_count)
            if self.artifacts.fragment_text_vectors.size != 0:
                local_rankings.append(
                    self._dense_fragment_hits_for_indexes(
                        fragment_indexes,
                        query_variants,
                        query_vectors,
                        limit=local_limit,
                    )
                )
            if self.cfg.fragment_lexical_hybrid_enabled:
                local_rankings.append(
                    self._lexical_fragment_hits(
                        self.artifacts.word_bm25,
                        query_variants,
                        local_limit,
                        allowed_fragment_indexes=fragment_indexes,
                    )
                )
                local_rankings.append(
                    self._lexical_fragment_hits(
                        self.artifacts.char_bm25,
                        query_variants,
                        local_limit,
                        allowed_fragment_indexes=fragment_indexes,
                    )
                )

            local_hits = self._rrf_fuse_hits(*local_rankings)
            local_hits = self._select_diverse_hits(local_hits, limit=take_count, per_video_cap=self.cfg.candidate_hits_per_video)
            for hit in local_hits:
                query_variant = hit.query_variant or fallback_variant
                candidate_hits.append(
                    replace(
                        hit,
                        score=self.cfg.fragment_score_weight * hit.score + self.cfg.scene_score_weight * scene_score,
                        query_variant=query_variant,
                        scene_score=scene_score,
                    )
                )

        candidate_hits.sort(key=lambda item: item.score, reverse=True)
        return candidate_hits[:pool_limit]

    def _dense_fragment_hits_for_indexes(
        self,
        fragment_indexes: list[int],
        query_variants: list[str],
        query_vectors: np.ndarray,
        *,
        limit: int,
    ) -> list[SearchHit]:
        """Run dense fragment retrieval over a restricted index subset."""
        if self.artifacts.fragment_text_vectors.size == 0 or not fragment_indexes:
            return []

        fetch_limit = min(max(limit, 1), len(fragment_indexes))
        merged: dict[str, SearchHit] = {}
        fragment_vectors = self.artifacts.fragment_text_vectors[fragment_indexes]

        for variant, query_vector in zip(query_variants, query_vectors, strict=False):
            scores = fragment_vectors @ query_vector
            if fetch_limit >= len(scores):
                top_local_positions = np.argsort(scores)[::-1]
            else:
                top_local_positions = np.argpartition(scores, -fetch_limit)[-fetch_limit:]
                top_local_positions = top_local_positions[np.argsort(scores[top_local_positions])[::-1]]

            for local_position in top_local_positions:
                fragment_index = fragment_indexes[int(local_position)]
                fragment = self.artifacts.fragments[fragment_index]
                hit = SearchHit(
                    score=float(scores[int(local_position)]),
                    fragment_id=fragment.fragment_id,
                    scene_id=fragment.scene_id,
                    video_file=fragment.video_file,
                    start_ms=fragment.start_ms,
                    end_ms=fragment.end_ms,
                    text=fragment.fragment_text,
                    duration_sec=fragment.duration_sec,
                    query_variant=variant,
                )
                current = merged.get(hit.fragment_id)
                if current is None or hit.score > current.score:
                    merged[hit.fragment_id] = hit

        return sorted(merged.values(), key=lambda item: item.score, reverse=True)

    def _lexical_fragment_hits(
        self,
        bm25: SparseBM25,
        query_variants: list[str],
        limit: int,
        *,
        allowed_fragment_indexes: list[int] | None = None,
    ) -> list[SearchHit]:
        """Run BM25 retrieval over fragments."""
        merged: dict[str, SearchHit] = {}
        for variant in query_variants:
            hits = bm25.top_k_search(variant, limit, allowed_doc_indexes=allowed_fragment_indexes)
            for fragment_index, score in hits:
                fragment = self.artifacts.fragments[int(fragment_index)]
                hit = SearchHit(
                    score=score,
                    fragment_id=fragment.fragment_id,
                    scene_id=fragment.scene_id,
                    video_file=fragment.video_file,
                    start_ms=fragment.start_ms,
                    end_ms=fragment.end_ms,
                    text=fragment.fragment_text,
                    duration_sec=fragment.duration_sec,
                    query_variant=variant,
                    lexical_score=score,
                )
                current = merged.get(hit.fragment_id)
                if current is None or hit.score > current.score:
                    merged[hit.fragment_id] = hit

        return sorted(merged.values(), key=lambda item: item.score, reverse=True)

    def _hybrid_scene_hits(
        self,
        query_variants: list[str],
        query_vectors: np.ndarray,
        limit: int,
    ) -> list[tuple[str, float, str]]:
        """Fuse dense and lexical scene retrieval into one shortlist."""
        ranked_lists: list[list[tuple[str, float, str]]] = []
        if self.artifacts.scene_text_vectors.size != 0:
            ranked_lists.append(self._dense_scene_hits(query_variants, query_vectors, limit))
        if self.cfg.scene_lexical_hybrid_enabled:
            ranked_lists.append(self._lexical_scene_hits(self.artifacts.scene_word_bm25, query_variants, limit))
            ranked_lists.append(self._lexical_scene_hits(self.artifacts.scene_char_bm25, query_variants, limit))
        return self._rrf_fuse_ids(*ranked_lists)

    def _dense_scene_hits(
        self,
        query_variants: list[str],
        query_vectors: np.ndarray,
        limit: int,
    ) -> list[tuple[str, float, str]]:
        """Collect dense scene rankings across query variants."""
        fetch_limit = min(max(limit, 1), len(self.artifacts.scenes))
        merged: dict[str, tuple[float, str]] = {}

        for variant, query_vector in zip(query_variants, query_vectors, strict=False):
            scores = self.artifacts.scene_text_vectors @ query_vector
            if fetch_limit >= len(scores):
                top_indices = np.argsort(scores)[::-1]
            else:
                top_indices = np.argpartition(scores, -fetch_limit)[-fetch_limit:]
                top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

            for scene_index in top_indices:
                index = int(scene_index)
                scene = self.artifacts.scenes[index]
                score = float(scores[index])
                current = merged.get(scene.scene_id)
                if current is None or score > current[0]:
                    merged[scene.scene_id] = (score, variant)

        return [(scene_id, score, variant) for scene_id, (score, variant) in merged.items()]

    def _lexical_scene_hits(self, bm25: SparseBM25, query_variants: list[str], limit: int) -> list[tuple[str, float, str]]:
        """Collect lexical scene rankings across query variants."""
        merged: dict[str, tuple[float, str]] = {}
        for variant in query_variants:
            hits = bm25.top_k_search(variant, limit)
            for scene_index, score in hits:
                scene = self.artifacts.scenes[int(scene_index)]
                current = merged.get(scene.scene_id)
                if current is None or score > current[0]:
                    merged[scene.scene_id] = (score, variant)

        return [(scene_id, score, variant) for scene_id, (score, variant) in merged.items()]

    def _rrf_fuse_hits(self, *ranked_lists: list[SearchHit], rrf_k: int = 60) -> list[SearchHit]:
        """Fuse multiple ranked candidate lists with reciprocal-rank fusion."""
        if not ranked_lists:
            return []

        merged: dict[str, SearchHit] = {}
        scores: dict[str, float] = {}
        pool_limit = max(self.cfg.candidate_limit, self.cfg.secondary_rerank_limit, self.cfg.top_k)

        for hits in ranked_lists:
            for rank, hit in enumerate(hits[:pool_limit], start=1):
                fused_score = 1.0 / (rrf_k + rank)
                scores[hit.fragment_id] = scores.get(hit.fragment_id, 0.0) + fused_score
                current = merged.get(hit.fragment_id)
                if current is None or hit.score > current.score:
                    merged[hit.fragment_id] = hit

        fused_hits = [replace(merged[fragment_id], score=score) for fragment_id, score in scores.items()]
        fused_hits.sort(key=lambda item: item.score, reverse=True)
        return fused_hits

    def _rrf_fuse_ids(
        self,
        *ranked_lists: list[tuple[str, float, str]],
        rrf_k: int = 60,
    ) -> list[tuple[str, float, str]]:
        """Fuse ranked identifier lists with reciprocal-rank fusion."""
        fused_scores: dict[str, float] = {}
        best_scores: dict[str, float] = {}
        best_variants: dict[str, str] = {}
        pool_limit = max(self.cfg.scene_candidate_limit, self.cfg.candidate_limit, self.cfg.secondary_rerank_limit)

        for hits in ranked_lists:
            for rank, (item_id, raw_score, variant) in enumerate(hits[:pool_limit], start=1):
                fused_scores[item_id] = fused_scores.get(item_id, 0.0) + (1.0 / (rrf_k + rank))
                if raw_score > best_scores.get(item_id, float("-inf")):
                    best_scores[item_id] = raw_score
                    best_variants[item_id] = variant

        result = [(item_id, fused_score, best_variants.get(item_id, "")) for item_id, fused_score in fused_scores.items()]
        result.sort(key=lambda item: item[1], reverse=True)
        return result

    def _query_variants(self, query: str) -> list[str]:
        """Build a small normalized query set for typo-tolerant retrieval."""
        query_variants = generate_query_variants(query)[: self.cfg.query_variant_limit]
        if query_variants:
            return query_variants
        normalized_query = normalize_text(query)
        return [normalized_query] if normalized_query else [query.strip()]

    def _secondary_rerank(
        self,
        hits: list[SearchHit],
        query_variants: list[str],
        query_vectors: np.ndarray,
    ) -> list[SearchHit]:
        """Rescore the best fused hits using cheap dense and lexical features.

        Args:
            hits: Initial fused candidate list.
            query_variants: Normalized query variants.
            query_vectors: Dense embeddings aligned with ``query_variants``.

        Returns:
            Reranked hits sorted by the secondary score.
        """
        rerank_pool = hits[: min(len(hits), self.cfg.secondary_rerank_limit)]
        rank_denom = max(len(rerank_pool) - 1, 1)
        reranked_hits: list[SearchHit] = []

        for rank, hit in enumerate(rerank_pool):
            fragment_index = self.artifacts.fragment_index_by_id.get(hit.fragment_id)
            if fragment_index is None:
                continue
            fragment = self.artifacts.fragments[fragment_index]
            scene_index = self.artifacts.scene_index_by_id.get(fragment.scene_id)
            scene_score = 0.0
            if scene_index is not None and self.artifacts.scene_text_vectors.size != 0:
                scene_vector = self.artifacts.scene_text_vectors[scene_index]
                scene_score = float(np.max(query_vectors @ scene_vector))
            semantic_score = 0.0
            if self.artifacts.fragment_text_vectors.size != 0:
                fragment_vector = self.artifacts.fragment_text_vectors[fragment_index]
                semantic_score = float(np.max(query_vectors @ fragment_vector))
            lexical_score = max(lexical_match_score(variant, fragment.fragment_text) for variant in query_variants)
            base_score = 1.0 if len(rerank_pool) == 1 else 1.0 - (rank / rank_denom)
            score = (
                self.cfg.secondary_base_weight * base_score
                + self.cfg.secondary_scene_weight * scene_score
                + self.cfg.secondary_dense_weight * semantic_score
                + self.cfg.secondary_lexical_weight * lexical_score
            )
            reranked_hits.append(
                replace(
                    hit,
                    score=score,
                    base_rank_score=base_score,
                    scene_score=scene_score,
                    semantic_score=semantic_score,
                    lexical_score=lexical_score,
                )
            )

        reranked_hits.sort(key=lambda item: item.score, reverse=True)
        return reranked_hits
