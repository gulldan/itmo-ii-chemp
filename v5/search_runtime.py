"""Query-time runtime stage for the V5 baseline."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient

from v5.config import Config
from v5.contracts import FragmentRecord, SearchHit
from v5.index_store import search_fragments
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


def same_fragment(a: SearchHit, b: SearchHit, iou_threshold: float) -> bool:
    """Deduplicate heavily overlapping hits from the same video.

    Args:
        a: First search hit.
        b: Second search hit.
        iou_threshold: Maximum allowed overlap.

    Returns:
        ``True`` if the hits should be treated as duplicates.
    """
    if a.video_file != b.video_file:
        return False
    intersection = max(0, min(a.end_ms, b.end_ms) - max(a.start_ms, b.start_ms))
    union = max(a.end_ms, b.end_ms) - min(a.start_ms, b.start_ms)
    return (intersection / union) >= iou_threshold if union > 0 else False


@dataclass
class SearchArtifacts:
    """All state needed for fast query-time retrieval."""

    qdrant: QdrantClient
    word_bm25: SparseBM25
    char_bm25: SparseBM25
    fragments: list[FragmentRecord]
    fragment_text_vectors: np.ndarray
    fragment_index_by_id: dict[str, int]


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

        apply_secondary_rerank = self.cfg.secondary_rerank_enabled if use_secondary_rerank is None else use_secondary_rerank
        reranked_hits = hits
        if apply_secondary_rerank:
            t0 = time.perf_counter()
            reranked_hits = self._secondary_rerank(hits, query_variants, query_vectors)
            logger.info("secondary rerank: {:.4f}s", time.perf_counter() - t0)

        selected: list[SearchHit] = []
        for hit in reranked_hits:
            if any(same_fragment(hit, existing, self.cfg.dedupe_iou_threshold) for existing in selected):
                continue
            selected.append(hit)
            if len(selected) == final_top_k:
                break

        logger.info("search total: {:.4f}s, query={!r}", time.perf_counter() - search_t0, query[:80])
        return selected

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
            fragment_vector = self.artifacts.fragment_text_vectors[fragment_index]
            semantic_score = float(np.max(query_vectors @ fragment_vector))
            lexical_score = max(lexical_match_score(variant, fragment.fragment_text) for variant in query_variants)
            base_score = 1.0 if len(rerank_pool) == 1 else 1.0 - (rank / rank_denom)
            score = (
                self.cfg.secondary_base_weight * base_score
                + self.cfg.secondary_dense_weight * semantic_score
                + self.cfg.secondary_lexical_weight * lexical_score
            )
            reranked_hits.append(
                replace(
                    hit,
                    score=score,
                    base_rank_score=base_score,
                    semantic_score=semantic_score,
                    lexical_score=lexical_score,
                )
            )

        reranked_hits.sort(key=lambda item: item.score, reverse=True)
        return reranked_hits
