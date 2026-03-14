"""Query-time runtime stage for the V5 baseline."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient

from v5.config import Config
from v5.contracts import FragmentRecord, SceneRecord, SearchHit, SubtitleEntry
from v5.index_store import dense_search_fragments, search_fragments
from v5.normalize import char_ngrams, generate_query_variants, normalize_text, tokenize_words
from v5.reranker import QwenReranker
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


def interval_similarity(
    start_a_ms: int,
    end_a_ms: int,
    start_b_ms: int,
    end_b_ms: int,
) -> tuple[float, float, int]:
    """Return overlap metrics for two time intervals."""
    len_a = max(end_a_ms - start_a_ms, 1)
    len_b = max(end_b_ms - start_b_ms, 1)
    intersection = max(0, min(end_a_ms, end_b_ms) - max(start_a_ms, start_b_ms))
    union = max(end_a_ms, end_b_ms) - min(start_a_ms, start_b_ms)
    iou = (intersection / union) if union > 0 else 0.0
    containment = intersection / max(min(len_a, len_b), 1)
    midpoint_delta_ms = abs(((start_a_ms + end_a_ms) // 2) - ((start_b_ms + end_b_ms) // 2))
    return iou, containment, midpoint_delta_ms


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
    iou, containment, midpoint_delta_ms = interval_similarity(a.start_ms, a.end_ms, b.start_ms, b.end_ms)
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


@dataclass
class _ClusterDraft:
    """Mutable cluster accumulator for nearby same-video hits."""

    representative: SearchHit
    members: list[SearchHit]
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class _HitCluster:
    """Scored plateau of nearby same-video hits."""

    representative: SearchHit
    members: tuple[SearchHit, ...]
    start_ms: int
    end_ms: int
    cluster_score: float

    @property
    def video_file(self) -> str:
        """Expose the submission-facing video identifier."""
        return self.representative.video_file


@dataclass(frozen=True)
class _IntervalCandidate:
    """Locally refined interval aligned to transcript boundaries."""

    start_ms: int
    end_ms: int
    text: str
    score: float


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
        reranker: QwenReranker | None = None,
        use_cross_encoder_rerank: bool | None = None,
    ) -> list[SearchHit]:
        """Search the fragment index and return top-k submission-ready hits.

        Args:
            query: User query text.
            text_encoder: Shared text encoder instance.
            top_k: Optional result count override.
            use_secondary_rerank: Optional secondary rerank toggle override.
            reranker: Optional cross-encoder reranker instance.
            use_cross_encoder_rerank: Optional cross-encoder rerank toggle override.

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

        apply_cross_encoder_rerank = (
            self.cfg.cross_encoder_rerank_enabled if use_cross_encoder_rerank is None else use_cross_encoder_rerank
        )
        if apply_cross_encoder_rerank:
            if reranker is None:
                msg = "Cross-encoder reranker is enabled but not initialized."
                raise RuntimeError(msg)
            t0 = time.perf_counter()
            reranked_hits = self._cross_encoder_rerank(query, reranked_hits, reranker)
            logger.info("cross-encoder rerank: {:.4f}s", time.perf_counter() - t0)

        selected = self._select_diverse_hits(reranked_hits, limit=final_top_k, per_video_cap=self.cfg.max_hits_per_video)
        if self.cfg.local_refinement_enabled:
            t0 = time.perf_counter()
            selected = self._refine_selected_hits(selected, reranked_hits, query_variants)
            logger.info("local refinement: {:.4f}s", time.perf_counter() - t0)

        logger.info("search total: {:.4f}s, query={!r}", time.perf_counter() - search_t0, query[:80])
        return selected

    def _select_diverse_hits(self, hits: list[SearchHit], *, limit: int, per_video_cap: int) -> list[SearchHit]:
        """Cluster nearby hits and apply staged same-video diversity selection."""
        if limit <= 0 or per_video_cap <= 0 or not hits:
            return []

        clusters = self._build_hit_clusters(hits)
        selected: list[SearchHit] = []
        selected_clusters: list[_HitCluster] = []
        hits_per_video: defaultdict[str, int] = defaultdict(int)
        remaining = list(clusters)

        for stage in range(per_video_cap):
            while len(selected) < limit:
                best_index: int | None = None
                best_score = float("-inf")

                for index, cluster in enumerate(remaining):
                    if hits_per_video[cluster.video_file] != stage:
                        continue
                    if self._cluster_conflicts_with_selected(cluster, selected):
                        continue
                    adjusted_score = self._cluster_selection_score(cluster, selected_clusters, stage)
                    if adjusted_score > best_score:
                        best_index = index
                        best_score = adjusted_score

                if best_index is None:
                    break

                cluster = remaining.pop(best_index)
                selected.append(replace(cluster.representative, score=best_score))
                selected_clusters.append(cluster)
                hits_per_video[cluster.video_file] += 1

        return selected

    def _build_hit_clusters(self, hits: list[SearchHit]) -> list[_HitCluster]:
        """Merge neighboring same-video windows into scored plateaus."""
        hits_by_video: defaultdict[str, list[SearchHit]] = defaultdict(list)
        for hit in hits:
            hits_by_video[hit.video_file].append(hit)

        clusters: list[_HitCluster] = []
        for video_hits in hits_by_video.values():
            drafts: list[_ClusterDraft] = []
            for hit in sorted(video_hits, key=lambda item: (item.start_ms, item.end_ms, -item.score)):
                if drafts and self._cluster_neighbors(drafts[-1], hit):
                    draft = drafts[-1]
                    draft.members.append(hit)
                    draft.start_ms = min(draft.start_ms, hit.start_ms)
                    draft.end_ms = max(draft.end_ms, hit.end_ms)
                    if hit.score > draft.representative.score:
                        draft.representative = hit
                    continue

                drafts.append(
                    _ClusterDraft(
                        representative=hit,
                        members=[hit],
                        start_ms=hit.start_ms,
                        end_ms=hit.end_ms,
                    )
                )

            for draft in drafts:
                sorted_scores = sorted((member.score for member in draft.members), reverse=True)
                support_scores = sorted_scores[1 : 1 + self.cfg.cluster_support_top_k]
                support_mean = sum(support_scores) / len(support_scores) if support_scores else 0.0
                best_score = draft.representative.score
                cluster_score = best_score + (self.cfg.cluster_support_weight * support_mean)
                cluster_score += best_score * self.cfg.cluster_size_weight * math.log1p(len(draft.members) - 1)
                clusters.append(
                    _HitCluster(
                        representative=replace(draft.representative, score=cluster_score),
                        members=tuple(draft.members),
                        start_ms=draft.start_ms,
                        end_ms=draft.end_ms,
                        cluster_score=cluster_score,
                    )
                )

        clusters.sort(key=lambda item: item.cluster_score, reverse=True)
        return clusters

    def _cluster_neighbors(self, cluster: _ClusterDraft, hit: SearchHit) -> bool:
        """Return whether the hit belongs to the current same-video plateau."""
        last_hit = cluster.members[-1]
        return same_fragment(
            last_hit,
            hit,
            iou_threshold=self.cfg.cluster_neighbor_iou_threshold,
            containment_threshold=self.cfg.cluster_neighbor_containment_threshold,
            midpoint_ms_threshold=int(self.cfg.cluster_neighbor_midpoint_sec * 1000),
        )

    def _cluster_conflicts_with_selected(self, cluster: _HitCluster, selected: list[SearchHit]) -> bool:
        """Keep final representatives free of near-identical duplicates."""
        midpoint_ms_threshold = int(self.cfg.dedupe_midpoint_sec * 1000)
        return any(
            same_fragment(
                cluster.representative,
                existing,
                iou_threshold=self.cfg.dedupe_iou_threshold,
                containment_threshold=self.cfg.dedupe_containment_threshold,
                midpoint_ms_threshold=midpoint_ms_threshold,
            )
            for existing in selected
            if existing.video_file == cluster.video_file
        )

    def _cluster_selection_score(
        self,
        cluster: _HitCluster,
        selected_clusters: list[_HitCluster],
        same_video_count: int,
    ) -> float:
        """Apply soft temporal and per-video penalties on top of the cluster score."""
        max_overlap = 0.0
        for selected_cluster in selected_clusters:
            if selected_cluster.video_file != cluster.video_file:
                continue
            overlap, _, _ = interval_similarity(
                cluster.start_ms,
                cluster.end_ms,
                selected_cluster.start_ms,
                selected_cluster.end_ms,
            )
            max_overlap = max(max_overlap, overlap)

        temporal_factor = max(0.0, 1.0 - (self.cfg.diversity_temporal_penalty * max_overlap))
        video_factor = 1.0 / (1.0 + (self.cfg.diversity_video_penalty * same_video_count))
        return cluster.cluster_score * temporal_factor * video_factor

    def _refine_selected_hits(
        self,
        hits: list[SearchHit],
        support_hits: list[SearchHit],
        query_variants: list[str],
    ) -> list[SearchHit]:
        """Refine top anchors against local transcript boundaries."""
        if not hits:
            return []

        refined_hits: list[SearchHit] = []
        for rank, hit in enumerate(hits):
            if rank >= self.cfg.local_refinement_top_hits:
                refined_hits.append(hit)
                continue
            refined_hits.append(self._refine_single_hit(hit, support_hits, query_variants))

        deduped_hits: list[SearchHit] = []
        midpoint_ms_threshold = int(self.cfg.dedupe_midpoint_sec * 1000)
        for refined_hit, original_hit in zip(refined_hits, hits, strict=False):
            candidate = refined_hit
            if any(
                same_fragment(
                    candidate,
                    existing,
                    iou_threshold=self.cfg.dedupe_iou_threshold,
                    containment_threshold=self.cfg.dedupe_containment_threshold,
                    midpoint_ms_threshold=midpoint_ms_threshold,
                )
                for existing in deduped_hits
                if existing.video_file == candidate.video_file
            ):
                candidate = original_hit
            if any(
                same_fragment(
                    candidate,
                    existing,
                    iou_threshold=self.cfg.dedupe_iou_threshold,
                    containment_threshold=self.cfg.dedupe_containment_threshold,
                    midpoint_ms_threshold=midpoint_ms_threshold,
                )
                for existing in deduped_hits
                if existing.video_file == candidate.video_file
            ):
                continue
            deduped_hits.append(candidate)

        return deduped_hits

    def _refine_single_hit(
        self,
        hit: SearchHit,
        support_hits: list[SearchHit],
        query_variants: list[str],
    ) -> SearchHit:
        """Choose a transcript-aligned interval around one selected anchor."""
        scene_index = self.artifacts.scene_index_by_id.get(hit.scene_id)
        if scene_index is None:
            return hit

        scene = self.artifacts.scenes[scene_index]
        if not scene.transcript_entries:
            return hit

        radius_ms = int(self.cfg.local_refinement_radius_sec * 1000)
        anchor_midpoint_ms = (hit.start_ms + hit.end_ms) // 2
        local_entries = [
            entry
            for entry in scene.transcript_entries
            if entry.start_ms < hit.end_ms + radius_ms and entry.end_ms > hit.start_ms - radius_ms
        ]
        if not local_entries:
            return hit

        same_video_support = [
            candidate
            for candidate in support_hits
            if candidate.video_file == hit.video_file
            and abs(((candidate.start_ms + candidate.end_ms) // 2) - anchor_midpoint_ms) <= radius_ms
        ]
        same_video_support.sort(key=lambda item: item.score, reverse=True)
        limited_support = same_video_support[: self.cfg.local_refinement_support_limit] or [hit]

        best_candidate = _IntervalCandidate(
            start_ms=hit.start_ms,
            end_ms=hit.end_ms,
            text=hit.text,
            score=self._local_interval_objective(hit.start_ms, hit.end_ms, hit, limited_support, query_variants, hit.text),
        )

        boundaries = sorted(
            {
                hit.start_ms,
                hit.end_ms,
                scene.start_ms,
                scene.end_ms,
                *(entry.start_ms for entry in local_entries),
                *(entry.end_ms for entry in local_entries),
            }
        )
        candidate_intervals: set[tuple[int, int]] = {(hit.start_ms, hit.end_ms)}
        center_points = {anchor_midpoint_ms}
        center_points.update((support_hit.start_ms + support_hit.end_ms) // 2 for support_hit in limited_support[:3])

        for center_ms in center_points:
            if abs(center_ms - anchor_midpoint_ms) > radius_ms:
                continue
            for target_duration_sec in self.cfg.local_refinement_target_durations_sec:
                target_duration_ms = int(target_duration_sec * 1000)
                raw_start_ms = max(scene.start_ms, center_ms - (target_duration_ms // 2))
                raw_end_ms = min(scene.end_ms, raw_start_ms + target_duration_ms)
                raw_start_ms = max(scene.start_ms, raw_end_ms - target_duration_ms)
                if raw_end_ms <= raw_start_ms:
                    continue
                candidate_intervals.add((raw_start_ms, raw_end_ms))
                snapped_interval = self._snap_interval_to_entries(local_entries, boundaries, raw_start_ms, raw_end_ms)
                if snapped_interval is not None:
                    candidate_intervals.add(snapped_interval)

        for start_ms, end_ms in candidate_intervals:
            interval_text = self._compose_interval_text(local_entries, start_ms, end_ms)
            if not interval_text:
                continue
            candidate_score = self._local_interval_objective(
                start_ms,
                end_ms,
                hit,
                limited_support,
                query_variants,
                interval_text,
            )
            if candidate_score > best_candidate.score:
                best_candidate = _IntervalCandidate(
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=interval_text,
                    score=candidate_score,
                )

        if best_candidate.start_ms == hit.start_ms and best_candidate.end_ms == hit.end_ms:
            return hit

        return replace(
            hit,
            start_ms=best_candidate.start_ms,
            end_ms=best_candidate.end_ms,
            text=best_candidate.text,
            duration_sec=(best_candidate.end_ms - best_candidate.start_ms) / 1000.0,
        )

    def _compose_interval_text(self, entries: list[SubtitleEntry], start_ms: int, end_ms: int) -> str:
        """Join transcript entries overlapping the candidate interval."""
        overlapping_entries = [entry.text for entry in entries if entry.start_ms < end_ms and entry.end_ms > start_ms]
        return " ".join(overlapping_entries).strip()

    def _snap_interval_to_entries(
        self,
        entries: list[SubtitleEntry],
        boundaries: list[int],
        raw_start_ms: int,
        raw_end_ms: int,
    ) -> tuple[int, int] | None:
        """Snap a raw interval to nearby transcript boundaries."""
        overlapping_entries = [entry for entry in entries if entry.start_ms < raw_end_ms and entry.end_ms > raw_start_ms]
        if overlapping_entries:
            return overlapping_entries[0].start_ms, overlapping_entries[-1].end_ms

        start_ms = min(boundaries, key=lambda boundary: abs(boundary - raw_start_ms))
        end_ms = min(boundaries, key=lambda boundary: abs(boundary - raw_end_ms))
        if end_ms <= start_ms:
            return None
        return start_ms, end_ms

    def _local_interval_objective(
        self,
        start_ms: int,
        end_ms: int,
        anchor_hit: SearchHit,
        support_hits: list[SearchHit],
        query_variants: list[str],
        interval_text: str,
    ) -> float:
        """Score one local interval candidate without changing global ranking."""
        support_weights = [max(hit.score, 1e-6) for hit in support_hits]
        support_denom = sum(support_weights)
        support_score = 0.0
        if support_denom > 0:
            support_score = (
                sum(
                    weight * interval_similarity(start_ms, end_ms, support_hit.start_ms, support_hit.end_ms)[0]
                    for support_hit, weight in zip(support_hits, support_weights, strict=False)
                )
                / support_denom
            )

        anchor_overlap = max(
            interval_similarity(start_ms, end_ms, anchor_hit.start_ms, anchor_hit.end_ms)[0],
            interval_similarity(start_ms, end_ms, anchor_hit.start_ms, anchor_hit.end_ms)[1],
        )
        midpoint_delta_ms = abs(((start_ms + end_ms) // 2) - ((anchor_hit.start_ms + anchor_hit.end_ms) // 2))
        shift_penalty = midpoint_delta_ms / max(int(self.cfg.local_refinement_radius_sec * 1000), 1)
        lexical_score = max(lexical_match_score(variant, interval_text) for variant in query_variants) if interval_text else 0.0

        return (
            self.cfg.local_refinement_support_weight * support_score
            + self.cfg.local_refinement_anchor_weight * anchor_overlap
            + self.cfg.local_refinement_lexical_weight * lexical_score
            - self.cfg.local_refinement_shift_penalty * shift_penalty
        )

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

    def _cross_encoder_rerank(
        self,
        query: str,
        hits: list[SearchHit],
        reranker: QwenReranker,
    ) -> list[SearchHit]:
        """Rescore the best candidate hits with an external pairwise reranker."""
        rerank_pool = hits[: min(len(hits), self.cfg.cross_encoder_rerank_limit)]
        if not rerank_pool:
            return hits

        documents = [self._rerank_document_text(hit) for hit in rerank_pool]
        rerank_scores = reranker.score_documents(query, documents)
        if len(rerank_scores) != len(rerank_pool):
            msg = (
                "Cross-encoder reranker returned an unexpected number of scores: "
                f"{len(rerank_scores)} for {len(rerank_pool)} candidates."
            )
            raise RuntimeError(msg)

        rank_denom = max(len(rerank_pool) - 1, 1)
        reranked_hits: list[SearchHit] = []
        for rank, (hit, cross_encoder_score) in enumerate(zip(rerank_pool, rerank_scores, strict=False)):
            base_score = 1.0 if len(rerank_pool) == 1 else 1.0 - (rank / rank_denom)
            combined_score = (
                self.cfg.cross_encoder_rerank_weight * cross_encoder_score
                + (1.0 - self.cfg.cross_encoder_rerank_weight) * base_score
            )
            reranked_hits.append(
                replace(
                    hit,
                    score=combined_score,
                    base_rank_score=base_score,
                    cross_encoder_score=cross_encoder_score,
                )
            )

        reranked_hits.sort(key=lambda item: item.score, reverse=True)
        return reranked_hits + hits[len(rerank_pool) :]

    def _rerank_document_text(self, hit: SearchHit) -> str:
        """Return the best available candidate text for pairwise reranking."""
        if hit.text:
            return hit.text
        fragment_index = self.artifacts.fragment_index_by_id.get(hit.fragment_id)
        if fragment_index is None:
            return ""
        return self.artifacts.fragments[fragment_index].fragment_text
