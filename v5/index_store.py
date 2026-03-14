"""Qdrant index store stage for the V5 baseline."""

from __future__ import annotations

import time

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient, models

from v5.config import Config
from v5.contracts import FragmentRecord, SearchHit
from v5.sparse import SparseBM25
from v5.utils import fmt_time

type PointVectorValue = (
    list[float] | list[list[float]] | models.SparseVector | models.Document | models.Image | models.InferenceObject
)
type PointVector = dict[str, PointVectorValue]


def build_index(
    client: QdrantClient,
    collection_name: str,
    fragments: list[FragmentRecord],
    text_vectors: np.ndarray,
    word_bm25: SparseBM25,
    char_bm25: SparseBM25,
    text_dim: int,
) -> None:
    """Create the fragment-level hybrid index for V5.

    Args:
        client: Qdrant client instance.
        collection_name: Target collection name.
        fragments: Fragment records to index.
        text_vectors: Dense fragment embeddings.
        word_bm25: Sparse BM25 encoder over word tokens.
        char_bm25: Sparse BM25 encoder over character trigrams.
        text_dim: Dense embedding dimensionality.
    """
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    t0 = time.perf_counter()
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"text_e5": models.VectorParams(size=text_dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={
            "text_sparse": models.SparseVectorParams(index=models.SparseIndexParams()),
            "char_sparse": models.SparseVectorParams(index=models.SparseIndexParams()),
        },
    )
    logger.info("qdrant create_collection: {:.4f}s (dim={})", time.perf_counter() - t0, text_dim)

    t0 = time.perf_counter()
    batch_size = 256
    points: list[models.PointStruct] = []
    for index, fragment in enumerate(fragments):
        text_indices, text_values = word_bm25.encode_document(fragment.fragment_text)
        char_indices, char_values = char_bm25.encode_document(fragment.fragment_text)
        vectors: PointVector = {"text_e5": text_vectors[index].tolist()}
        if text_indices:
            vectors["text_sparse"] = models.SparseVector(indices=text_indices, values=text_values)
        if char_indices:
            vectors["char_sparse"] = models.SparseVector(indices=char_indices, values=char_values)

        points.append(
            models.PointStruct(
                id=index,
                vector=vectors,
                payload={
                    "fragment_id": fragment.fragment_id,
                    "scene_id": fragment.scene_id,
                    "video_file": fragment.video_file,
                    "start_ms": fragment.start_ms,
                    "end_ms": fragment.end_ms,
                    "text": fragment.fragment_text,
                    "duration_sec": fragment.duration_sec,
                },
            )
        )
    logger.info("qdrant points prepared: {:.4f}s ({} points)", time.perf_counter() - t0, len(points))

    t0 = time.perf_counter()
    for offset in range(0, len(points), batch_size):
        client.upsert(collection_name=collection_name, points=points[offset : offset + batch_size])
    logger.info("qdrant upsert: {:.4f}s ({} batches of {})", time.perf_counter() - t0,
                 (len(points) + batch_size - 1) // batch_size, batch_size)


def _points_to_hits(points: list[models.ScoredPoint]) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for point in points:
        payload = point.payload or {}
        hits.append(
            SearchHit(
                score=float(point.score),
                fragment_id=str(payload["fragment_id"]),
                scene_id=str(payload["scene_id"]),
                video_file=str(payload["video_file"]),
                start_ms=int(payload["start_ms"]),
                end_ms=int(payload["end_ms"]),
                start_fmt=fmt_time(int(payload["start_ms"])),
                end_fmt=fmt_time(int(payload["end_ms"])),
                text=str(payload["text"]),
                duration_sec=float(payload["duration_sec"]),
            )
        )
    return hits


def _query_variant(
    client: QdrantClient,
    cfg: Config,
    word_bm25: SparseBM25,
    char_bm25: SparseBM25,
    query: str,
    query_vector: np.ndarray,
    fetch_limit: int,
    ) -> list[SearchHit]:
    """Run retrieval for one query variant.

    Args:
        client: Qdrant client instance.
        cfg: Runtime configuration.
        word_bm25: Sparse BM25 encoder over word tokens.
        char_bm25: Sparse BM25 encoder over character trigrams.
        query: Normalized query variant.
        query_vector: Dense embedding for the query variant.
        fetch_limit: Maximum number of candidates to fetch.

    Returns:
        Search hits returned by fused retrieval.
    """
    t0 = time.perf_counter()
    prefetch: list[models.Prefetch] = [models.Prefetch(query=query_vector.tolist(), using="text_e5", limit=cfg.prefetch_limit)]

    word_indices, word_values = word_bm25.encode_query(query)
    if word_indices:
        prefetch.append(
            models.Prefetch(
                query=models.SparseVector(indices=word_indices, values=word_values),
                using="text_sparse",
                limit=cfg.prefetch_limit,
            )
        )

    char_indices, char_values = char_bm25.encode_query(query)
    if char_indices:
        prefetch.append(
            models.Prefetch(
                query=models.SparseVector(indices=char_indices, values=char_values),
                using="char_sparse",
                limit=cfg.prefetch_limit,
            )
        )

    response = client.query_points(
        collection_name=cfg.collection_name,
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=fetch_limit,
        with_payload=True,
    )
    hits = _points_to_hits(response.points)
    logger.debug("_query_variant: {:.4f}s, {} prefetch branches, {} hits, query={!r}",
                 time.perf_counter() - t0, len(prefetch), len(hits), query[:60])
    return hits


def search_fragments(
    client: QdrantClient,
    cfg: Config,
    word_bm25: SparseBM25,
    char_bm25: SparseBM25,
    query_variants: list[str],
    query_vectors: np.ndarray,
    limit: int,
) -> list[SearchHit]:
    """Run hybrid fragment search across multiple query variants.

    Args:
        client: Qdrant client instance.
        cfg: Runtime configuration.
        word_bm25: Sparse BM25 encoder over word tokens.
        char_bm25: Sparse BM25 encoder over character trigrams.
        query_variants: Query variants to search.
        query_vectors: Dense query embeddings aligned with ``query_variants``.
        limit: Candidate pool size.

    Returns:
        Deduplicated fused hits sorted by score.
    """
    t0 = time.perf_counter()
    merged: dict[str, SearchHit] = {}
    for variant, query_vector in zip(query_variants, query_vectors, strict=False):
        for hit in _query_variant(client, cfg, word_bm25, char_bm25, variant, query_vector, limit):
            current = merged.get(hit.fragment_id)
            if current is None or hit.score > current.score:
                hit.query_variant = variant
                merged[hit.fragment_id] = hit

    result = sorted(merged.values(), key=lambda item: item.score, reverse=True)
    logger.info("search_fragments: {:.4f}s, {} variants -> {} merged hits",
                 time.perf_counter() - t0, len(query_variants), len(result))
    return result
