"""V3 Qdrant indexing — 3-channel hybrid with multivector (MaxSim) for visual channel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qdrant_client import QdrantClient, models

from v1.index import fmt_time

if TYPE_CHECKING:
    from v1.bm25 import SimpleBM25
    from v1.embeddings import TextEncoder
    from v1.scene import Scene
    from v2.embeddings import MultimodalEncoder
    from v2.reranker import VLReranker
    from v3.config import Config


def build_index(
    client: QdrantClient,
    collection_name: str,
    scenes: list[Scene],
    text_vectors: np.ndarray,
    multivecs: list[np.ndarray],
    bm25: SimpleBM25,
    text_dim: int,
    mm_dim: int,
    hnsw_m: int = 16,
) -> None:
    """Create Qdrant collection with e5 + multivector (MaxSim) + BM25.

    Args:
        client: Qdrant client.
        collection_name: Collection name.
        scenes: Scene objects.
        text_vectors: ``(N, text_dim)`` e5 embeddings.
        multivecs: List of ``(N_kf, mm_dim)`` arrays per scene.
        bm25: Fitted BM25.
        text_dim: Text embedding dimensionality.
        mm_dim: Multimodal embedding dimensionality.
        hnsw_m: HNSW m for multivector field (0 = disabled).
    """
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    mv_config: dict = {}
    if hnsw_m == 0:
        mv_config["hnsw_config"] = models.HnswConfigDiff(m=0)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "text_e5": models.VectorParams(size=text_dim, distance=models.Distance.COSINE),
            "multimodal_multivec": models.VectorParams(
                size=mm_dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM,
                ),
                **mv_config,
            ),
        },
        sparse_vectors_config={
            "text_sparse": models.SparseVectorParams(index=models.SparseIndexParams()),
        },
    )

    batch_size = 64
    points: list[models.PointStruct] = []
    for i, scene in enumerate(scenes):
        sp_i, sp_v = bm25.encode_document(scene.scene_text)
        vecs: dict = {
            "text_e5": text_vectors[i].tolist(),
            "multimodal_multivec": multivecs[i].tolist(),
        }
        if sp_i:
            vecs["text_sparse"] = models.SparseVector(indices=sp_i, values=sp_v)
        points.append(
            models.PointStruct(
                id=i,
                vector=vecs,
                payload={
                    "scene_id": scene.scene_id,
                    "title_id": scene.title_id,
                    "start_ms": scene.start_ms,
                    "end_ms": scene.end_ms,
                    "subtitle_text": scene.subtitle_text,
                    "ocr_text": scene.ocr_text,
                    "keyframe_paths": scene.keyframe_paths,
                    "duration_sec": scene.duration_sec,
                    "n_keyframes": multivecs[i].shape[0],
                },
            )
        )

    for b in range(0, len(points), batch_size):
        client.upsert(collection_name=collection_name, points=points[b : b + batch_size])

    count = client.get_collection(collection_name).points_count
    print(f"Indexed {count} points (multivector)")


def search_scenes(  # noqa: PLR0913
    client: QdrantClient,
    cfg: Config,
    text_encoder: TextEncoder,
    mm_encoder: MultimodalEncoder,
    bm25: SimpleBM25,
    query: str,
    reranker: VLReranker | None = None,
    title_id: str | None = None,
    limit: int = 10,
    *,
    use_multimodal: bool = True,
    use_sparse: bool = True,
) -> list[dict]:
    """Hybrid search: e5 + multivector (MaxSim) + BM25 -> RRF -> optional reranker.

    Args:
        client: Qdrant client.
        cfg: V3 config.
        text_encoder: Text encoder (e5).
        mm_encoder: Multimodal encoder (Qwen3-VL-Embedding).
        bm25: Fitted BM25.
        query: Query text.
        reranker: Optional VL reranker.
        title_id: Filter by movie (None = all).
        limit: Final number of results.
        use_multimodal: Enable multivector branch.
        use_sparse: Enable BM25 branch.

    Returns:
        Hit dicts with score, scene_id, timecodes, text, etc.
    """
    q_text = text_encoder.encode_query(query)
    fetch_limit = cfg.rerank_top_n if reranker else limit

    pf: list[models.Prefetch] = [
        models.Prefetch(query=q_text.tolist(), using="text_e5", limit=cfg.prefetch_limit),
    ]
    if use_multimodal:
        q_mm = mm_encoder.encode_query(query)
        # Multivector query must be a matrix (list of lists) — wrap single vector as 1×dim
        pf.append(models.Prefetch(query=[q_mm.tolist()], using="multimodal_multivec", limit=cfg.prefetch_limit))
    if use_sparse:
        si, sv = bm25.encode_query(query)
        if si:
            pf.append(
                models.Prefetch(query=models.SparseVector(indices=si, values=sv), using="text_sparse", limit=cfg.prefetch_limit)
            )

    qf = (
        models.Filter(must=[models.FieldCondition(key="title_id", match=models.MatchValue(value=title_id))]) if title_id else None
    )
    res = client.query_points(
        collection_name=cfg.collection_name,
        prefetch=pf,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=qf,
        limit=fetch_limit,
        with_payload=True,
    )

    hits: list[dict] = []
    for p in res.points:
        pl = p.payload or {}
        hits.append(
            {
                "score": p.score,
                "scene_id": pl["scene_id"],
                "start_ms": pl["start_ms"],
                "end_ms": pl["end_ms"],
                "start_fmt": fmt_time(pl["start_ms"]),
                "end_fmt": fmt_time(pl["end_ms"]),
                "subtitle_text": pl["subtitle_text"],
                "ocr_text": pl["ocr_text"],
                "keyframe_paths": pl["keyframe_paths"],
                "duration_sec": pl["duration_sec"],
                "n_keyframes": pl.get("n_keyframes", 1),
            }
        )

    if reranker and hits:
        hits = reranker.rerank(query, hits, top_k=limit)

    return hits[:limit]
