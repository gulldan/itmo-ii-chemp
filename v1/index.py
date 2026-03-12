"""Qdrant in-memory indexing and hybrid search."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

if TYPE_CHECKING:
    from v1.bm25 import SimpleBM25
    from v1.config import Config
    from v1.embeddings import TextEncoder, VisualEncoder
    from v1.scene import Scene


def fmt_time(ms: int) -> str:
    """Format milliseconds as ``H:MM:SS`` or ``M:SS``."""
    total = ms // 1000
    h, r = divmod(total, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def build_index(
    client: QdrantClient,
    collection_name: str,
    scenes: Sequence[Scene],
    text_vectors: np.ndarray,
    visual_vectors: np.ndarray,
    bm25: SimpleBM25,
    text_dim: int,
    vis_dim: int,
) -> None:
    """Create Qdrant collection and upsert all scene points.

    Args:
        client: Qdrant client instance.
        collection_name: Name for the collection.
        scenes: Scene objects.
        text_vectors: ``(N, text_dim)`` dense embeddings.
        visual_vectors: ``(N, vis_dim)`` dense embeddings.
        bm25: Fitted BM25 instance.
        text_dim: Text embedding dimensionality.
        vis_dim: Visual embedding dimensionality.
    """
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "text_e5": VectorParams(size=text_dim, distance=Distance.COSINE),
            "visual_siglip": VectorParams(size=vis_dim, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "text_sparse": SparseVectorParams(index=SparseIndexParams()),
        },
    )

    batch_size = 128
    points: list[PointStruct] = []
    for i, scene in enumerate(scenes):
        sp_i, sp_v = bm25.encode_document(scene.scene_text)
        vecs: dict = {
            "text_e5": text_vectors[i].tolist(),
            "visual_siglip": visual_vectors[i].tolist(),
        }
        if sp_i:
            vecs["text_sparse"] = SparseVector(indices=sp_i, values=sp_v)
        points.append(
            PointStruct(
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
                },
            )
        )

    for b in range(0, len(points), batch_size):
        client.upsert(collection_name=collection_name, points=points[b : b + batch_size])

    count = client.get_collection(collection_name).points_count
    print(f"Indexed {count} points")


def search_scenes(
    client: QdrantClient,
    cfg: Config,
    text_encoder: TextEncoder,
    visual_encoder: VisualEncoder,
    bm25: SimpleBM25,
    query: str,
    title_id: str | None = None,
    limit: int = 10,
    *,
    use_visual: bool = True,
    use_sparse: bool = True,
) -> list[dict]:
    """Hybrid search: text_e5 + visual_siglip + BM25 -> RRF fusion.

    Args:
        client: Qdrant client.
        cfg: Pipeline config.
        text_encoder: Text encoder instance.
        visual_encoder: Visual encoder instance.
        bm25: Fitted BM25.
        query: Query text.
        title_id: Filter by movie (None = all).
        limit: Number of results.
        use_visual: Enable SigLIP branch.
        use_sparse: Enable BM25 branch.

    Returns:
        Hit dicts with score, scene_id, timecodes, text, etc.
    """
    q_text = text_encoder.encode_query(query)
    pf: list[Prefetch] = [
        Prefetch(query=q_text.tolist(), using="text_e5", limit=cfg.prefetch_limit),
    ]
    if use_visual:
        pf.append(Prefetch(query=visual_encoder.encode_text(query).tolist(), using="visual_siglip", limit=cfg.prefetch_limit))
    if use_sparse:
        si, sv = bm25.encode_query(query)
        if si:
            pf.append(Prefetch(query=SparseVector(indices=si, values=sv), using="text_sparse", limit=cfg.prefetch_limit))

    qf = Filter(must=[FieldCondition(key="title_id", match=MatchValue(value=title_id))]) if title_id else None
    res = client.query_points(
        collection_name=cfg.collection_name,
        prefetch=pf,
        query=FusionQuery(fusion=Fusion.RRF),
        query_filter=qf,
        limit=limit,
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
            }
        )
    return hits
