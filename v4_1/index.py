"""Qdrant indexing and scene-first search for v4.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from qdrant_client import QdrantClient, models

from v1.index import fmt_time

if TYPE_CHECKING:
    from v1.bm25 import SimpleBM25
    from v1.embeddings import TextEncoder
    from v2.embeddings import MultimodalEncoder
    from v2.reranker import VLReranker
    from v4_1.config import Config
    from v4_1.types import SceneGroup, ShotUnit


def _item_id(item: Any, item_type: str) -> str:
    return item.scene_id if item_type == "scene" else item.shot_id


def build_collection_index(
    client: QdrantClient,
    collection_name: str,
    items: list[SceneGroup] | list[ShotUnit],
    text_vectors: np.ndarray,
    multivecs: list[np.ndarray],
    bm25: SimpleBM25,
    text_dim: int,
    mm_dim: int,
    *,
    item_type: str,
    hnsw_m: int = 16,
) -> None:
    """Create one hybrid Qdrant collection for scenes or shots."""
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    mv_config: dict[str, object] = {}
    if hnsw_m == 0:
        mv_config["hnsw_config"] = models.HnswConfigDiff(m=0)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "text_e5": models.VectorParams(size=text_dim, distance=models.Distance.COSINE),
            "multimodal_multivec": models.VectorParams(
                size=mm_dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM),
                **mv_config,
            ),
        },
        sparse_vectors_config={
            "text_sparse": models.SparseVectorParams(index=models.SparseIndexParams()),
        },
    )

    batch_size = 64
    points: list[models.PointStruct] = []
    for index, item in enumerate(items):
        sp_i, sp_v = bm25.encode_document(item.scene_text)
        vecs: dict[str, object] = {
            "text_e5": text_vectors[index].tolist(),
            "multimodal_multivec": multivecs[index].tolist(),
        }
        if sp_i:
            vecs["text_sparse"] = models.SparseVector(indices=sp_i, values=sp_v)
        payload = {
            "item_type": item_type,
            "item_id": _item_id(item, item_type),
            "scene_id": getattr(item, "scene_id", ""),
            "shot_id": getattr(item, "shot_id", ""),
            "scene_group_id": getattr(item, "scene_group_id", getattr(item, "scene_id", "")),
            "shot_ids": getattr(item, "shot_ids", []),
            "title_id": item.title_id,
            "start_ms": item.start_ms,
            "end_ms": item.end_ms,
            "subtitle_text": item.subtitle_text,
            "ocr_text": item.ocr_text,
            "scene_text": item.scene_text,
            "keyframe_paths": item.keyframe_paths,
            "duration_sec": item.duration_sec,
            "n_keyframes": multivecs[index].shape[0],
        }
        points.append(models.PointStruct(id=index, vector=vecs, payload=payload))

    for start in range(0, len(points), batch_size):
        client.upsert(collection_name=collection_name, points=points[start : start + batch_size])

    count = client.get_collection(collection_name).points_count
    print(f"Indexed {count} {item_type} points into {collection_name}")


def build_scene_index(
    client: QdrantClient,
    cfg: Config,
    scenes: list[SceneGroup],
    text_vectors: np.ndarray,
    multivecs: list[np.ndarray],
    bm25: SimpleBM25,
    text_dim: int,
    mm_dim: int,
) -> None:
    """Build the scene-group retrieval collection."""
    build_collection_index(
        client,
        cfg.scene_collection_name,
        scenes,
        text_vectors,
        multivecs,
        bm25,
        text_dim,
        mm_dim,
        item_type="scene",
        hnsw_m=cfg.multivector_hnsw_m,
    )


def build_shot_index(
    client: QdrantClient,
    cfg: Config,
    shots: list[ShotUnit],
    text_vectors: np.ndarray,
    multivecs: list[np.ndarray],
    bm25: SimpleBM25,
    text_dim: int,
    mm_dim: int,
) -> None:
    """Build the shot retrieval collection."""
    build_collection_index(
        client,
        cfg.shot_collection_name,
        shots,
        text_vectors,
        multivecs,
        bm25,
        text_dim,
        mm_dim,
        item_type="shot",
        hnsw_m=cfg.multivector_hnsw_m,
    )


def _make_query_filter(title_id: str | None = None, scene_group_id: str | None = None) -> models.Filter | None:
    conditions: list[models.FieldCondition] = []
    if title_id:
        conditions.append(models.FieldCondition(key="title_id", match=models.MatchValue(value=title_id)))
    if scene_group_id:
        conditions.append(models.FieldCondition(key="scene_group_id", match=models.MatchValue(value=scene_group_id)))
    if not conditions:
        return None
    return models.Filter(must=conditions)


def _rerank_hits(query: str, hits: list[dict], reranker: VLReranker, limit: int) -> list[dict]:
    scored: list[tuple[float, dict]] = []
    for hit in hits:
        kf = hit.get("keyframe_paths", [])
        mid_kf = kf[len(kf) // 2] if kf else None
        score = reranker.score_pair(query, mid_kf, hit.get("scene_text", ""))
        scored.append((score, {**hit, "rerank_score": score}))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [hit for _, hit in scored[:limit]]


def search_collection(  # noqa: PLR0913
    client: QdrantClient,
    collection_name: str,
    cfg: Config,
    text_encoder: TextEncoder,
    mm_encoder: MultimodalEncoder,
    bm25: SimpleBM25,
    query: str,
    *,
    reranker: VLReranker | None = None,
    title_id: str | None = None,
    scene_group_id: str | None = None,
    limit: int = 10,
    use_multimodal: bool = True,
    use_sparse: bool = True,
) -> list[dict]:
    """Hybrid search in one collection with late fusion."""
    q_text = text_encoder.encode_query(query)
    fetch_limit = cfg.rerank_top_n if reranker else limit
    query_limit = max(fetch_limit, cfg.prefetch_limit) if scene_group_id else fetch_limit

    prefetch: list[models.Prefetch] = [
        models.Prefetch(query=q_text.tolist(), using="text_e5", limit=cfg.prefetch_limit),
    ]
    if use_multimodal:
        q_mm = mm_encoder.encode_query(query)
        prefetch.append(models.Prefetch(query=[q_mm.tolist()], using="multimodal_multivec", limit=cfg.prefetch_limit))
    if use_sparse:
        sp_i, sp_v = bm25.encode_query(query)
        if sp_i:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=sp_i, values=sp_v),
                    using="text_sparse",
                    limit=cfg.prefetch_limit,
                )
            )

    result = client.query_points(
        collection_name=collection_name,
        prefetch=prefetch,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=_make_query_filter(title_id=title_id, scene_group_id=scene_group_id),
        limit=query_limit,
        with_payload=True,
    )

    hits: list[dict] = []
    for point in result.points:
        payload = point.payload or {}
        hits.append(
            {
                "score": point.score,
                "item_id": payload["item_id"],
                "scene_id": payload.get("scene_id") or payload["item_id"],
                "shot_id": payload.get("shot_id") or "",
                "scene_group_id": payload.get("scene_group_id") or payload.get("scene_id") or "",
                "shot_ids": payload.get("shot_ids", []),
                "title_id": payload["title_id"],
                "start_ms": payload["start_ms"],
                "end_ms": payload["end_ms"],
                "start_fmt": fmt_time(payload["start_ms"]),
                "end_fmt": fmt_time(payload["end_ms"]),
                "subtitle_text": payload["subtitle_text"],
                "ocr_text": payload["ocr_text"],
                "scene_text": payload.get("scene_text", ""),
                "keyframe_paths": payload["keyframe_paths"],
                "duration_sec": payload["duration_sec"],
                "n_keyframes": payload.get("n_keyframes", 1),
                "item_type": payload.get("item_type", ""),
            }
        )

    if scene_group_id:
        hits = [hit for hit in hits if hit.get("scene_group_id") == scene_group_id]
    if title_id:
        hits = [hit for hit in hits if hit.get("title_id") == title_id]

    if reranker and hits:
        return _rerank_hits(query, hits, reranker, limit)
    return hits[:limit]


def search_scene_groups(
    client: QdrantClient,
    cfg: Config,
    text_encoder: TextEncoder,
    mm_encoder: MultimodalEncoder,
    bm25: SimpleBM25,
    query: str,
    *,
    reranker: VLReranker | None = None,
    title_id: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Retrieve scene groups first."""
    return search_collection(
        client,
        cfg.scene_collection_name,
        cfg,
        text_encoder,
        mm_encoder,
        bm25,
        query,
        reranker=reranker,
        title_id=title_id,
        limit=limit or cfg.scene_search_limit,
    )


def search_supporting_shots(
    client: QdrantClient,
    cfg: Config,
    text_encoder: TextEncoder,
    mm_encoder: MultimodalEncoder,
    bm25: SimpleBM25,
    query: str,
    scene_group_id: str,
    *,
    reranker: VLReranker | None = None,
    title_id: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Retrieve shots only inside the selected scene group."""
    return search_collection(
        client,
        cfg.shot_collection_name,
        cfg,
        text_encoder,
        mm_encoder,
        bm25,
        query,
        reranker=reranker,
        title_id=title_id,
        scene_group_id=scene_group_id,
        limit=limit or cfg.supporting_shot_limit,
    )


def search_scene_then_shots(  # noqa: PLR0913
    client: QdrantClient,
    cfg: Config,
    text_encoder: TextEncoder,
    mm_encoder: MultimodalEncoder,
    scene_bm25: SimpleBM25,
    shot_bm25: SimpleBM25,
    query: str,
    *,
    reranker: VLReranker | None = None,
    title_id: str | None = None,
    scene_limit: int | None = None,
    shot_limit: int | None = None,
) -> list[dict]:
    """Scene-first retrieval with supporting shots inside each top scene."""
    scene_hits = search_scene_groups(
        client,
        cfg,
        text_encoder,
        mm_encoder,
        scene_bm25,
        query,
        reranker=reranker,
        title_id=title_id,
        limit=scene_limit or cfg.scene_search_limit,
    )
    for scene_hit in scene_hits:
        scene_hit["supporting_shots"] = search_supporting_shots(
            client,
            cfg,
            text_encoder,
            mm_encoder,
            shot_bm25,
            query,
            scene_hit["scene_id"],
            reranker=reranker,
            title_id=title_id,
            limit=shot_limit or cfg.supporting_shot_limit,
        )
    return scene_hits
