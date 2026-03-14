"""CLI demo for v4.1 scene-first retrieval."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from typing import Any

import torch

from v2.rag import build_rag_context
from v2.reranker import VLReranker
from v4.rag import VLLMRAGGenerator
from v4_1.config import Config
from v4_1.index import build_scene_index, build_shot_index, search_scene_then_shots
from v4_1.persistence import load_index, save_index
from v4_1.pipeline import Pipeline


def _free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _show_results(scene_hits: list[dict], max_scenes: int = 5, max_shots: int = 2) -> None:
    if not scene_hits:
        print("  Nothing found.")
        return

    for index, scene in enumerate(scene_hits[:max_scenes]):
        rerank = f"  rerank={scene['rerank_score']:.4f}" if "rerank_score" in scene else ""
        print(
            f"  #{index + 1}  score={scene['score']:.4f}{rerank}  "
            f"[{scene['start_fmt']}-{scene['end_fmt']}] ({scene['duration_sec']:.1f}s, shots={len(scene.get('shot_ids', []))})"
        )
        if scene["scene_text"]:
            snippet = scene["scene_text"][:220]
            print(f"       {snippet}{'...' if len(scene['scene_text']) > 220 else ''}")
        for shot in scene.get("supporting_shots", [])[:max_shots]:
            print(
                f"       -> shot {shot['shot_id']}  score={shot['score']:.4f}  "
                f"[{shot['start_fmt']}-{shot['end_fmt']}]"
            )
            if shot["scene_text"]:
                shot_snippet = shot["scene_text"][:160]
                print(f"          {shot_snippet}{'...' if len(shot['scene_text']) > 160 else ''}")
        print()


def _ensure_search_models(pipe: Pipeline, cfg: Config) -> None:
    if pipe.text_encoder is None:
        from v2.embeddings import TextEncoder

        print("Loading text encoder on demand...")
        pipe.text_encoder = TextEncoder(cfg.text_model_name)
    if pipe.mm_encoder is None:
        from v2.embeddings import MultimodalEncoder

        print("Loading multimodal encoder on demand...")
        pipe.mm_encoder = MultimodalEncoder(cfg.multimodal_model_name)


def _free_search_models(pipe: Pipeline) -> None:
    if pipe.text_encoder is not None:
        del pipe.text_encoder
        pipe.text_encoder = None
    if pipe.mm_encoder is not None:
        del pipe.mm_encoder
        pipe.mm_encoder = None
    _free_gpu()


def _ensure_reranker(pipe: Pipeline, cfg: Config) -> None:
    if not cfg.reranker_enabled or pipe.reranker is not None:
        return
    print("Loading reranker on demand...")
    pipe.reranker = VLReranker(cfg.reranker_model_name)


def _ensure_rag(pipe: Pipeline, cfg: Config) -> None:
    if pipe.rag is not None or not cfg.rag_enabled:
        return
    if cfg.vllm_offload_reranker_for_rag and pipe.reranker is not None:
        print("Offloading reranker before vLLM RAG...")
        del pipe.reranker
        pipe.reranker = None
        _free_gpu()
    if cfg.vllm_offload_search_models_for_rag:
        print("Offloading search encoders before vLLM RAG...")
        _free_search_models(pipe)
    print("Connecting to vLLM RAG backend...")
    pipe.rag = VLLMRAGGenerator(cfg)


def _rag_fallback_message(pipe: Pipeline, cfg: Config, query: str, hits: list[dict], error: str | None = None) -> str:
    reason = error
    if reason is None and not cfg.rag_enabled:
        reason = (
            "RAG backend is disabled in this runtime profile. "
            "V4.1 expects local vLLM; Kaggle should be used for retrieval/indexing only."
        )
    if reason is None:
        reason = "RAG backend is unavailable."

    ctx = build_rag_context(hits, pipe.scenes)
    if not ctx:
        return reason
    return f"{reason}\n\nRetrieved context for `{query}`:\n\n{ctx[:1000]}"


def _do_search(pipe: Pipeline, cfg: Config, query: str, limit: int, use_reranker: bool) -> list[dict]:
    if pipe.qdrant is None or pipe.scene_bm25 is None or pipe.shot_bm25 is None:
        return []
    _ensure_search_models(pipe, cfg)
    if pipe.text_encoder is None or pipe.mm_encoder is None:
        return []
    reranker = None
    if use_reranker:
        _ensure_reranker(pipe, cfg)
        reranker = pipe.reranker
    return search_scene_then_shots(
        pipe.qdrant,
        cfg,
        pipe.text_encoder,
        pipe.mm_encoder,
        pipe.scene_bm25,
        pipe.shot_bm25,
        query,
        reranker=reranker,
        scene_limit=limit,
        shot_limit=cfg.supporting_shot_limit,
    )


def _hydrate_from_saved_index(pipe: Pipeline, cfg: Config, data: dict[str, Any]) -> None:
    from qdrant_client import QdrantClient

    pipe.shots = data["shots"]
    pipe.scenes = data["scenes"]
    pipe.thresholds = data.get("thresholds", {})
    pipe.boundary_features = data.get("boundary_features", [])
    pipe.merge_flags = data.get("merge_flags", [])
    pipe.shot_text_vectors = data["shot_text_vectors"]
    pipe.scene_text_vectors = data["scene_text_vectors"]
    pipe.shot_multivecs = data["shot_multivecs"]
    pipe.scene_multivecs = data["scene_multivecs"]
    pipe.shot_bm25 = data["shot_bm25"]
    pipe.scene_bm25 = data["scene_bm25"]

    pipe.qdrant = QdrantClient(":memory:")
    mm_dim = next((mv.shape[1] for mv in pipe.scene_multivecs if mv.size), 0)
    build_scene_index(
        pipe.qdrant,
        cfg,
        pipe.scenes,
        pipe.scene_text_vectors,
        pipe.scene_multivecs,
        pipe.scene_bm25,
        pipe.scene_text_vectors.shape[1],
        mm_dim,
    )
    build_shot_index(
        pipe.qdrant,
        cfg,
        pipe.shots,
        pipe.shot_text_vectors,
        pipe.shot_multivecs,
        pipe.shot_bm25,
        pipe.shot_text_vectors.shape[1],
        mm_dim,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Video RAG v4.1 — scene-first interactive demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built v4.1 index")
    parser.add_argument("--save-index", type=str, default=None, help="Save index after building")
    parser.add_argument("--no-appearance", action="store_true", help="Disable Qwen3-VL image-only appearance channel")
    parser.add_argument("--no-reranker", action="store_true", help="Disable VL reranker")
    args = parser.parse_args()

    cfg = Config()
    if args.video:
        cfg.video_path = args.video
    if args.subtitles:
        cfg.subtitle_path = args.subtitles
    if args.no_appearance:
        cfg.appearance_encoder_enabled = False
    if args.no_reranker:
        cfg.reranker_enabled = False

    pipe = Pipeline(cfg)
    if args.index and os.path.exists(args.index):
        _hydrate_from_saved_index(pipe, cfg, load_index(args.index))
    else:
        pipe.run()

    if pipe.qdrant is None or pipe.scene_bm25 is None or pipe.shot_bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    if args.save_index:
        save_index(
            {
                "shots": pipe.shots,
                "scenes": pipe.scenes,
                "thresholds": pipe.thresholds,
                "boundary_features": pipe.boundary_features,
                "merge_flags": pipe.merge_flags,
                "shot_text_vectors": pipe.shot_text_vectors,
                "scene_text_vectors": pipe.scene_text_vectors,
                "shot_multivecs": pipe.shot_multivecs,
                "scene_multivecs": pipe.scene_multivecs,
                "shot_bm25": pipe.shot_bm25,
                "scene_bm25": pipe.scene_bm25,
            },
            args.save_index,
        )

    reranker_status = "ON" if cfg.reranker_enabled else "OFF"
    total_scene_kf = sum(mv.shape[0] for mv in pipe.scene_multivecs)
    print(f"\n{'=' * 60}")
    print(
        f"  Video RAG v4.1 — {len(pipe.scenes)} scenes from {len(pipe.shots)} shots, "
        f"{total_scene_kf} scene keyframe vectors | reranker: {reranker_status}"
    )
    print("  Commands: query, 'rag <question>', or 'quit'")
    print(f"{'=' * 60}\n")

    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Bye!")
            break

        if query.lower().startswith("rag "):
            query = query[4:].strip()
            if not query:
                print("Usage: rag <your question>")
                continue
            hits = _do_search(pipe, cfg, query, cfg.scene_search_limit, cfg.reranker_enabled)
            print()
            _show_results(hits, max_scenes=3)
            _ensure_rag(pipe, cfg)
            if pipe.rag:
                try:
                    print("Generating answer via vLLM...\n")
                    answer = pipe.rag.answer(query, hits, pipe.scenes)
                    print(f"  {answer}\n")
                except RuntimeError as exc:
                    print(f"{_rag_fallback_message(pipe, cfg, query, hits, str(exc))}\n")
            else:
                print(f"{_rag_fallback_message(pipe, cfg, query, hits)}\n")
            continue

        hits = _do_search(pipe, cfg, query, cfg.scene_search_limit, cfg.reranker_enabled)
        print()
        _show_results(hits)


if __name__ == "__main__":
    main()
