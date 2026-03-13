"""CLI demo for Video RAG v4."""

from __future__ import annotations

import argparse
import gc
import os
import sys

import torch

from v2.rag import build_rag_context
from v2.reranker import VLReranker
from v4.config import Config
from v4.index import build_index, search_scenes
from v4.persistence import load_index, save_index
from v4.pipeline import Pipeline
from v4.rag import VLLMRAGGenerator


def _free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _show_results(hits: list[dict], n: int = 5) -> None:
    if not hits:
        print("  Nothing found.")
        return
    for i, h in enumerate(hits[:n]):
        rerank = f"  rerank={h['rerank_score']:.4f}" if "rerank_score" in h else ""
        nkf = f"  kf={h.get('n_keyframes', '?')}"
        print(f"  #{i + 1}  score={h['score']:.4f}{rerank}{nkf}  [{h['start_fmt']}-{h['end_fmt']}] ({h['duration_sec']:.1f}s)")
        if h["subtitle_text"]:
            text = h["subtitle_text"][:200]
            print(f"       {text}{'...' if len(h['subtitle_text']) > 200 else ''}")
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
    if pipe.rag is not None:
        return
    if not cfg.rag_enabled:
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
            "V4 expects local vLLM; Kaggle should be used for retrieval/indexing only."
        )
    if reason is None:
        reason = "RAG backend is unavailable."

    ctx = build_rag_context(hits, pipe.scenes)
    if not ctx:
        return reason
    return f"{reason}\n\nRetrieved context for `{query}`:\n\n{ctx[:1000]}"


def _do_search(pipe: Pipeline, cfg: Config, query: str, limit: int, use_reranker: bool) -> list[dict]:
    if pipe.qdrant is None or pipe.bm25 is None:
        return []
    _ensure_search_models(pipe, cfg)
    if pipe.text_encoder is None or pipe.mm_encoder is None:
        return []
    reranker = None
    if use_reranker:
        _ensure_reranker(pipe, cfg)
        reranker = pipe.reranker
    return search_scenes(
        pipe.qdrant,
        cfg,
        pipe.text_encoder,
        pipe.mm_encoder,
        pipe.bm25,
        query,
        reranker=reranker,
        limit=limit,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Video RAG v4 — interactive demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built v4 index")
    parser.add_argument("--save-index", type=str, default=None, help="Save index after building")
    parser.add_argument("--no-reranker", action="store_true", help="Disable VL reranker")
    args = parser.parse_args()

    cfg = Config()
    if args.video:
        cfg.video_path = args.video
    if args.subtitles:
        cfg.subtitle_path = args.subtitles
    if args.no_reranker:
        cfg.reranker_enabled = False

    pipe = Pipeline(cfg)

    if args.index and os.path.exists(args.index):
        from qdrant_client import QdrantClient

        scenes, text_vectors, multivecs, bm25 = load_index(args.index)
        pipe.scenes = scenes
        pipe.text_vectors = text_vectors
        pipe.multivecs = multivecs
        pipe.bm25 = bm25

        print("Building Qdrant index...")
        pipe.qdrant = QdrantClient(":memory:")
        mm_dim = next((mv.shape[1] for mv in multivecs if mv.size), 0)
        build_index(
            pipe.qdrant,
            cfg.collection_name,
            scenes,
            text_vectors,
            multivecs,
            bm25,
            text_vectors.shape[1],
            mm_dim,
            cfg.multivector_hnsw_m,
        )
    else:
        pipe.run()

    if cfg.search_preload_on_start:
        _ensure_search_models(pipe, cfg)

    if args.save_index and pipe.bm25 is not None:
        save_index(pipe.scenes, pipe.text_vectors, pipe.multivecs, pipe.bm25, args.save_index)

    if pipe.qdrant is None or pipe.bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    reranker_status = "ON" if cfg.reranker_enabled else "OFF"
    total_kf = sum(mv.shape[0] for mv in pipe.multivecs)
    print(f"\n{'=' * 60}")
    print(f"  Video RAG v4 — {len(pipe.scenes)} scenes, {total_kf} keyframe vectors | reranker: {reranker_status}")
    print("  Commands: query, 'rag <question>' (local vLLM), or 'quit'")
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
            hits = _do_search(pipe, cfg, query, 3, cfg.reranker_enabled)
            _show_results(hits, n=3)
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

        hits = _do_search(pipe, cfg, query, 5, cfg.reranker_enabled)
        print()
        _show_results(hits)


if __name__ == "__main__":
    main()
