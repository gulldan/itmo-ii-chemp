"""CLI demo for Video RAG v3.

Usage:
    uv run python -m v3.demo
    uv run python -m v3.demo --video path/to/video.mp4
    uv run python -m v3.demo --index output/index_v3.pkl
"""

from __future__ import annotations

import argparse
import os
import sys

from v2.rag import build_rag_context
from v3.config import Config
from v3.index import search_scenes
from v3.persistence import load_index, save_index
from v3.pipeline import Pipeline


def _show_results(hits: list[dict], n: int = 5) -> None:
    """Print search results to stdout."""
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


def main() -> None:
    """Run the interactive v3 demo."""
    parser = argparse.ArgumentParser(description="Video RAG v3 — interactive demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built v3 index")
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

        from v2.embeddings import MultimodalEncoder, TextEncoder
        from v2.rag import RAGGenerator
        from v2.reranker import VLReranker
        from v3.index import build_index

        scenes, text_vectors, multivecs, bm25 = load_index(args.index)
        pipe.scenes = scenes
        pipe.text_vectors = text_vectors
        pipe.multivecs = multivecs
        pipe.bm25 = bm25

        print("Loading models...")
        pipe.text_encoder = TextEncoder(cfg.text_model_name)
        pipe.mm_encoder = MultimodalEncoder(cfg.multimodal_model_name)

        print("Building Qdrant index...")
        pipe.qdrant = QdrantClient(":memory:")
        build_index(
            pipe.qdrant,
            cfg.collection_name,
            scenes,
            text_vectors,
            multivecs,
            bm25,
            pipe.text_encoder.dim,
            pipe.mm_encoder.dim,
            cfg.multivector_hnsw_m,
        )

        if cfg.reranker_enabled:
            pipe.reranker = VLReranker(cfg.reranker_model_name)
        pipe.rag = RAGGenerator(cfg.llm_model_name, cfg.llm_max_new_tokens)
    else:
        pipe.run()

    if args.save_index and pipe.bm25 is not None:
        save_index(pipe.scenes, pipe.text_vectors, pipe.multivecs, pipe.bm25, args.save_index)

    if pipe.qdrant is None or pipe.text_encoder is None or pipe.mm_encoder is None or pipe.bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    reranker_status = "ON" if pipe.reranker else "OFF"
    total_kf = sum(mv.shape[0] for mv in pipe.multivecs)
    print(f"\n{'=' * 60}")
    print(f"  Video RAG v3 — {len(pipe.scenes)} scenes, {total_kf} keyframe vectors | reranker: {reranker_status}")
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
            hits = search_scenes(
                pipe.qdrant, cfg, pipe.text_encoder, pipe.mm_encoder, pipe.bm25, query, reranker=pipe.reranker, limit=3
            )
            _show_results(hits, n=3)
            if pipe.rag:
                print("Generating answer...\n")
                answer = pipe.rag.answer(query, hits, pipe.scenes)
                print(f"  {answer}\n")
            else:
                ctx = build_rag_context(hits, pipe.scenes)
                print(f"Context ({len(ctx)} chars):\n{ctx[:1000]}\n")
            continue

        hits = search_scenes(
            pipe.qdrant, cfg, pipe.text_encoder, pipe.mm_encoder, pipe.bm25, query, reranker=pipe.reranker, limit=5
        )
        print()
        _show_results(hits)


if __name__ == "__main__":
    main()
