"""CLI demo for Video RAG v1.

Usage:
    uv run python -m v1.demo                          # default video
    uv run python -m v1.demo --video path/to/video.mp4
    uv run python -m v1.demo --index output/index.pkl  # skip indexing, load from cache
"""

from __future__ import annotations

import argparse
import os
import sys

from v1.config import Config
from v1.index import search_scenes
from v1.persistence import load_index, save_index
from v1.pipeline import Pipeline
from v1.rag import build_rag_context, build_rag_prompt


def _show_results(hits: list[dict], n: int = 5) -> None:
    """Print search results to stdout."""
    if not hits:
        print("  Nothing found.")
        return
    for i, h in enumerate(hits[:n]):
        print(f"  #{i + 1}  score={h['score']:.4f}  [{h['start_fmt']}-{h['end_fmt']}] ({h['duration_sec']:.1f}s)")
        if h["subtitle_text"]:
            text = h["subtitle_text"][:200]
            print(f"       {text}{'...' if len(h['subtitle_text']) > 200 else ''}")
        print()


def main() -> None:
    """Run the interactive demo."""
    parser = argparse.ArgumentParser(description="Video RAG v1 — interactive search demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT subtitle file")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built index from .pkl")
    parser.add_argument("--save-index", type=str, default=None, help="Save index to .pkl after building")
    args = parser.parse_args()

    cfg = Config()
    if args.video:
        cfg.video_path = args.video
    if args.subtitles:
        cfg.subtitle_path = args.subtitles

    pipe = Pipeline(cfg)

    if args.index and os.path.exists(args.index):
        # Fast path: load pre-built index
        print(f"Loading index from {args.index}...")
        from qdrant_client import QdrantClient

        from v1.embeddings import TextEncoder, VisualEncoder
        from v1.index import build_index

        scenes, text_vectors, visual_vectors, bm25 = load_index(args.index)
        pipe.scenes = scenes
        pipe.text_vectors = text_vectors
        pipe.visual_vectors = visual_vectors
        pipe.bm25 = bm25

        print("Loading models...")
        pipe.text_encoder = TextEncoder(cfg.text_model_name)
        pipe.visual_encoder = VisualEncoder(cfg.visual_model_name)

        print("Building Qdrant index...")
        pipe.qdrant = QdrantClient(":memory:")
        build_index(
            pipe.qdrant,
            cfg.collection_name,
            scenes,
            text_vectors,
            visual_vectors,
            bm25,
            pipe.text_encoder.dim,
            pipe.visual_encoder.dim,
        )
    else:
        # Full pipeline
        pipe.run()

    if args.save_index and pipe.bm25 is not None:
        save_index(pipe.scenes, pipe.text_vectors, pipe.visual_vectors, pipe.bm25, args.save_index)

    if pipe.qdrant is None or pipe.text_encoder is None or pipe.visual_encoder is None or pipe.bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"  Video RAG v1 — {len(pipe.scenes)} scenes indexed")
    print("  Commands: type a query, 'rag <query>', or 'quit'")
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

        # RAG mode
        if query.lower().startswith("rag "):
            query = query[4:].strip()
            if not query:
                print("Usage: rag <your question>")
                continue
            hits = search_scenes(
                pipe.qdrant,
                cfg,
                pipe.text_encoder,
                pipe.visual_encoder,
                pipe.bm25,
                query,
                limit=3,
            )
            ctx = build_rag_context(hits, pipe.scenes)
            prompt = build_rag_prompt(query, ctx)
            print(f"\n--- RAG Prompt ({len(prompt)} chars) ---")
            print(prompt[:2000])
            if len(prompt) > 2000:
                print(f"... ({len(prompt) - 2000} more chars)")
            print("---\n")
            print("(Connect an LLM to generate the answer)\n")
            continue

        # Search mode
        hits = search_scenes(
            pipe.qdrant,
            cfg,
            pipe.text_encoder,
            pipe.visual_encoder,
            pipe.bm25,
            query,
            limit=5,
        )
        print()
        _show_results(hits)


if __name__ == "__main__":
    main()
