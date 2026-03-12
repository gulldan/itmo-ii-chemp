"""Gradio web demo for Video RAG v2.

Usage:
    uv run python -m v2.web
    uv run python -m v2.web --video path/to/video.mp4
    uv run python -m v2.web --index output/index_v2.pkl
"""

from __future__ import annotations

import argparse
import os
import sys

import gradio as gr

from v2.config import Config
from v2.index import search_scenes
from v2.persistence import load_index, save_index
from v2.pipeline import Pipeline
from v2.rag import build_rag_context

_pipe: Pipeline | None = None
_cfg: Config | None = None


def _init_pipeline(args: argparse.Namespace) -> None:
    """Build or load the v2 pipeline."""
    global _pipe, _cfg

    _cfg = Config()
    if args.video:
        _cfg.video_path = args.video
    if args.subtitles:
        _cfg.subtitle_path = args.subtitles
    if args.no_reranker:
        _cfg.reranker_enabled = False

    _pipe = Pipeline(_cfg)

    if args.index and os.path.exists(args.index):
        from qdrant_client import QdrantClient

        from v2.embeddings import MultimodalEncoder, TextEncoder
        from v2.index import build_index
        from v2.rag import RAGGenerator
        from v2.reranker import VLReranker

        scenes, text_vectors, mm_vectors, bm25 = load_index(args.index)
        _pipe.scenes = scenes
        _pipe.text_vectors = text_vectors
        _pipe.mm_vectors = mm_vectors
        _pipe.bm25 = bm25

        print("Loading models...")
        _pipe.text_encoder = TextEncoder(_cfg.text_model_name)
        _pipe.mm_encoder = MultimodalEncoder(_cfg.multimodal_model_name)

        print("Building Qdrant index...")
        _pipe.qdrant = QdrantClient(":memory:")
        build_index(
            _pipe.qdrant,
            _cfg.collection_name,
            scenes,
            text_vectors,
            mm_vectors,
            bm25,
            _pipe.text_encoder.dim,
            _pipe.mm_encoder.dim,
        )

        if _cfg.reranker_enabled:
            _pipe.reranker = VLReranker(_cfg.reranker_model_name)
        _pipe.rag = RAGGenerator(_cfg.llm_model_name, _cfg.llm_max_new_tokens)
    else:
        _pipe.run()

    if args.save_index and _pipe.bm25 is not None:
        save_index(_pipe.scenes, _pipe.text_vectors, _pipe.mm_vectors, _pipe.bm25, args.save_index)

    if _pipe.qdrant is None or _pipe.text_encoder is None or _pipe.mm_encoder is None or _pipe.bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    print(f"\nReady: {len(_pipe.scenes)} scenes indexed")


def _do_search(query: str, top_k: int, use_reranker: bool) -> list[dict]:
    """Run hybrid search with optional reranking."""
    if not _pipe or not _cfg or not _pipe.qdrant or not _pipe.text_encoder or not _pipe.mm_encoder or not _pipe.bm25:
        return []

    reranker = _pipe.reranker if use_reranker else None
    return search_scenes(
        _pipe.qdrant,
        _cfg,
        _pipe.text_encoder,
        _pipe.mm_encoder,
        _pipe.bm25,
        query,
        reranker=reranker,
        limit=top_k,
    )


def on_search(query: str, top_k: int, use_reranker: bool) -> tuple[list[tuple[str, str]], str]:
    """Gradio callback for search."""
    if not query.strip():
        return [], ""

    hits = _do_search(query, top_k, use_reranker)
    if not hits:
        return [], "Nothing found."

    gallery_items: list[tuple[str, str]] = []
    text_parts: list[str] = []

    for i, h in enumerate(hits):
        rerank = f" rerank={h['rerank_score']:.3f}" if "rerank_score" in h else ""
        label = f"#{i + 1} [{h['start_fmt']}-{h['end_fmt']}] ({h['duration_sec']:.1f}s) score={h['score']:.4f}{rerank}"
        text_parts.append(f"**{label}**")
        if h["subtitle_text"]:
            text_parts.append(f"> {h['subtitle_text'][:300]}")
        text_parts.append("")

        kf = h.get("keyframe_paths", [])
        if kf:
            mid = kf[len(kf) // 2]
            if os.path.exists(mid):
                gallery_items.append((mid, f"#{i + 1} {h['start_fmt']}-{h['end_fmt']}"))

    return gallery_items, "\n".join(text_parts)


def on_rag(query: str, top_k: int, use_reranker: bool) -> str:
    """Gradio callback for RAG answer."""
    if not query.strip() or not _pipe:
        return ""

    hits = _do_search(query, min(top_k, 5), use_reranker)

    if _pipe.rag:
        return _pipe.rag.answer(query, hits, _pipe.scenes)

    ctx = build_rag_context(hits, _pipe.scenes)
    return f"(LLM not loaded)\n\nContext:\n{ctx[:2000]}"


def build_app() -> gr.Blocks:
    """Build the Gradio interface."""
    n_scenes = len(_pipe.scenes) if _pipe else 0
    has_reranker = _pipe.reranker is not None if _pipe else False
    has_rag = _pipe.rag is not None if _pipe else False

    with gr.Blocks(title="Video RAG v2") as app:
        gr.Markdown(
            f"# Video RAG v2\n"
            f"**{n_scenes}** scenes | e5 + Qwen3-VL-Embedding + BM25 -> RRF"
            f"{' -> VL Reranker' if has_reranker else ''}"
            f"{' | RAG LLM' if has_rag else ''}"
        )

        with gr.Row():
            query_box = gr.Textbox(label="Query", placeholder="scene description...", scale=4)
            top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K")
            use_reranker = gr.Checkbox(value=has_reranker, label="VL Reranker", interactive=has_reranker)

        with gr.Row():
            search_btn = gr.Button("Search", variant="primary")
            rag_btn = gr.Button("RAG Answer", variant="secondary")

        gallery = gr.Gallery(label="Keyframes", columns=5, height=280, object_fit="contain")
        results_md = gr.Markdown(label="Results")

        with gr.Accordion("RAG Answer", open=False):
            rag_output = gr.Textbox(label="Answer", lines=10, interactive=False)

        search_btn.click(fn=on_search, inputs=[query_box, top_k, use_reranker], outputs=[gallery, results_md])
        query_box.submit(fn=on_search, inputs=[query_box, top_k, use_reranker], outputs=[gallery, results_md])
        rag_btn.click(fn=on_rag, inputs=[query_box, top_k, use_reranker], outputs=[rag_output])

    return app


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Video RAG v2 — web demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built v2 index")
    parser.add_argument("--save-index", type=str, default=None, help="Save index after building")
    parser.add_argument("--no-reranker", action="store_true", help="Disable VL reranker")
    parser.add_argument("--port", type=int, default=7861, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    _init_pipeline(args)
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)  # noqa: S104


if __name__ == "__main__":
    main()
