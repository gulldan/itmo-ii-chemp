"""Gradio web demo for Video RAG v1.

Usage:
    uv run python -m v1.web
    uv run python -m v1.web --video path/to/video.mp4
    uv run python -m v1.web --index output/index.pkl
"""

from __future__ import annotations

import argparse
import os
import sys

import gradio as gr

from v1.config import Config
from v1.index import search_scenes
from v1.persistence import load_index, save_index
from v1.pipeline import Pipeline
from v1.rag import build_rag_context, build_rag_prompt

# Global pipeline — initialized once at startup
_pipe: Pipeline | None = None
_cfg: Config | None = None


def _init_pipeline(args: argparse.Namespace) -> None:
    """Build or load the pipeline into global state."""
    global _pipe, _cfg

    _cfg = Config()
    if args.video:
        _cfg.video_path = args.video
    if args.subtitles:
        _cfg.subtitle_path = args.subtitles

    _pipe = Pipeline(_cfg)

    if args.index and os.path.exists(args.index):
        from qdrant_client import QdrantClient

        from v1.embeddings import TextEncoder, VisualEncoder
        from v1.index import build_index

        scenes, text_vectors, visual_vectors, bm25 = load_index(args.index)
        _pipe.scenes = scenes
        _pipe.text_vectors = text_vectors
        _pipe.visual_vectors = visual_vectors
        _pipe.bm25 = bm25

        print("Loading models...")
        _pipe.text_encoder = TextEncoder(_cfg.text_model_name)
        _pipe.visual_encoder = VisualEncoder(_cfg.visual_model_name)

        print("Building Qdrant index...")
        _pipe.qdrant = QdrantClient(":memory:")
        build_index(
            _pipe.qdrant,
            _cfg.collection_name,
            scenes,
            text_vectors,
            visual_vectors,
            bm25,
            _pipe.text_encoder.dim,
            _pipe.visual_encoder.dim,
        )
    else:
        _pipe.run()

    if args.save_index and _pipe.bm25 is not None:
        save_index(_pipe.scenes, _pipe.text_vectors, _pipe.visual_vectors, _pipe.bm25, args.save_index)

    if _pipe.qdrant is None or _pipe.text_encoder is None or _pipe.visual_encoder is None or _pipe.bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    print(f"\nReady: {len(_pipe.scenes)} scenes indexed")


def _do_search(query: str, top_k: int, mode: str) -> list:
    """Run search and return gallery items + text results."""
    if not _pipe or not _cfg or not _pipe.qdrant or not _pipe.text_encoder or not _pipe.visual_encoder or not _pipe.bm25:
        return []

    hits = search_scenes(
        _pipe.qdrant,
        _cfg,
        _pipe.text_encoder,
        _pipe.visual_encoder,
        _pipe.bm25,
        query,
        limit=top_k,
        use_visual="visual" in mode.lower() or mode == "Hybrid",
        use_sparse="bm25" in mode.lower() or mode == "Hybrid",
    )
    return hits


def on_search(query: str, top_k: int, mode: str) -> tuple[list[tuple[str, str]], str]:
    """Gradio callback for search."""
    if not query.strip():
        return [], ""

    hits = _do_search(query, top_k, mode)
    if not hits:
        return [], "Nothing found."

    gallery_items: list[tuple[str, str]] = []
    text_parts: list[str] = []

    for i, h in enumerate(hits):
        label = f"#{i + 1} [{h['start_fmt']}-{h['end_fmt']}] ({h['duration_sec']:.1f}s) score={h['score']:.4f}"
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


def on_rag(query: str) -> str:
    """Gradio callback for RAG prompt."""
    if not query.strip() or not _pipe:
        return ""

    hits = _do_search(query, 3, "Hybrid")
    ctx = build_rag_context(hits, _pipe.scenes)
    return build_rag_prompt(query, ctx)


def build_app() -> gr.Blocks:
    """Build the Gradio interface."""
    n_scenes = len(_pipe.scenes) if _pipe else 0

    with gr.Blocks(title="Video RAG v1", theme=gr.themes.Soft()) as app:
        gr.Markdown(f"# Video RAG v1\nIndexed **{n_scenes}** scenes. Hybrid search: e5 + SigLIP2 + BM25 → RRF.")

        with gr.Row():
            query_box = gr.Textbox(label="Query", placeholder="scene with sunset ...", scale=4)
            top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K")
            mode = gr.Radio(["Hybrid", "Text only", "Visual + Text", "BM25 + Text"], value="Hybrid", label="Mode")

        search_btn = gr.Button("Search", variant="primary")

        with gr.Row():
            gallery = gr.Gallery(label="Keyframes", columns=5, height=280, object_fit="contain")
        results_md = gr.Markdown(label="Results")

        with gr.Accordion("RAG Prompt", open=False):
            rag_btn = gr.Button("Generate RAG prompt")
            rag_output = gr.Textbox(label="Prompt for LLM", lines=12, interactive=False)

        search_btn.click(fn=on_search, inputs=[query_box, top_k, mode], outputs=[gallery, results_md])
        query_box.submit(fn=on_search, inputs=[query_box, top_k, mode], outputs=[gallery, results_md])
        rag_btn.click(fn=on_rag, inputs=[query_box], outputs=[rag_output])

    return app


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Video RAG v1 — web demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT subtitle file")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built index from .pkl")
    parser.add_argument("--save-index", type=str, default=None, help="Save index to .pkl after building")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    _init_pipeline(args)
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)  # noqa: S104


if __name__ == "__main__":
    main()
