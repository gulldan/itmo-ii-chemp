"""Gradio web demo for Video RAG v4."""

from __future__ import annotations

import argparse
import gc
import os
import sys

import gradio as gr
import torch

from v2.rag import build_rag_context
from v2.reranker import VLReranker
from v4.config import Config
from v4.index import build_index, search_scenes
from v4.persistence import load_index, save_index
from v4.pipeline import Pipeline
from v4.rag import VLLMRAGGenerator

_pipe: Pipeline | None = None
_cfg: Config | None = None
_reranker_enabled: bool = False


def _free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _ensure_search_models() -> None:
    if not _pipe or not _cfg:
        return
    if _pipe.text_encoder is None:
        from v2.embeddings import TextEncoder

        print("Loading text encoder on demand...")
        _pipe.text_encoder = TextEncoder(_cfg.text_model_name)
    if _pipe.mm_encoder is None:
        from v2.embeddings import MultimodalEncoder

        print("Loading multimodal encoder on demand...")
        _pipe.mm_encoder = MultimodalEncoder(_cfg.multimodal_model_name)


def _free_search_models() -> None:
    if not _pipe:
        return
    if _pipe.text_encoder is not None:
        del _pipe.text_encoder
        _pipe.text_encoder = None
    if _pipe.mm_encoder is not None:
        del _pipe.mm_encoder
        _pipe.mm_encoder = None
    _free_gpu()


def _ensure_reranker() -> None:
    if not _pipe or not _cfg or not _cfg.reranker_enabled or _pipe.reranker is not None:
        return
    print("Loading reranker on demand...")
    _pipe.reranker = VLReranker(_cfg.reranker_model_name)


def _ensure_rag() -> None:
    if not _pipe or not _cfg or _pipe.rag is not None:
        return
    if not _cfg.rag_enabled:
        return
    if _cfg.vllm_offload_reranker_for_rag and _pipe.reranker is not None:
        print("Offloading reranker before vLLM RAG...")
        del _pipe.reranker
        _pipe.reranker = None
        _free_gpu()
    if _cfg.vllm_offload_search_models_for_rag:
        print("Offloading search encoders before vLLM RAG...")
        _free_search_models()
    print("Connecting to vLLM RAG backend...")
    _pipe.rag = VLLMRAGGenerator(_cfg)


def _rag_fallback_message(query: str, hits: list[dict], error: str | None = None) -> str:
    if not _pipe or not _cfg:
        return error or "RAG backend is unavailable."

    reason = error
    if reason is None and not _cfg.rag_enabled:
        reason = (
            "RAG backend is disabled in this runtime profile. "
            "V4 expects local vLLM; Kaggle should be used for retrieval/indexing only."
        )
    if reason is None:
        reason = "RAG backend is unavailable."

    ctx = build_rag_context(hits, _pipe.scenes)
    if not ctx:
        return reason
    return f"{reason}\n\nRetrieved context for `{query}`:\n\n{ctx[:2000]}"


def _init_pipeline(args: argparse.Namespace) -> None:
    global _pipe, _cfg, _reranker_enabled

    _cfg = Config()
    if args.video:
        _cfg.video_path = args.video
    if args.subtitles:
        _cfg.subtitle_path = args.subtitles
    if args.no_reranker:
        _cfg.reranker_enabled = False

    _reranker_enabled = _cfg.reranker_enabled
    _pipe = Pipeline(_cfg)

    if args.index and os.path.exists(args.index):
        from qdrant_client import QdrantClient

        scenes, text_vectors, multivecs, bm25 = load_index(args.index)
        _pipe.scenes = scenes
        _pipe.text_vectors = text_vectors
        _pipe.multivecs = multivecs
        _pipe.bm25 = bm25

        print("Building Qdrant index (multivector)...")
        _pipe.qdrant = QdrantClient(":memory:")
        mm_dim = next((mv.shape[1] for mv in multivecs if mv.size), 0)
        build_index(
            _pipe.qdrant,
            _cfg.collection_name,
            scenes,
            text_vectors,
            multivecs,
            bm25,
            text_vectors.shape[1],
            mm_dim,
            _cfg.multivector_hnsw_m,
        )
    else:
        _pipe.run()

    if _cfg.search_preload_on_start:
        _ensure_search_models()

    if args.save_index and _pipe.bm25 is not None:
        save_index(_pipe.scenes, _pipe.text_vectors, _pipe.multivecs, _pipe.bm25, args.save_index)

    if _pipe.qdrant is None or _pipe.bm25 is None:
        print("Pipeline failed to initialize.")
        sys.exit(1)

    total_kf = sum(mv.shape[0] for mv in _pipe.multivecs)
    print(f"\nReady: {len(_pipe.scenes)} scenes, {total_kf} keyframe vectors indexed")


def _do_search(query: str, top_k: int, use_reranker: bool) -> list[dict]:
    if not _pipe or not _cfg or not _pipe.qdrant or not _pipe.bm25:
        return []

    _ensure_search_models()
    if _pipe.text_encoder is None or _pipe.mm_encoder is None:
        return []

    reranker = None
    if use_reranker:
        _ensure_reranker()
        reranker = _pipe.reranker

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
    if not query.strip():
        return [], ""

    hits = _do_search(query, top_k, use_reranker)
    if not hits:
        return [], "Nothing found."

    gallery_items: list[tuple[str, str]] = []
    text_parts: list[str] = []

    for i, h in enumerate(hits):
        rerank = f" rerank={h['rerank_score']:.3f}" if "rerank_score" in h else ""
        nkf = f" kf={h.get('n_keyframes', '?')}"
        label = f"#{i + 1} [{h['start_fmt']}-{h['end_fmt']}] ({h['duration_sec']:.1f}s) score={h['score']:.4f}{rerank}{nkf}"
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
    if not query.strip() or not _pipe:
        return ""

    hits = _do_search(query, min(top_k, 5), use_reranker)
    _ensure_rag()
    if _pipe.rag:
        try:
            return _pipe.rag.answer(query, hits, _pipe.scenes)
        except RuntimeError as exc:
            return _rag_fallback_message(query, hits, str(exc))

    return _rag_fallback_message(query, hits)


def build_app() -> gr.Blocks:
    n_scenes = len(_pipe.scenes) if _pipe else 0
    total_kf = sum(mv.shape[0] for mv in _pipe.multivecs) if _pipe else 0
    rag_backend = "local vLLM" if _cfg and _cfg.rag_enabled else "disabled in this runtime"

    with gr.Blocks(title="Video RAG v4", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            f"# Video RAG v4 — vLLM RAG\n"
            f"Indexed **{n_scenes}** scenes, **{total_kf}** keyframe vectors. "
            f"Hybrid search: e5 + Qwen3-VL-Embedding (MaxSim) + BM25 + RRF. "
            f"RAG backend: **{rag_backend}**."
        )

        with gr.Row():
            query_box = gr.Textbox(label="Query", placeholder="scene description...", scale=4)
            top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K")
            use_reranker = gr.Checkbox(value=_reranker_enabled, label="VL Reranker", interactive=_reranker_enabled)

        search_btn = gr.Button("Search", variant="primary")

        gallery = gr.Gallery(label="Keyframes", columns=5, height=280, object_fit="contain")
        results_md = gr.Markdown(label="Results")

        with gr.Accordion("RAG Answer (local vLLM)", open=False):
            rag_output = gr.Textbox(label="Answer", lines=12, interactive=False)

        search_btn.click(fn=on_search, inputs=[query_box, top_k, use_reranker], outputs=[gallery, results_md])
        query_box.submit(fn=on_search, inputs=[query_box, top_k, use_reranker], outputs=[gallery, results_md])
        search_btn.click(fn=on_rag, inputs=[query_box, top_k, use_reranker], outputs=[rag_output])

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Video RAG v4 — web demo")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument("--subtitles", type=str, default=None, help="Path to SRT/VTT")
    parser.add_argument("--index", type=str, default=None, help="Load pre-built v4 index")
    parser.add_argument("--save-index", type=str, default=None, help="Save index after building")
    parser.add_argument("--no-reranker", action="store_true", help="Disable VL reranker")
    parser.add_argument("--port", type=int, default=7863, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    _init_pipeline(args)
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)  # noqa: S104


if __name__ == "__main__":
    main()
