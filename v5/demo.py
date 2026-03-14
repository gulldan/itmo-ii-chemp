"""Gradio web demo for V5 retrieval pipeline.

Usage:
    uv run python -m v5.demo --index output/index_v5.pkl --video-dir ./dataset/...
    uv run python -m v5.demo --corpus-root ./dataset/...
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import time
from pathlib import Path

import gradio as gr
from loguru import logger

from v5.config import Config
from v5.runtime import Pipeline
from v5.utils import fmt_time

_pipe: Pipeline | None = None
_video_dir: str | None = None
_frame_cache_dir: str = "./output/demo_frames"


def _find_video(video_file: str) -> str | None:
    """Resolve a relative video_file name to an absolute path."""
    if not _video_dir:
        return None
    # Try direct match
    candidate = Path(_video_dir) / video_file
    if candidate.exists():
        return str(candidate)
    # Search recursively
    for path in Path(_video_dir).rglob(Path(video_file).name):
        return str(path)
    return None


def _extract_frame(video_path: str, timestamp_ms: int) -> str | None:
    """Extract a single JPEG frame from a video at the given timestamp."""
    os.makedirs(_frame_cache_dir, exist_ok=True)
    cache_key = hashlib.md5(f"{video_path}:{timestamp_ms}".encode()).hexdigest()  # noqa: S324
    frame_path = os.path.join(_frame_cache_dir, f"{cache_key}.jpg")
    if os.path.exists(frame_path):
        return frame_path

    seconds = timestamp_ms / 1000.0
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{seconds:.3f}",
                "-i",
                video_path,
                "-frames:v",
                "1",
                "-q:v",
                "3",
                frame_path,
            ],
            capture_output=True,
            timeout=15,
            check=False,
        )
        if os.path.exists(frame_path) and os.path.getsize(frame_path) > 0:
            return frame_path
    except Exception:
        logger.warning("ffmpeg frame extraction failed for {}@{}ms", video_path, timestamp_ms)
    return None


def on_search(query: str, top_k: int) -> tuple[list[tuple[str, str]], str]:
    """Gradio callback for search."""
    if not query.strip() or not _pipe:
        return [], ""

    t0 = time.perf_counter()
    hits = _pipe.search(query.strip(), top_k=int(top_k))
    elapsed = time.perf_counter() - t0

    if not hits:
        return [], "Nothing found."

    gallery_items: list[tuple[str, str]] = []
    text_parts: list[str] = []

    for i, hit in enumerate(hits):
        label = f"#{i + 1} [{fmt_time(hit.start_ms)}-{fmt_time(hit.end_ms)}] ({hit.duration_sec:.1f}s) score={hit.score:.4f}"
        text_parts.append(f"**{label}**  `{hit.video_file}`")
        if hit.text:
            text_parts.append(f"> {hit.text[:300]}")
        text_parts.append("")

        # Extract keyframe at midpoint
        video_path = _find_video(hit.video_file)
        if video_path:
            mid_ms = (hit.start_ms + hit.end_ms) // 2
            frame = _extract_frame(video_path, mid_ms)
            if frame:
                gallery_items.append((frame, f"#{i + 1} {fmt_time(hit.start_ms)}-{fmt_time(hit.end_ms)}"))

    text_parts.insert(0, f"**{len(hits)} results in {elapsed:.3f}s**\n")
    return gallery_items, "\n".join(text_parts)


def build_app() -> gr.Blocks:
    """Build the Gradio interface."""
    n_scenes = len(_pipe.scenes) if _pipe else 0
    n_fragments = len(_pipe.fragments) if _pipe else 0

    with gr.Blocks(title="Video RAG v5", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            f"# Video RAG v5\n"
            f"Indexed **{n_scenes}** scenes, **{n_fragments}** fragments. "
            f"Hybrid search: multilingual-e5 + BM25 (word + char trigrams) + RRF."
        )

        with gr.Row():
            query_box = gr.Textbox(label="Query", placeholder="scene description...", scale=4)
            top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K")

        search_btn = gr.Button("Search", variant="primary")

        gallery = gr.Gallery(label="Keyframes", columns=5, height=280, object_fit="contain")
        results_md = gr.Markdown(label="Results")

        search_btn.click(fn=on_search, inputs=[query_box, top_k], outputs=[gallery, results_md])
        query_box.submit(fn=on_search, inputs=[query_box, top_k], outputs=[gallery, results_md])

    return app


def main() -> None:
    """Entry point."""
    global _pipe, _video_dir

    parser = argparse.ArgumentParser(description="Video RAG v5 — web demo")
    parser.add_argument("--index", type=str, default="output/index_v5.pkl", help="Path to V5 pickle index")
    parser.add_argument("--corpus-root", type=str, default=None, help="Corpus directory (if no index)")
    parser.add_argument("--video-dir", type=str, default=None, help="Directory with video files (for keyframe extraction)")
    parser.add_argument("--port", type=int, default=7860, help="Server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    cfg = Config()
    cfg.qdrant_in_memory = True

    if args.index and os.path.exists(args.index):
        logger.info("Loading index from {}", args.index)
        _pipe = Pipeline.from_index(args.index, cfg)
    elif args.corpus_root:
        logger.info("Building index from corpus: {}", args.corpus_root)
        cfg.corpus_root = args.corpus_root
        _pipe = Pipeline(cfg)
        _pipe.run()
    else:
        logger.error("Provide --index or --corpus-root")
        return

    _video_dir = args.video_dir or args.corpus_root or cfg.corpus_root
    if _video_dir:
        logger.info("Video directory for keyframes: {}", _video_dir)
    else:
        logger.warning("No --video-dir specified, keyframe thumbnails will be disabled")

    # Preload text encoder so the first query is fast
    logger.info("Preloading text encoder...")
    t0 = time.perf_counter()
    _pipe.warm_text_encoder()
    logger.info("Text encoder ready in {:.2f}s", time.perf_counter() - t0)

    logger.info("Ready: {} scenes, {} fragments", len(_pipe.scenes), len(_pipe.fragments))
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=args.port, share=args.share, ssr_mode=False)  # noqa: S104


if __name__ == "__main__":
    main()
