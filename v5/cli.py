"""CLI entrypoint for the V5 baseline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from loguru import logger
from tqdm.auto import tqdm

from v5.config import Config
from v5.contracts import load_ground_truth, load_queries
from v5.metrics import evaluate_predictions
from v5.runtime import Pipeline
from v5.submission import build_submission_rows, write_submission_csv
from v5.utils import fmt_time
from v5.validation import format_report, run_validation, save_errors_csv, save_report_json


def _build_or_load_pipeline(args: argparse.Namespace) -> Pipeline:
    """Create a pipeline from CLI flags or restore it from a saved index."""
    cfg = Config()
    cfg.manifest_path = args.manifest
    cfg.corpus_root = args.corpus_root
    cfg.prepared_transcripts_path = getattr(args, "prepared_transcripts", None)
    cfg.enable_asr_fallback = getattr(args, "enable_asr_fallback", False)
    cfg.transcript_strategy = getattr(args, "transcript_strategy", cfg.transcript_strategy)
    cfg.fragment_generation_strategy = getattr(
        args,
        "fragment_generation_strategy",
        cfg.fragment_generation_strategy,
    )
    cfg.fragment_window_sec = getattr(args, "fragment_window_sec", cfg.fragment_window_sec)
    cfg.fragment_stride_sec = getattr(args, "fragment_stride_sec", cfg.fragment_stride_sec)
    cfg.fragment_multi_windows_sec = tuple(getattr(args, "fragment_windows", cfg.fragment_multi_windows_sec))
    cfg.asr_selection_strategy = getattr(args, "asr_selection_strategy", cfg.asr_selection_strategy)
    cfg.default_asr_backend = getattr(args, "default_asr_backend", cfg.default_asr_backend)
    cfg.retrieval_backend = getattr(args, "retrieval_backend", cfg.retrieval_backend)
    cfg.dense_search_strategy = getattr(args, "dense_search_strategy", cfg.dense_search_strategy)
    cfg.transcript_cache_dir = getattr(args, "transcript_cache_dir", cfg.transcript_cache_dir)
    cfg.qdrant_in_memory = getattr(args, "in_memory", False)
    cfg.qdrant_upsert_batch_size = getattr(args, "qdrant_upsert_batch_size", cfg.qdrant_upsert_batch_size)
    cfg.candidate_limit = getattr(args, "candidate_limit", cfg.candidate_limit)
    cfg.query_variant_limit = getattr(args, "query_variant_limit", cfg.query_variant_limit)
    cfg.scene_candidate_limit = getattr(args, "scene_candidate_limit", cfg.scene_candidate_limit)
    cfg.scene_fragment_limit = getattr(args, "scene_fragment_limit", cfg.scene_fragment_limit)
    cfg.candidate_hits_per_video = getattr(args, "candidate_hits_per_video", cfg.candidate_hits_per_video)
    cfg.max_hits_per_video = getattr(args, "max_hits_per_video", cfg.max_hits_per_video)
    cfg.dedupe_iou_threshold = getattr(args, "dedupe_iou_threshold", cfg.dedupe_iou_threshold)
    cfg.dedupe_containment_threshold = getattr(
        args,
        "dedupe_containment_threshold",
        cfg.dedupe_containment_threshold,
    )
    cfg.dedupe_midpoint_sec = getattr(args, "dedupe_midpoint_sec", cfg.dedupe_midpoint_sec)
    cfg.text_model_local_files_only = not getattr(args, "allow-model-download", False)
    cfg.text_model_trust_remote_code = getattr(args, "trust_remote_code", False)
    cfg.text_query_prompt_name = getattr(args, "text_query_prompt_name", cfg.text_query_prompt_name)
    cfg.text_encoder_backend = getattr(args, "text_encoder_backend", cfg.text_encoder_backend)
    cfg.text_batch_size = getattr(args, "text_batch_size", cfg.text_batch_size)
    cfg.text_max_seq_length = getattr(args, "text_max_seq_length", cfg.text_max_seq_length)
    cfg.text_device = getattr(args, "text_device", cfg.text_device)
    cfg.vllm_gpu_memory_utilization = getattr(
        args,
        "vllm_gpu_memory_utilization",
        cfg.vllm_gpu_memory_utilization,
    )
    cfg.vllm_tensor_parallel_size = getattr(args, "vllm_tensor_parallel_size", cfg.vllm_tensor_parallel_size)
    cfg.vllm_cpu_offload_gb = getattr(args, "vllm_cpu_offload_gb", cfg.vllm_cpu_offload_gb)
    cfg.vllm_kv_cache_memory_bytes = getattr(args, "vllm_kv_cache_memory_bytes", cfg.vllm_kv_cache_memory_bytes)
    visual_branch = getattr(args, "visual_branch", None)
    if visual_branch is not None:
        cfg.visual_branch_enabled = visual_branch
    cfg.visual_frame_cache_dir = getattr(args, "visual_frame_cache_dir", cfg.visual_frame_cache_dir)
    cfg.visual_frame_jpeg_quality = getattr(args, "visual_frame_jpeg_quality", cfg.visual_frame_jpeg_quality)
    cfg.visual_candidate_limit = getattr(args, "visual_candidate_limit", cfg.visual_candidate_limit)
    cfg.visual_secondary_weight = getattr(args, "visual_secondary_weight", cfg.visual_secondary_weight)
    cfg.visual_secondary_fill_budget = getattr(args, "visual_secondary_fill_budget", cfg.visual_secondary_fill_budget)
    memory_retriever = getattr(args, "memory_retriever", None)
    if memory_retriever is not None:
        cfg.memory_retriever_enabled = memory_retriever
    topic_prior = getattr(args, "topic_prior", None)
    if topic_prior is not None:
        cfg.topic_prior_enabled = topic_prior
    ocr_lexical = getattr(args, "ocr_lexical", None)
    if ocr_lexical is not None:
        cfg.ocr_lexical_enabled = ocr_lexical
    query_bridge = getattr(args, "query_bridge", None)
    if query_bridge is not None:
        cfg.query_bridge_enabled = query_bridge
    bucket_aware_weighting = getattr(args, "bucket_aware_weighting", None)
    if bucket_aware_weighting is not None:
        cfg.bucket_aware_weighting_enabled = bucket_aware_weighting
    segment_rerank = getattr(args, "segment_rerank", None)
    if segment_rerank is not None:
        cfg.segment_rerank_enabled = segment_rerank
    learned_fusion = getattr(args, "learned_fusion", None)
    if learned_fusion is not None:
        cfg.learned_fusion_enabled = learned_fusion
    cfg.memory_ground_truth_path = getattr(args, "memory_ground_truth", cfg.memory_ground_truth_path)
    cfg.learned_fusion_ground_truth_path = getattr(
        args,
        "learned_fusion_ground_truth",
        cfg.learned_fusion_ground_truth_path,
    )
    cfg.ocr_results_path = getattr(args, "ocr_results", cfg.ocr_results_path)
    cfg.show_progress = not getattr(args, "no_progress", False)
    cfg.trace_search_logging = getattr(args, "trace_search", cfg.trace_search_logging)
    cfg.gigaam_model_dir = getattr(args, "gigaam_model_dir", cfg.gigaam_model_dir)
    cfg.parakeet_model_dir = getattr(args, "parakeet_model_dir", cfg.parakeet_model_dir)
    fragment_lexical_hybrid = getattr(args, "fragment_lexical_hybrid", None)
    if fragment_lexical_hybrid is not None:
        cfg.fragment_lexical_hybrid_enabled = fragment_lexical_hybrid
    scene_lexical_hybrid = getattr(args, "scene_lexical_hybrid", None)
    if scene_lexical_hybrid is not None:
        cfg.scene_lexical_hybrid_enabled = scene_lexical_hybrid
    secondary_rerank = getattr(args, "secondary_rerank", None)
    if secondary_rerank is not None:
        cfg.secondary_rerank_enabled = secondary_rerank
    cross_encoder_rerank = getattr(args, "cross_encoder_rerank", None)
    if cross_encoder_rerank is not None:
        cfg.cross_encoder_rerank_enabled = cross_encoder_rerank
    local_refinement = getattr(args, "local_refinement", None)
    if local_refinement is not None:
        cfg.local_refinement_enabled = local_refinement
    if getattr(args, "text_model_name", None):
        cfg.text_model_name = args.text_model_name
    if getattr(args, "cross_encoder_rerank_model_name", None):
        cfg.cross_encoder_rerank_model_name = args.cross_encoder_rerank_model_name
    if getattr(args, "cross_encoder_rerank_limit", None):
        cfg.cross_encoder_rerank_limit = args.cross_encoder_rerank_limit
    if getattr(args, "cross_encoder_rerank_batch_size", None):
        cfg.cross_encoder_rerank_batch_size = args.cross_encoder_rerank_batch_size
    if getattr(args, "cross_encoder_rerank_max_length", None):
        cfg.cross_encoder_rerank_max_length = args.cross_encoder_rerank_max_length
    if getattr(args, "cross_encoder_rerank_weight", None):
        cfg.cross_encoder_rerank_weight = args.cross_encoder_rerank_weight
    if getattr(args, "cross_encoder_rerank_instruction", None):
        cfg.cross_encoder_rerank_instruction = args.cross_encoder_rerank_instruction
    if getattr(args, "learned_fusion_limit", None):
        cfg.learned_fusion_limit = args.learned_fusion_limit
    if getattr(args, "learned_fusion_training_limit", None):
        cfg.learned_fusion_training_limit = args.learned_fusion_training_limit
    if getattr(args, "learned_fusion_weight", None):
        cfg.learned_fusion_weight = args.learned_fusion_weight
    if getattr(args, "qdrant_path", None):
        cfg.qdrant_path = args.qdrant_path

    index_path = getattr(args, "index", None)
    if index_path and Path(index_path).exists():
        logger.info("loading existing index from {}", index_path)
        return Pipeline.from_index(index_path, cfg)

    logger.info("building new index (strategy={}, asr_backend={})", cfg.transcript_strategy, cfg.default_asr_backend)
    pipe = Pipeline(cfg)
    pipe.run()
    if index_path:
        pipe.save_index(index_path)
    return pipe


def _cmd_index(args: argparse.Namespace) -> None:
    """Handle the ``index`` subcommand."""
    _build_or_load_pipeline(args)


def _cmd_search(args: argparse.Namespace) -> None:
    """Handle the ``search`` subcommand."""
    pipe = _build_or_load_pipeline(args)
    logger.info("searching: query={!r}, top_k={}", args.query, args.top_k)
    t0 = time.perf_counter()
    hits = pipe.search(
        args.query,
        top_k=args.top_k,
        use_secondary_rerank=getattr(args, "secondary_rerank", None),
        use_cross_encoder_rerank=getattr(args, "cross_encoder_rerank", None),
        use_learned_fusion=getattr(args, "learned_fusion", None),
    )
    logger.info("search done: {:.4f}s, {} hits", time.perf_counter() - t0, len(hits))
    for rank, hit in enumerate(hits, start=1):
        print(f"#{rank} {hit.video_file} [{fmt_time(hit.start_ms)}-{fmt_time(hit.end_ms)}] score={hit.score:.4f}")
        if hit.text:
            print(f"    {hit.text[:240]}")


def _cmd_submit(args: argparse.Namespace) -> None:
    """Handle the ``submit`` subcommand."""
    pipe = _build_or_load_pipeline(args)
    queries = load_queries(args.queries)
    pipe.warm_text_encoder()
    logger.info("submit: {} queries, top_k={}", len(queries), args.top_k)
    t0 = time.perf_counter()
    rows = build_submission_rows(
        queries,
        lambda query, top_k: pipe.search(
            query,
            top_k=top_k,
            use_secondary_rerank=getattr(args, "secondary_rerank", None),
            use_cross_encoder_rerank=getattr(args, "cross_encoder_rerank", None),
            use_learned_fusion=getattr(args, "learned_fusion", None),
        ),
        top_k=args.top_k,
        time_unit=args.time_unit,
        id_column=args.id_column,
        show_progress=pipe.cfg.show_progress,
    )
    write_submission_csv(rows, args.output, id_column=args.id_column)
    logger.info("submit done: {:.2f}s, {} rows -> {}", time.perf_counter() - t0, len(rows), args.output)
    print(f"Wrote {len(rows)} rows -> {args.output}")


def _cmd_eval(args: argparse.Namespace) -> None:
    """Handle the ``eval`` subcommand."""
    pipe = _build_or_load_pipeline(args)
    ground_truth = load_ground_truth(args.ground_truth)
    pipe.warm_text_encoder()
    logger.info("eval: {} ground-truth entries, top_k={}", len(ground_truth), args.top_k)
    t0 = time.perf_counter()
    predictions = {
        judgement.entry_id: pipe.search(
            judgement.query,
            top_k=args.top_k,
            use_secondary_rerank=getattr(args, "secondary_rerank", None),
            use_cross_encoder_rerank=getattr(args, "cross_encoder_rerank", None),
            use_learned_fusion=getattr(args, "learned_fusion", None),
        )
        for judgement in tqdm(
            ground_truth,
            desc="eval queries",
            unit="query",
            disable=not pipe.cfg.show_progress,
        )
    }
    logger.info("eval retrieval done: {:.2f}s", time.perf_counter() - t0)
    metrics = evaluate_predictions(ground_truth, predictions)
    logger.info("eval metrics: {}", json.dumps(metrics, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def _cmd_validate(args: argparse.Namespace) -> None:
    """Handle the ``validate`` subcommand."""
    pipe = _build_or_load_pipeline(args)
    pipe.warm_text_encoder()

    use_rerank = getattr(args, "secondary_rerank", None)

    def search_fn(query: str, top_k: int) -> list:
        return pipe.search(
            query,
            top_k=top_k,
            use_secondary_rerank=use_rerank,
            use_cross_encoder_rerank=getattr(args, "cross_encoder_rerank", None),
            use_learned_fusion=getattr(args, "learned_fusion", None),
        )

    known_lb = args.leaderboard_score
    t0 = time.perf_counter()
    report = run_validation(
        search_fn,
        args.ground_truth,
        n_folds=args.n_folds,
        val_ratio=args.val_ratio,
        top_k=args.top_k,
        seed=args.seed,
        known_leaderboard_score=known_lb,
        show_progress=pipe.cfg.show_progress,
        query_modes=tuple(args.validation_query_modes),
        indexed_fragments=pipe.fragments,
    )
    logger.info("validate done: {:.2f}s", time.perf_counter() - t0)

    print(format_report(report))

    if args.output_json:
        save_report_json(report, args.output_json)
        print(f"\nJSON report -> {args.output_json}")

    if args.output_errors:
        save_errors_csv(report.errors, args.output_errors)
        print(f"Error CSV   -> {args.output_errors}")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level V5 CLI parser."""
    parser = argparse.ArgumentParser(description="V5 hackathon retrieval pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_arguments(
        subparser: argparse.ArgumentParser,
        *,
        allow_query: bool = False,
        allow_output: bool = False,
    ) -> None:
        """Attach the shared baseline flags to one CLI subcommand."""
        defaults = Config()
        subparser.add_argument("--manifest", type=str, default=None, help="CSV/JSON/JSONL corpus manifest")
        subparser.add_argument("--corpus-root", type=str, default=None, help="Directory with videos and transcripts")
        subparser.add_argument(
            "--prepared-transcripts",
            type=str,
            default=None,
            help="Optional transcript bundle override, e.g. dataset/audio_text_segments.parquet",
        )
        subparser.add_argument("--index", type=str, default=None, help="Load/save V5 pickle index")
        subparser.add_argument("--qdrant-path", type=str, default=None, help="Directory for local Qdrant collection")
        subparser.add_argument("--in-memory", action="store_true", help="Keep Qdrant purely in memory")
        subparser.add_argument(
            "--qdrant-upsert-batch-size",
            type=int,
            default=1024,
            help="Fragments per Qdrant upsert batch during indexing",
        )
        subparser.add_argument(
            "--transcript-strategy",
            choices=("prefer_asr", "manifest", "asr_only"),
            default=defaults.transcript_strategy,
            help="Which transcripts to use during preprocessing",
        )
        subparser.add_argument(
            "--fragment-generation-strategy",
            choices=("fixed_windows", "multi_scale_windows", "legacy_spans"),
            default=defaults.fragment_generation_strategy,
            help="How transcript entries are converted into retrieval fragments",
        )
        subparser.add_argument(
            "--fragment-window-sec",
            type=float,
            default=defaults.fragment_window_sec,
            help="Base fragment window size in seconds",
        )
        subparser.add_argument(
            "--fragment-windows",
            type=lambda value: tuple(float(item.strip()) for item in value.split(",") if item.strip()),
            default=defaults.fragment_multi_windows_sec,
            help="Comma-separated multi-scale fragment windows in seconds",
        )
        subparser.add_argument(
            "--fragment-stride-sec",
            type=float,
            default=defaults.fragment_stride_sec,
            help="Fragment window stride in seconds",
        )
        subparser.add_argument(
            "--retrieval-backend",
            choices=("dense_flat", "qdrant_hybrid"),
            default=defaults.retrieval_backend,
            help="Query-time retrieval backend",
        )
        subparser.add_argument(
            "--dense-search-strategy",
            choices=("fragment_only", "scene_then_fragment"),
            default=defaults.dense_search_strategy,
            help="Dense retrieval strategy for the in-memory backend",
        )
        subparser.add_argument(
            "--asr-selection-strategy",
            choices=("by_language_hint", "default_backend"),
            default=defaults.asr_selection_strategy,
            help="How to choose the ASR backend when ASR is used",
        )
        subparser.add_argument(
            "--default-asr-backend",
            choices=("gigaam_v3", "parakeet_tdt_0_6b_v2"),
            default=defaults.default_asr_backend,
            help="Fallback ASR backend when no language hint is available",
        )
        subparser.add_argument(
            "--transcript-cache-dir",
            type=str,
            default=defaults.transcript_cache_dir,
            help="Directory for cached ASR transcripts",
        )
        subparser.add_argument(
            "--gigaam-model-dir",
            type=str,
            default=defaults.gigaam_model_dir,
            help="Directory for the GigaAM model",
        )
        subparser.add_argument(
            "--parakeet-model-dir",
            type=str,
            default=defaults.parakeet_model_dir,
            help="Directory for the Parakeet TDT 0.6B v2 model",
        )
        subparser.add_argument(
            "--enable-asr-fallback",
            action="store_true",
            help="Run ASR only for assets without transcripts",
        )
        subparser.add_argument(
            "--secondary-rerank",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable the lightweight final rerank",
        )
        subparser.add_argument(
            "--cross-encoder-rerank",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable Qwen3 pairwise reranking on the prefiltered candidate pool",
        )
        subparser.add_argument(
            "--fragment-lexical-hybrid",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable BM25 fusion for fragment retrieval",
        )
        subparser.add_argument(
            "--scene-lexical-hybrid",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable BM25 fusion for scene retrieval",
        )
        subparser.add_argument(
            "--local-refinement",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable transcript-boundary refinement for top dense hits",
        )
        subparser.add_argument(
            "--memory-retriever",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable the train-QA memory retrieval branch",
        )
        subparser.add_argument(
            "--topic-prior",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable the soft topic prior derived from the memory branch",
        )
        subparser.add_argument(
            "--query-bridge",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable memory-derived RU->EN and answer bridge query expansion",
        )
        subparser.add_argument(
            "--bucket-aware-weighting",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable topic-bucket-specific weighting for memory/OCR/topic priors",
        )
        subparser.add_argument(
            "--ocr-lexical",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable OCR-only lexical fragment retrieval",
        )
        subparser.add_argument(
            "--segment-rerank",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable transcript-segment-aware reranking before final top-k selection",
        )
        subparser.add_argument(
            "--learned-fusion",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable the lightweight learned evidence fusion layer",
        )
        subparser.add_argument(
            "--memory-ground-truth",
            type=str,
            default=defaults.memory_ground_truth_path,
            help="Optional train QA file for the memory retriever; defaults to corpus_root/train/train_qa.csv",
        )
        subparser.add_argument(
            "--learned-fusion-ground-truth",
            type=str,
            default=defaults.learned_fusion_ground_truth_path,
            help="Optional train QA file for fitting learned fusion; defaults to the memory/train QA path",
        )
        subparser.add_argument(
            "--ocr-results",
            type=str,
            default=defaults.ocr_results_path,
            help="Optional OCR parquet for the OCR lexical branch; defaults to dataset/ocr_results.parquet when present",
        )
        subparser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
        subparser.add_argument(
            "--trace-search",
            action="store_true",
            help="Enable detailed per-query search timings for debugging",
        )
        subparser.add_argument(
            "--allow-model-download",
            action="store_true",
            help="Allow downloading the dense encoder if it is missing from the local cache",
        )
        subparser.add_argument(
            "--trust-remote-code",
            action="store_true",
            help="Allow sentence-transformers to load remote model code when required by the embedding model",
        )
        subparser.add_argument(
            "--candidate-limit",
            type=int,
            default=defaults.candidate_limit,
            help="Candidate pool size for retrieval",
        )
        subparser.add_argument(
            "--query-variant-limit",
            type=int,
            default=defaults.query_variant_limit,
            help="Max normalized query variants",
        )
        subparser.add_argument(
            "--scene-candidate-limit",
            type=int,
            default=defaults.scene_candidate_limit,
            help="Scene candidates kept for video-first search",
        )
        subparser.add_argument(
            "--scene-fragment-limit",
            type=int,
            default=defaults.scene_fragment_limit,
            help="Fragment candidates kept per scene",
        )
        subparser.add_argument(
            "--candidate-hits-per-video",
            type=int,
            default=defaults.candidate_hits_per_video,
            help="Max candidates kept per video before the final rerank",
        )
        subparser.add_argument(
            "--max-hits-per-video",
            type=int,
            default=defaults.max_hits_per_video,
            help="Max final results returned from the same video",
        )
        subparser.add_argument(
            "--dedupe-iou-threshold",
            type=float,
            default=defaults.dedupe_iou_threshold,
            help="IoU threshold for overlap suppression inside one video",
        )
        subparser.add_argument(
            "--dedupe-containment-threshold",
            type=float,
            default=defaults.dedupe_containment_threshold,
            help="Containment threshold for nested-window suppression",
        )
        subparser.add_argument(
            "--dedupe-midpoint-sec",
            type=float,
            default=defaults.dedupe_midpoint_sec,
            help="Midpoint distance threshold for near-identical windows",
        )
        subparser.add_argument(
            "--text-model-name",
            type=str,
            default=None,
            help="Override text embedding model, e.g. intfloat/multilingual-e5-small",
        )
        subparser.add_argument(
            "--text-query-prompt-name",
            type=str,
            default=None,
            help="Optional sentence-transformers prompt name for queries, e.g. query for Qwen embeddings",
        )
        subparser.add_argument(
            "--text-encoder-backend",
            choices=("sentence_transformers", "vllm", "vllm_multimodal"),
            default=defaults.text_encoder_backend,
            help=(
                "Dense embedding runtime backend. Use vllm for larger text checkpoints such as "
                "Qwen3-Embedding-8B, or vllm_multimodal for Qwen3-VL-Embedding models."
            ),
        )
        subparser.add_argument(
            "--text-batch-size",
            type=int,
            default=defaults.text_batch_size,
            help="Dense encoder corpus batch size; reduce this for larger embedding models like Qwen",
        )
        subparser.add_argument(
            "--text-max-seq-length",
            type=int,
            default=defaults.text_max_seq_length,
            help="Optional truncation limit for dense encoding; useful for long-context models like Qwen",
        )
        subparser.add_argument(
            "--text-device",
            choices=("auto", "cuda", "cpu"),
            default="auto",
            help="Dense encoder device. Use cuda to fail fast if GPU is unavailable",
        )
        subparser.add_argument(
            "--vllm-gpu-memory-utilization",
            type=float,
            default=defaults.vllm_gpu_memory_utilization,
            help="GPU memory fraction reserved by vLLM when a vllm-based text backend is used",
        )
        subparser.add_argument(
            "--vllm-tensor-parallel-size",
            type=int,
            default=defaults.vllm_tensor_parallel_size,
            help="Tensor parallel degree for the vLLM embedding backend",
        )
        subparser.add_argument(
            "--vllm-cpu-offload-gb",
            type=float,
            default=defaults.vllm_cpu_offload_gb,
            help="CPU offload budget for vLLM weights; useful when large models barely fit on the active GPU",
        )
        subparser.add_argument(
            "--vllm-kv-cache-memory-bytes",
            type=int,
            default=defaults.vllm_kv_cache_memory_bytes,
            help="Optional explicit KV/encoder cache budget for vLLM; overrides automatic cache sizing",
        )
        subparser.add_argument(
            "--visual-branch",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Enable or disable the midpoint-keyframe visual retrieval branch",
        )
        subparser.add_argument(
            "--visual-frame-cache-dir",
            type=str,
            default=defaults.visual_frame_cache_dir,
            help="Shared directory used to cache midpoint keyframes across VL runs",
        )
        subparser.add_argument(
            "--visual-frame-jpeg-quality",
            type=int,
            default=defaults.visual_frame_jpeg_quality,
            help="JPEG quality for cached midpoint keyframes",
        )
        subparser.add_argument(
            "--visual-candidate-limit",
            type=int,
            default=defaults.visual_candidate_limit,
            help="Candidate pool size produced by the visual branch before residual fusion",
        )
        subparser.add_argument(
            "--visual-secondary-weight",
            type=float,
            default=defaults.visual_secondary_weight,
            help="Residual fusion weight assigned to the visual branch",
        )
        subparser.add_argument(
            "--visual-secondary-fill-budget",
            type=int,
            default=defaults.visual_secondary_fill_budget,
            help="Maximum number of visual-only residual hits allowed into the final list",
        )
        subparser.add_argument(
            "--cross-encoder-rerank-model-name",
            type=str,
            default=defaults.cross_encoder_rerank_model_name,
            help="Cross-encoder reranker model name or local path",
        )
        subparser.add_argument(
            "--cross-encoder-rerank-limit",
            type=int,
            default=defaults.cross_encoder_rerank_limit,
            help="Number of candidates rescored by the pairwise reranker",
        )
        subparser.add_argument(
            "--cross-encoder-rerank-batch-size",
            type=int,
            default=defaults.cross_encoder_rerank_batch_size,
            help="Batch size for Qwen cross-encoder reranking",
        )
        subparser.add_argument(
            "--cross-encoder-rerank-max-length",
            type=int,
            default=defaults.cross_encoder_rerank_max_length,
            help="Max prompt length for Qwen cross-encoder reranking",
        )
        subparser.add_argument(
            "--cross-encoder-rerank-weight",
            type=float,
            default=defaults.cross_encoder_rerank_weight,
            help="Blend weight of the cross-encoder score over the shortlist rank prior",
        )
        subparser.add_argument(
            "--learned-fusion-limit",
            type=int,
            default=defaults.learned_fusion_limit,
            help="Number of candidates rescored by learned fusion",
        )
        subparser.add_argument(
            "--learned-fusion-training-limit",
            type=int,
            default=defaults.learned_fusion_training_limit,
            help="Candidates collected per train query while fitting learned fusion",
        )
        subparser.add_argument(
            "--learned-fusion-weight",
            type=float,
            default=defaults.learned_fusion_weight,
            help="Blend weight of the learned fusion score over the shortlist rank prior",
        )
        subparser.add_argument(
            "--cross-encoder-rerank-instruction",
            type=str,
            default=defaults.cross_encoder_rerank_instruction,
            help="Instruction inserted into the Qwen reranker prompt",
        )
        if allow_query:
            subparser.add_argument("--query", type=str, required=True, help="Search query")
            subparser.add_argument("--top-k", type=int, default=5, help="Number of results")
        if allow_output:
            subparser.add_argument("--output", type=str, required=True, help="Output path")

    index_parser = subparsers.add_parser("index", help="Build and optionally save the V5 index")
    add_shared_arguments(index_parser)
    index_parser.set_defaults(func=_cmd_index)

    search_parser = subparsers.add_parser("search", help="Run fragment search over the corpus")
    add_shared_arguments(search_parser, allow_query=True)
    search_parser.set_defaults(func=_cmd_search)

    submit_parser = subparsers.add_parser("submit", help="Build hackathon submission.csv")
    add_shared_arguments(submit_parser, allow_output=True)
    submit_parser.add_argument(
        "--queries",
        type=str,
        required=True,
        help="Query CSV/JSON/JSONL with query text and an ID column such as query_id or entry_id",
    )
    submit_parser.add_argument("--top-k", type=int, default=5, help="Number of predictions per query")
    submit_parser.add_argument("--time-unit", choices=("ms", "sec"), default="sec", help="Output time units")
    submit_parser.add_argument(
        "--id-column",
        choices=("entry_id", "query_id", "question_id"),
        default=None,
        help="Override the leading identifier column in submission.csv",
    )
    submit_parser.set_defaults(func=_cmd_submit)

    eval_parser = subparsers.add_parser("eval", help="Evaluate against official hackathon metrics")
    add_shared_arguments(eval_parser)
    eval_parser.add_argument("--ground-truth", type=str, required=True, help="Ground-truth CSV/JSON/JSONL")
    eval_parser.add_argument("--top-k", type=int, default=5, help="Max predictions to evaluate")
    eval_parser.set_defaults(func=_cmd_eval)

    validate_parser = subparsers.add_parser(
        "validate",
        help="Kaggle-realistic validation: stratified split, per-topic breakdown, cross-validation, calibration",
    )
    add_shared_arguments(validate_parser)
    validate_parser.add_argument("--ground-truth", type=str, required=True, help="Ground-truth CSV/JSON/JSONL with topic column")
    validate_parser.add_argument("--top-k", type=int, default=5, help="Max predictions to evaluate")
    validate_parser.add_argument("--n-folds", type=int, default=5, help="Number of cross-validation folds")
    validate_parser.add_argument("--val-ratio", type=float, default=0.3, help="Fraction of queries for val in single split")
    validate_parser.add_argument("--seed", type=int, default=42, help="Random seed for split reproducibility")
    validate_parser.add_argument(
        "--leaderboard-score",
        type=float,
        default=None,
        help="Known Kaggle leaderboard score for calibration (e.g. 0.26580)",
    )
    validate_parser.add_argument("--output-json", type=str, default=None, help="Save full report as JSON")
    validate_parser.add_argument("--output-errors", type=str, default=None, help="Save per-query error analysis as CSV")
    validate_parser.add_argument(
        "--validation-query-modes",
        type=lambda value: tuple(item.strip() for item in value.split(",") if item.strip()),
        default=("primary", "ru", "en", "fused_ru_en"),
        help="Comma-separated query modes for validation diagnostics",
    )
    validate_parser.set_defaults(func=_cmd_validate)
    return parser


def main() -> None:
    """Parse CLI arguments and execute the requested V5 command."""
    parser = build_parser()

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
