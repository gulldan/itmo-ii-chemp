"""CLI entrypoint for the V5 baseline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from loguru import logger

from v5.config import Config
from v5.contracts import load_ground_truth, load_queries
from v5.metrics import evaluate_predictions
from v5.runtime import Pipeline
from v5.submission import build_submission_rows, write_submission_csv
from v5.utils import fmt_time


def _build_or_load_pipeline(args: argparse.Namespace) -> Pipeline:
    """Create a pipeline from CLI flags or restore it from a saved index."""
    cfg = Config()
    cfg.manifest_path = args.manifest
    cfg.corpus_root = args.corpus_root
    cfg.enable_asr_fallback = getattr(args, "enable_asr_fallback", False)
    cfg.transcript_strategy = getattr(args, "transcript_strategy", cfg.transcript_strategy)
    cfg.asr_selection_strategy = getattr(args, "asr_selection_strategy", cfg.asr_selection_strategy)
    cfg.default_asr_backend = getattr(args, "default_asr_backend", cfg.default_asr_backend)
    cfg.transcript_cache_dir = getattr(args, "transcript_cache_dir", cfg.transcript_cache_dir)
    cfg.qdrant_in_memory = getattr(args, "in_memory", False)
    cfg.candidate_limit = getattr(args, "candidate_limit", cfg.candidate_limit)
    cfg.query_variant_limit = getattr(args, "query_variant_limit", cfg.query_variant_limit)
    cfg.secondary_rerank_enabled = not getattr(args, "no_secondary_rerank", False)
    cfg.gigaam_model_dir = getattr(args, "gigaam_model_dir", cfg.gigaam_model_dir)
    cfg.parakeet_model_dir = getattr(args, "parakeet_model_dir", cfg.parakeet_model_dir)
    if getattr(args, "text_model_name", None):
        cfg.text_model_name = args.text_model_name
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
    hits = pipe.search(args.query, top_k=args.top_k, use_secondary_rerank=not args.no_secondary_rerank)
    logger.info("search done: {:.4f}s, {} hits", time.perf_counter() - t0, len(hits))
    for rank, hit in enumerate(hits, start=1):
        print(f"#{rank} {hit.video_file} [{fmt_time(hit.start_ms)}-{fmt_time(hit.end_ms)}] score={hit.score:.4f}")
        if hit.text:
            print(f"    {hit.text[:240]}")


def _cmd_submit(args: argparse.Namespace) -> None:
    """Handle the ``submit`` subcommand."""
    pipe = _build_or_load_pipeline(args)
    queries = load_queries(args.queries)
    logger.info("submit: {} queries, top_k={}", len(queries), args.top_k)
    t0 = time.perf_counter()
    rows = build_submission_rows(
        queries,
        lambda query, top_k: pipe.search(query, top_k=top_k, use_secondary_rerank=not args.no_secondary_rerank),
        top_k=args.top_k,
        time_unit=args.time_unit,
    )
    write_submission_csv(rows, args.output)
    logger.info("submit done: {:.2f}s, {} rows -> {}", time.perf_counter() - t0, len(rows), args.output)
    print(f"Wrote {len(rows)} rows -> {args.output}")


def _cmd_eval(args: argparse.Namespace) -> None:
    """Handle the ``eval`` subcommand."""
    pipe = _build_or_load_pipeline(args)
    ground_truth = load_ground_truth(args.ground_truth)
    logger.info("eval: {} ground-truth entries, top_k={}", len(ground_truth), args.top_k)
    t0 = time.perf_counter()
    predictions = {
        judgement.entry_id: pipe.search(judgement.query, top_k=args.top_k, use_secondary_rerank=not args.no_secondary_rerank)
        for judgement in ground_truth
    }
    logger.info("eval retrieval done: {:.2f}s", time.perf_counter() - t0)
    metrics = evaluate_predictions(ground_truth, predictions)
    logger.info("eval metrics: {}", json.dumps(metrics, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def main() -> None:
    """Parse CLI arguments and execute the requested V5 command."""
    parser = argparse.ArgumentParser(description="V5 hackathon retrieval pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_arguments(
        subparser: argparse.ArgumentParser,
        *,
        allow_query: bool = False,
        allow_output: bool = False,
    ) -> None:
        """Attach the shared baseline flags to one CLI subcommand."""
        subparser.add_argument("--manifest", type=str, default=None, help="CSV/JSON/JSONL corpus manifest")
        subparser.add_argument("--corpus-root", type=str, default=None, help="Directory with videos and transcripts")
        subparser.add_argument("--index", type=str, default=None, help="Load/save V5 pickle index")
        subparser.add_argument("--qdrant-path", type=str, default=None, help="Directory for local Qdrant collection")
        subparser.add_argument("--in-memory", action="store_true", help="Keep Qdrant purely in memory")
        subparser.add_argument(
            "--transcript-strategy",
            choices=("prefer_asr", "manifest", "asr_only"),
            default="prefer_asr",
            help="Which transcripts to use during preprocessing",
        )
        subparser.add_argument(
            "--asr-selection-strategy",
            choices=("by_language_hint", "default_backend"),
            default="by_language_hint",
            help="How to choose the ASR backend when ASR is used",
        )
        subparser.add_argument(
            "--default-asr-backend",
            choices=("gigaam_v3", "parakeet_tdt_0_6b_v2"),
            default="gigaam_v3",
            help="Fallback ASR backend when no language hint is available",
        )
        subparser.add_argument(
            "--transcript-cache-dir",
            type=str,
            default="./output/v5_transcripts",
            help="Directory for cached ASR transcripts",
        )
        subparser.add_argument("--gigaam-model-dir", type=str, default="./gigaam_v3", help="Directory for the GigaAM model")
        subparser.add_argument(
            "--parakeet-model-dir",
            type=str,
            default="./parakeet_tdt_0_6b_v2",
            help="Directory for the Parakeet TDT 0.6B v2 model",
        )
        subparser.add_argument("--enable-asr-fallback", action="store_true", help="Run ASR only for assets without transcripts")
        subparser.add_argument("--no-secondary-rerank", action="store_true", help="Disable lightweight final rerank")
        subparser.add_argument("--candidate-limit", type=int, default=64, help="Candidate pool size for retrieval")
        subparser.add_argument("--query-variant-limit", type=int, default=2, help="Max normalized query variants")
        subparser.add_argument(
            "--text-model-name",
            type=str,
            default=None,
            help="Override text embedding model, e.g. intfloat/multilingual-e5-small",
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
    submit_parser.add_argument("--queries", type=str, required=True, help="Query CSV/JSON/JSONL with entry_id and query")
    submit_parser.add_argument("--top-k", type=int, default=5, help="Number of predictions per query")
    submit_parser.add_argument("--time-unit", choices=("ms", "sec"), default="ms", help="Output time units")
    submit_parser.set_defaults(func=_cmd_submit)

    eval_parser = subparsers.add_parser("eval", help="Evaluate against official hackathon metrics")
    add_shared_arguments(eval_parser)
    eval_parser.add_argument("--ground-truth", type=str, required=True, help="Ground-truth CSV/JSON/JSONL")
    eval_parser.add_argument("--top-k", type=int, default=5, help="Max predictions to evaluate")
    eval_parser.set_defaults(func=_cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
