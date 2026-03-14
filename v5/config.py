"""Configuration contract for the V5 baseline."""

from __future__ import annotations

from dataclasses import dataclass

from v5.contracts import AsrBackend, AsrSelectionStrategy, TranscriptStrategy


@dataclass
class Config:
    """Transcript-first V5 config with no dependencies on earlier versions.

    Attributes:
        manifest_path: Optional manifest file describing the corpus.
        corpus_root: Optional corpus directory used when no manifest is provided.
        output_dir: Base directory for local artifacts.
        text_model_name: Dense encoder model name used for retrieval.
        collection_name: Qdrant collection name for fragment vectors.
        prefetch_limit: Per-branch candidate count before fusion.
        gigaam_model_dir: Local cache directory for the GigaAM model.
        gigaam_repo_id: Hugging Face repository for the GigaAM checkpoint.
        parakeet_model_dir: Local cache directory for the Parakeet checkpoint.
        parakeet_repo_id: Hugging Face repository for the Parakeet checkpoint.
        asr_num_threads: CPU thread count used by sherpa-onnx backends.
        qdrant_in_memory: Whether to keep the vector store purely in memory.
        qdrant_path: Filesystem path for persistent local Qdrant storage.
        transcript_strategy: How transcripts are sourced during preprocessing.
        asr_selection_strategy: How the ASR backend is selected when ASR is used.
        default_asr_backend: Default ASR backend when no asset-level hint is available.
        transcript_cache_dir: Directory for cached transcript JSONL files.
        enable_asr_fallback: Whether to run ASR when prepared transcripts are absent.
        top_k: Default number of search results to return.
        candidate_limit: Fused candidate pool size before deduplication.
        query_variant_limit: Number of normalized query variants to try.
        fragment_window_sec: Target fragment window length in seconds.
        fragment_stride_sec: Sliding-window stride in seconds.
        min_fragment_len_sec: Minimum fragment length reserved for future tuning.
        max_span_entries: Maximum number of adjacent transcript entries per span.
        max_transcript_gap_ms: Maximum allowed gap between adjacent transcript entries.
        max_fragments_per_video: Hard cap on indexed fragments per video.
        secondary_rerank_enabled: Whether to run the lightweight second-stage reranker.
        secondary_rerank_limit: Number of candidates considered by the second stage.
        secondary_base_weight: Weight of the fused-rank prior in the second stage.
        secondary_dense_weight: Weight of the dense similarity feature.
        secondary_lexical_weight: Weight of the lexical similarity feature.
        dedupe_iou_threshold: IoU threshold used to collapse overlapping hits.
    """

    manifest_path: str | None = None
    corpus_root: str | None = None
    output_dir: str = "./output"

    text_model_name: str = "intfloat/multilingual-e5-base"
    collection_name: str = "fragments_v5"
    prefetch_limit: int = 100
    gigaam_model_dir: str = "./gigaam_v3"
    gigaam_repo_id: str = "csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16"
    parakeet_model_dir: str = "./parakeet_tdt_0_6b_v2"
    parakeet_repo_id: str = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    asr_num_threads: int = 4

    qdrant_in_memory: bool = False
    qdrant_path: str = "./output/qdrant_v5"

    transcript_strategy: TranscriptStrategy = "prefer_asr"
    asr_selection_strategy: AsrSelectionStrategy = "by_language_hint"
    default_asr_backend: AsrBackend = "gigaam_v3"
    transcript_cache_dir: str = "./output/v5_transcripts"
    enable_asr_fallback: bool = False

    top_k: int = 5
    candidate_limit: int = 64
    query_variant_limit: int = 2

    fragment_window_sec: float = 16.0
    fragment_stride_sec: float = 8.0
    min_fragment_len_sec: float = 2.0
    max_span_entries: int = 3
    max_transcript_gap_ms: int = 1_500
    max_fragments_per_video: int = 512

    secondary_rerank_enabled: bool = True
    secondary_rerank_limit: int = 64
    secondary_base_weight: float = 0.60
    secondary_dense_weight: float = 0.25
    secondary_lexical_weight: float = 0.15

    dedupe_iou_threshold: float = 0.85
