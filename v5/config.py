"""Configuration contract for the V5 baseline."""

from __future__ import annotations

from dataclasses import dataclass

from v5.contracts import (
    AsrBackend,
    AsrSelectionStrategy,
    DenseSearchStrategy,
    FragmentGenerationStrategy,
    RetrievalBackend,
    TextDevice,
    TextEncoderBackend,
    TranscriptStrategy,
)


@dataclass
class Config:
    """Transcript-first V5 config with no dependencies on earlier versions.

    Attributes:
        manifest_path: Optional manifest file describing the corpus.
        corpus_root: Optional corpus directory used when no manifest is provided.
        output_dir: Base directory for local artifacts.
        text_model_name: Dense encoder model name used for retrieval.
        text_model_trust_remote_code: Whether the embedding model requires remote code at load time.
        text_query_prompt_name: Optional prompt name passed to sentence-transformers for query encoding.
        text_encoder_backend: Dense encoder runtime backend used for embedding computation.
        text_batch_size: Batch size used for corpus-side dense encoding.
        text_max_seq_length: Optional truncation limit for dense encoder tokenization.
        text_device: Device used by the dense encoder.
        vllm_gpu_memory_utilization: GPU memory share reserved by the vLLM executor.
        vllm_tensor_parallel_size: Tensor parallel degree for vLLM embedding models.
        retrieval_backend: Retrieval engine used at query time.
        collection_name: Qdrant collection name for fragment vectors.
        prefetch_limit: Per-branch candidate count before fusion.
        gigaam_model_dir: Local cache directory for the GigaAM model.
        gigaam_repo_id: Hugging Face repository for the GigaAM checkpoint.
        parakeet_model_dir: Local cache directory for the Parakeet checkpoint.
        parakeet_repo_id: Hugging Face repository for the Parakeet checkpoint.
        asr_num_threads: CPU thread count used by sherpa-onnx backends.
        qdrant_in_memory: Whether to keep the vector store purely in memory.
        qdrant_path: Filesystem path for persistent local Qdrant storage.
        qdrant_upsert_batch_size: Number of fragments written per Qdrant upsert.
        transcript_strategy: How transcripts are sourced during preprocessing.
        asr_selection_strategy: How the ASR backend is selected when ASR is used.
        default_asr_backend: Default ASR backend when no asset-level hint is available.
        transcript_cache_dir: Directory for cached transcript JSONL files.
        prepared_transcripts_path: Optional external transcript bundle used instead of dataset-default transcripts.
        enable_asr_fallback: Whether to run ASR when prepared transcripts are absent.
        text_model_local_files_only: Whether to load the dense encoder strictly from local cache.
        show_progress: Whether to display tqdm progress bars for long-running CLI steps.
        top_k: Default number of search results to return.
        candidate_limit: Fused candidate pool size before deduplication.
        query_variant_limit: Number of normalized query variants to try.
        fragment_generation_strategy: How transcript windows are turned into fragments.
        fragment_window_sec: Target fragment window length in seconds.
        fragment_multi_windows_sec: Multi-scale window sizes in seconds.
        fragment_stride_sec: Sliding-window stride in seconds.
        min_fragment_len_sec: Minimum fragment length reserved for future tuning.
        max_span_entries: Maximum number of adjacent transcript entries per span.
        max_transcript_gap_ms: Maximum allowed gap between adjacent transcript entries.
        max_fragments_per_video: Hard cap on indexed fragments per video.
        dense_search_strategy: Dense retrieval strategy used by the in-memory backend.
        fragment_lexical_hybrid_enabled: Whether dense_flat fuses lexical fragment retrieval.
        scene_lexical_hybrid_enabled: Whether scene-first retrieval fuses lexical scene retrieval.
        scene_candidate_limit: Number of videos considered by scene-level retrieval.
        scene_fragment_limit: Number of fragment candidates kept per scene.
        scene_score_weight: Weight of the scene-level score during scene-guided localization.
        fragment_score_weight: Weight of the fragment-level score during scene-guided localization.
        secondary_rerank_enabled: Whether to run the lightweight second-stage reranker.
        secondary_rerank_limit: Number of candidates considered by the second stage.
        secondary_base_weight: Weight of the fused-rank prior in the second stage.
        secondary_scene_weight: Weight of the scene-level semantic feature.
        secondary_dense_weight: Weight of the dense similarity feature.
        secondary_lexical_weight: Weight of the lexical similarity feature.
        cross_encoder_rerank_enabled: Whether to run a heavy pairwise reranker after candidate prefiltering.
        cross_encoder_rerank_model_name: Model name or local path for the cross-encoder reranker.
        cross_encoder_rerank_limit: Number of candidates rescored by the cross-encoder.
        cross_encoder_rerank_batch_size: Batch size used by the reranker.
        cross_encoder_rerank_max_length: Max input token length for reranker prompts.
        cross_encoder_rerank_weight: Blend weight of the cross-encoder score over the rank prior.
        cross_encoder_rerank_instruction: Task instruction injected into the reranker prompt.
        candidate_hits_per_video: Max candidates kept per video before final reranking.
        max_hits_per_video: Max final results allowed from the same video.
        cluster_neighbor_iou_threshold: IoU threshold for merging nearby hits into one cluster.
        cluster_neighbor_containment_threshold: Containment threshold for cluster formation.
        cluster_neighbor_midpoint_sec: Midpoint distance threshold for cluster formation.
        cluster_support_top_k: Number of supporting neighbors used for cluster scoring.
        cluster_support_weight: Weight of the mean neighbor score in cluster scoring.
        cluster_size_weight: Relative bonus for stable multi-window plateaus.
        diversity_temporal_penalty: Penalty for selecting overlapping clusters from the same video.
        diversity_video_penalty: Soft penalty for repeated selections from the same video.
        local_refinement_enabled: Whether to refine selected dense anchors against transcript boundaries.
        local_refinement_top_hits: Number of highest-ranked hits eligible for local refinement.
        local_refinement_support_limit: Max same-video support hits used during local refinement.
        local_refinement_radius_sec: Search radius around the selected anchor midpoint.
        local_refinement_target_durations_sec: Candidate durations explored during local refinement.
        local_refinement_duration_tolerance_sec: Allowed deviation from target durations.
        local_refinement_support_weight: Weight of neighborhood support when choosing a refined interval.
        local_refinement_anchor_weight: Weight of staying aligned with the original anchor.
        local_refinement_shift_penalty: Penalty for moving too far from the anchor midpoint.
        local_refinement_lexical_weight: Lightweight lexical tie-breaker inside local refinement.
        dedupe_iou_threshold: IoU threshold used to collapse overlapping hits.
        dedupe_containment_threshold: Containment threshold for nested-window suppression.
        dedupe_midpoint_sec: Midpoint distance threshold for near-identical window suppression.
    """

    manifest_path: str | None = None
    corpus_root: str | None = None
    output_dir: str = "./output"

    text_model_name: str = "intfloat/multilingual-e5-base"
    text_model_trust_remote_code: bool = False
    text_query_prompt_name: str | None = None
    text_encoder_backend: TextEncoderBackend = "sentence_transformers"
    text_batch_size: int = 64
    text_max_seq_length: int | None = None
    text_device: TextDevice = "auto"
    vllm_gpu_memory_utilization: float = 0.9
    vllm_tensor_parallel_size: int = 1
    retrieval_backend: RetrievalBackend = "dense_flat"
    collection_name: str = "fragments_v5"
    prefetch_limit: int = 100
    gigaam_model_dir: str = "./gigaam_v3"
    gigaam_repo_id: str = "csukuangfj/sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16"
    parakeet_model_dir: str = "./parakeet_tdt_0_6b_v2"
    parakeet_repo_id: str = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    asr_num_threads: int = 4

    qdrant_in_memory: bool = False
    qdrant_path: str = "./output/qdrant_v5"
    qdrant_upsert_batch_size: int = 1024

    transcript_strategy: TranscriptStrategy = "prefer_asr"
    asr_selection_strategy: AsrSelectionStrategy = "by_language_hint"
    default_asr_backend: AsrBackend = "gigaam_v3"
    transcript_cache_dir: str = "./output/v5_transcripts"
    prepared_transcripts_path: str | None = None
    enable_asr_fallback: bool = False
    text_model_local_files_only: bool = True
    show_progress: bool = True

    top_k: int = 5
    candidate_limit: int = 64
    query_variant_limit: int = 2

    fragment_generation_strategy: FragmentGenerationStrategy = "fixed_windows"
    fragment_window_sec: float = 60.0
    fragment_multi_windows_sec: tuple[float, ...] = (20.0, 40.0, 60.0, 90.0, 120.0)
    fragment_stride_sec: float = 20.0
    min_fragment_len_sec: float = 2.0
    max_span_entries: int = 3
    max_transcript_gap_ms: int = 1_500
    max_fragments_per_video: int = 512

    dense_search_strategy: DenseSearchStrategy = "fragment_only"
    fragment_lexical_hybrid_enabled: bool = False
    scene_lexical_hybrid_enabled: bool = False
    scene_candidate_limit: int = 24
    scene_fragment_limit: int = 8
    scene_score_weight: float = 0.35
    fragment_score_weight: float = 0.65

    secondary_rerank_enabled: bool = False
    secondary_rerank_limit: int = 64
    secondary_base_weight: float = 0.45
    secondary_scene_weight: float = 0.15
    secondary_dense_weight: float = 0.25
    secondary_lexical_weight: float = 0.15
    cross_encoder_rerank_enabled: bool = False
    cross_encoder_rerank_model_name: str = "Qwen/Qwen3-Reranker-0.6B"
    cross_encoder_rerank_limit: int = 16
    cross_encoder_rerank_batch_size: int = 8
    cross_encoder_rerank_max_length: int = 1024
    cross_encoder_rerank_weight: float = 0.8
    cross_encoder_rerank_instruction: str = "Given a video search query, retrieve transcript fragments that answer the query."

    candidate_hits_per_video: int = 3
    max_hits_per_video: int = 2
    cluster_neighbor_iou_threshold: float = 0.5
    cluster_neighbor_containment_threshold: float = 0.85
    cluster_neighbor_midpoint_sec: float = 20.0
    cluster_support_top_k: int = 2
    cluster_support_weight: float = 0.6
    cluster_size_weight: float = 0.15
    diversity_temporal_penalty: float = 0.75
    diversity_video_penalty: float = 0.35
    local_refinement_enabled: bool = False
    local_refinement_top_hits: int = 3
    local_refinement_support_limit: int = 8
    local_refinement_radius_sec: float = 35.0
    local_refinement_target_durations_sec: tuple[float, ...] = (45.0, 60.0, 75.0, 90.0)
    local_refinement_duration_tolerance_sec: float = 12.0
    local_refinement_support_weight: float = 1.0
    local_refinement_anchor_weight: float = 0.4
    local_refinement_shift_penalty: float = 0.2
    local_refinement_lexical_weight: float = 0.1
    dedupe_iou_threshold: float = 0.4
    dedupe_containment_threshold: float = 0.8
    dedupe_midpoint_sec: float = 10.0
