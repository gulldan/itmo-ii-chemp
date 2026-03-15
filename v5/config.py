"""Configuration contract for the V5 baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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

DEFAULT_VISUAL_FRAME_CACHE_DIR = "./output/v5_fragment_keyframes_shared"
LEGACY_VISUAL_FRAME_CACHE_DIR = "./output/v5_fragment_keyframes"


def resolve_visual_frame_cache_dir(cache_dir: str) -> str:
    """Return the effective shared keyframe cache directory.

    The visual keyframe cache is model-agnostic because cache keys depend only
    on ``video_path`` and ``fragment_id``. The default therefore points to one
    shared directory for every VL experiment. For backward compatibility, if the
    new shared directory has not been created yet but the legacy default cache
    already exists, the legacy directory is reused instead of recomputing
    keyframes.

    Args:
        cache_dir: Configured cache directory.

    Returns:
        Effective cache directory path.
    """
    if cache_dir != DEFAULT_VISUAL_FRAME_CACHE_DIR:
        return cache_dir

    default_path = Path(DEFAULT_VISUAL_FRAME_CACHE_DIR)
    if default_path.exists():
        return str(default_path)

    legacy_path = Path(LEGACY_VISUAL_FRAME_CACHE_DIR)
    if legacy_path.exists():
        return str(legacy_path)

    return cache_dir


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
        vllm_cpu_offload_gb: CPU offload budget for vLLM model weights.
        vllm_kv_cache_memory_bytes: Optional explicit KV/encoder cache budget for vLLM.
        visual_branch_enabled: Whether to build an additional midpoint-keyframe retrieval head.
        visual_frame_cache_dir: Shared directory for cached fragment keyframes used by the visual branch.
        visual_frame_jpeg_quality: JPEG quality used when caching midpoint keyframes.
        visual_candidate_limit: Candidate pool size produced by the visual branch before fusion.
        visual_secondary_weight: Rank-fusion weight of the visual branch over the text anchor.
        visual_secondary_fill_budget: Max number of visual-only residual hits that may enter the final list.
        memory_retriever_enabled: Whether to add train-QA memory retrieval as an auxiliary video-level branch.
        memory_ground_truth_path: Optional train QA file used to build the memory retriever.
        memory_candidate_limit: Number of memory documents collected before aggregation to videos.
        memory_video_limit: Number of videos surfaced by the memory branch before local fragment search.
        memory_fragment_limit: Number of localized fragments kept per memory-selected video.
        memory_branch_weight: Weight of the memory branch during union-level RRF fusion.
        memory_dense_weight: Base weight of the dense field-aware memory sub-branches.
        memory_word_weight: Base weight of the word-BM25 field-aware memory sub-branches.
        memory_char_weight: Base weight of the char-BM25 field-aware memory sub-branches.
        memory_exact_weight: Extra weight of the exact-memory fast path.
        memory_near_duplicate_weight: Extra weight of the near-duplicate memory fast path.
        memory_near_duplicate_threshold: Lexical threshold for promoting near-duplicate memory matches.
        memory_entity_guard_penalty: Multiplicative penalty applied to entity-mismatched travel memory hits.
        memory_fast_path_enabled: Whether exact/near memory hits should receive an additional video prior boost.
        memory_fast_path_exact_multiplier: Score multiplier for exact duplicated train questions.
        memory_fast_path_near_multiplier: Score multiplier for near-duplicate train questions.
        memory_video_prior_weight: Weight of the aggregated video prior when localizing memory-selected videos.
        memory_localizer_weight: Weight of the fragment localizer score inside memory-selected videos.
        memory_interval_prior_weight: Extra localizer bonus from train-QA timestamp overlap during memory fast paths.
        query_bridge_enabled: Whether to add memory-derived RU->EN / answer bridge query variants.
        query_bridge_question_limit: Maximum number of memory-derived English question variants.
        query_bridge_answer_limit: Maximum number of memory-derived answer bridge variants.
        query_bridge_min_lexical_score: Minimum lexical score required before adding a bridge variant.
        query_bridge_answer_max_words: Max number of words retained from answer bridge text.
        topic_prior_enabled: Whether to boost candidates from the top memory-predicted topic.
        topic_prior_weight: Additive bonus scale applied to videos matching the predicted topic.
        topic_prior_min_confidence: Minimum normalized topic confidence needed before applying a boost.
        topic_prior_top_k: Number of router predictions considered by the topic prior.
        topic_group_prior_weight: Additive bonus for matching the coarse group of a routed topic.
        bucket_aware_weighting_enabled: Whether to vary memory/OCR/topic weights by the routed topic bucket.
        ocr_lexical_enabled: Whether to add OCR-only lexical fragment retrieval from a prepared parquet file.
        ocr_results_path: Optional OCR results parquet path.
        ocr_candidate_limit: Candidate pool size produced by the OCR lexical branch.
        ocr_topic_gate_enabled: Whether to turn the OCR branch on only for OCR-friendly routed topics.
        ocr_topic_gate_min_confidence: Minimum topic-router probability required before OCR gating is opened.
        fragment_word_branch_weight: RRF weight of the word-BM25 ASR branch when lexical fusion is enabled.
        fragment_char_branch_weight: RRF weight of the char-BM25 ASR branch when lexical fusion is enabled.
        ocr_word_branch_weight: RRF weight of the OCR word-BM25 branch.
        ocr_char_branch_weight: RRF weight of the OCR char-BM25 branch.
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
        trace_search_logging: Whether to emit per-query stage timings for retrieval debugging.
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
        secondary_evidence_weight: Weight of explicit memory/OCR evidence lexical features.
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
        local_refinement_min_gain: Minimum objective improvement required before accepting a refined interval.
        local_refinement_max_midpoint_shift_sec: Max allowed midpoint shift of a refined interval; zero disables the guard.
        segment_rerank_enabled: Whether to apply transcript-segment-aware reranking before final top-k selection.
        segment_rerank_top_videos: Number of leading videos eligible for segment-aware reranking.
        segment_rerank_hits_per_video: Number of candidate hits reranked inside each selected video.
        segment_rerank_weight: Weight of the segment-aware score over the fused rank prior.
        segment_rerank_target_durations_sec: Segment durations explored by the video-level segment reranker.
        segment_rerank_min_score: Minimum best segment score required before rewriting the video order.
        segment_rerank_min_margin: Minimum gap between the best and runner-up segment scores before reranking.
        learned_fusion_enabled: Whether to train and apply a lightweight learned fusion layer.
        learned_fusion_ground_truth_path: Optional train QA file used to fit learned fusion.
        learned_fusion_limit: Number of candidates rescored by learned fusion at query time.
        learned_fusion_training_limit: Number of candidates collected per train query for fitting.
        learned_fusion_weight: Blend weight of the learned fusion score over the rank prior.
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
    vllm_cpu_offload_gb: float = 0.0
    vllm_kv_cache_memory_bytes: int | None = None
    visual_branch_enabled: bool = False
    visual_frame_cache_dir: str = DEFAULT_VISUAL_FRAME_CACHE_DIR
    visual_frame_jpeg_quality: int = 85
    visual_candidate_limit: int = 32
    visual_secondary_weight: float = 0.45
    visual_secondary_fill_budget: int = 1
    memory_retriever_enabled: bool = False
    memory_ground_truth_path: str | None = None
    memory_candidate_limit: int = 64
    memory_video_limit: int = 10
    memory_fragment_limit: int = 2
    memory_branch_weight: float = 0.6
    memory_dense_weight: float = 1.0
    memory_word_weight: float = 0.5
    memory_char_weight: float = 0.45
    memory_exact_weight: float = 1.1
    memory_near_duplicate_weight: float = 0.75
    memory_near_duplicate_threshold: float = 0.86
    memory_entity_guard_penalty: float = 0.2
    memory_fast_path_enabled: bool = True
    memory_fast_path_exact_multiplier: float = 2.5
    memory_fast_path_near_multiplier: float = 1.75
    memory_video_prior_weight: float = 0.65
    memory_localizer_weight: float = 0.35
    memory_interval_prior_weight: float = 0.22
    query_bridge_enabled: bool = True
    query_bridge_question_limit: int = 2
    query_bridge_answer_limit: int = 1
    query_bridge_min_lexical_score: float = 0.55
    query_bridge_answer_max_words: int = 14
    topic_prior_enabled: bool = False
    topic_prior_weight: float = 0.5
    topic_prior_min_confidence: float = 0.4
    topic_prior_top_k: int = 2
    topic_group_prior_weight: float = 0.14
    bucket_aware_weighting_enabled: bool = True
    ocr_lexical_enabled: bool = False
    ocr_results_path: str | None = None
    ocr_candidate_limit: int = 24
    ocr_topic_gate_enabled: bool = True
    ocr_topic_gate_min_confidence: float = 0.18
    fragment_word_branch_weight: float = 0.18
    fragment_char_branch_weight: float = 0.3
    ocr_word_branch_weight: float = 0.18
    ocr_char_branch_weight: float = 0.3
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
    trace_search_logging: bool = False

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
    secondary_evidence_weight: float = 0.12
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
    local_refinement_min_gain: float = 0.0
    local_refinement_max_midpoint_shift_sec: float = 0.0
    segment_rerank_enabled: bool = True
    segment_rerank_top_videos: int = 8
    segment_rerank_hits_per_video: int = 4
    segment_rerank_weight: float = 0.12
    segment_rerank_target_durations_sec: tuple[float, ...] = (15.0, 30.0, 45.0, 60.0, 90.0, 120.0)
    segment_rerank_min_score: float = 0.45
    segment_rerank_min_margin: float = 0.04
    learned_fusion_enabled: bool = False
    learned_fusion_ground_truth_path: str | None = None
    learned_fusion_limit: int = 24
    learned_fusion_training_limit: int = 24
    learned_fusion_weight: float = 0.55
    dedupe_iou_threshold: float = 0.4
    dedupe_containment_threshold: float = 0.8
    dedupe_midpoint_sec: float = 10.0
