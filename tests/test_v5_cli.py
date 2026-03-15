"""Tests for the V5 CLI defaults and flag handling."""

# ruff: noqa: S101

from pathlib import Path

import pytest

from v5.cli import _build_or_load_pipeline, build_parser
from v5.config import Config
from v5.runtime import Pipeline


def _capture_cfg(monkeypatch: pytest.MonkeyPatch) -> dict[str, Config | Path]:
    captured: dict[str, Config | Path] = {}

    def fake_from_index(path: str, cfg: Config) -> object:
        captured["path"] = Path(path)
        captured["cfg"] = cfg
        return object()

    monkeypatch.setattr(Pipeline, "from_index", fake_from_index)
    return captured


def test_cli_defaults_follow_dense60_mainline_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_path = tmp_path / "index.pkl"
    index_path.write_bytes(b"stub")
    captured = _capture_cfg(monkeypatch)

    args = build_parser().parse_args(["search", "--index", str(index_path), "--query", "alpha"])
    _build_or_load_pipeline(args)

    cfg = captured["cfg"]
    assert isinstance(cfg, Config)
    assert cfg.fragment_generation_strategy == "fixed_windows"
    assert cfg.fragment_window_sec == 60.0
    assert cfg.fragment_stride_sec == 20.0
    assert cfg.dense_search_strategy == "fragment_only"
    assert cfg.prepared_transcripts_path is None
    assert cfg.fragment_lexical_hybrid_enabled is False
    assert cfg.scene_lexical_hybrid_enabled is False
    assert cfg.secondary_rerank_enabled is False
    assert cfg.cross_encoder_rerank_enabled is False
    assert cfg.local_refinement_enabled is False
    assert cfg.text_model_trust_remote_code is False
    assert cfg.text_query_prompt_name is None
    assert cfg.text_encoder_backend == "sentence_transformers"
    assert cfg.text_batch_size == 64
    assert cfg.text_max_seq_length is None
    assert cfg.vllm_gpu_memory_utilization == 0.9
    assert cfg.vllm_tensor_parallel_size == 1
    assert cfg.vllm_cpu_offload_gb == 0.0
    assert cfg.vllm_kv_cache_memory_bytes is None
    assert cfg.trace_search_logging is False
    assert cfg.visual_branch_enabled is False
    assert cfg.visual_frame_cache_dir == "./output/v5_fragment_keyframes_shared"
    assert cfg.visual_frame_jpeg_quality == 85
    assert cfg.visual_candidate_limit == 32
    assert cfg.visual_secondary_weight == 0.45
    assert cfg.visual_secondary_fill_budget == 1
    assert cfg.memory_retriever_enabled is False
    assert cfg.topic_prior_enabled is False
    assert cfg.ocr_lexical_enabled is False
    assert cfg.memory_ground_truth_path is None
    assert cfg.ocr_results_path is None
    assert cfg.cross_encoder_rerank_model_name == "Qwen/Qwen3-Reranker-0.6B"
    assert cfg.cross_encoder_rerank_limit == 16
    assert cfg.cross_encoder_rerank_batch_size == 8
    assert cfg.cross_encoder_rerank_max_length == 1024
    assert cfg.cross_encoder_rerank_weight == 0.8


def test_cli_boolean_overrides_do_not_flip_defaults_implicitly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_path = tmp_path / "index.pkl"
    index_path.write_bytes(b"stub")
    captured = _capture_cfg(monkeypatch)

    args = build_parser().parse_args(
        [
            "search",
            "--index",
            str(index_path),
            "--query",
            "alpha",
            "--no-fragment-lexical-hybrid",
            "--scene-lexical-hybrid",
            "--no-secondary-rerank",
            "--cross-encoder-rerank",
            "--local-refinement",
            "--prepared-transcripts",
            "dataset/audio_text_segments.parquet",
            "--trust-remote-code",
            "--text-query-prompt-name",
            "query",
            "--text-encoder-backend",
            "vllm_multimodal",
            "--text-batch-size",
            "8",
            "--text-max-seq-length",
            "512",
            "--vllm-gpu-memory-utilization",
            "0.82",
            "--vllm-tensor-parallel-size",
            "2",
            "--vllm-cpu-offload-gb",
            "3.5",
            "--vllm-kv-cache-memory-bytes",
            "1073741824",
            "--trace-search",
            "--visual-branch",
            "--visual-frame-cache-dir",
            "output/test_keyframes",
            "--visual-frame-jpeg-quality",
            "91",
            "--visual-candidate-limit",
            "24",
            "--visual-secondary-weight",
            "0.55",
            "--visual-secondary-fill-budget",
            "2",
            "--memory-retriever",
            "--topic-prior",
            "--ocr-lexical",
            "--memory-ground-truth",
            "dataset/video-rag/train/train_qa.csv",
            "--ocr-results",
            "dataset/ocr_results.parquet",
            "--cross-encoder-rerank-model-name",
            "output/models/Qwen3-Reranker-0.6B",
            "--cross-encoder-rerank-limit",
            "24",
            "--cross-encoder-rerank-batch-size",
            "4",
            "--cross-encoder-rerank-max-length",
            "768",
            "--cross-encoder-rerank-weight",
            "0.65",
            "--cross-encoder-rerank-instruction",
            "Judge transcript relevance for video search.",
        ]
    )
    _build_or_load_pipeline(args)

    cfg = captured["cfg"]
    assert isinstance(cfg, Config)
    assert cfg.fragment_lexical_hybrid_enabled is False
    assert cfg.scene_lexical_hybrid_enabled is True
    assert cfg.secondary_rerank_enabled is False
    assert cfg.cross_encoder_rerank_enabled is True
    assert cfg.local_refinement_enabled is True
    assert cfg.prepared_transcripts_path == "dataset/audio_text_segments.parquet"
    assert cfg.text_model_trust_remote_code is True
    assert cfg.text_query_prompt_name == "query"
    assert cfg.text_encoder_backend == "vllm_multimodal"
    assert cfg.text_batch_size == 8
    assert cfg.text_max_seq_length == 512
    assert cfg.vllm_gpu_memory_utilization == 0.82
    assert cfg.vllm_tensor_parallel_size == 2
    assert cfg.vllm_cpu_offload_gb == 3.5
    assert cfg.vllm_kv_cache_memory_bytes == 1073741824
    assert cfg.trace_search_logging is True
    assert cfg.visual_branch_enabled is True
    assert cfg.visual_frame_cache_dir == "output/test_keyframes"
    assert cfg.visual_frame_jpeg_quality == 91
    assert cfg.visual_candidate_limit == 24
    assert cfg.visual_secondary_weight == 0.55
    assert cfg.visual_secondary_fill_budget == 2
    assert cfg.memory_retriever_enabled is True
    assert cfg.topic_prior_enabled is True
    assert cfg.ocr_lexical_enabled is True
    assert cfg.memory_ground_truth_path == "dataset/video-rag/train/train_qa.csv"
    assert cfg.ocr_results_path == "dataset/ocr_results.parquet"
    assert cfg.cross_encoder_rerank_model_name == "output/models/Qwen3-Reranker-0.6B"
    assert cfg.cross_encoder_rerank_limit == 24
    assert cfg.cross_encoder_rerank_batch_size == 4
    assert cfg.cross_encoder_rerank_max_length == 768
    assert cfg.cross_encoder_rerank_weight == 0.65
    assert cfg.cross_encoder_rerank_instruction == "Judge transcript relevance for video search."


def test_cli_accepts_multiscale_fragment_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_path = tmp_path / "index.pkl"
    index_path.write_bytes(b"stub")
    captured = _capture_cfg(monkeypatch)

    args = build_parser().parse_args(
        [
            "search",
            "--index",
            str(index_path),
            "--query",
            "alpha",
            "--prepared-transcripts",
            "dataset/audio_text_segments.parquet",
            "--fragment-generation-strategy",
            "multi_scale_windows",
            "--fragment-windows",
            "20,40,60,90,120",
            "--fragment-stride-sec",
            "20",
            "--text-model-name",
            "output/models/Qwen3-Embedding-4B",
            "--text-encoder-backend",
            "vllm",
            "--trust-remote-code",
            "--text-batch-size",
            "1",
            "--text-max-seq-length",
            "512",
            "--vllm-gpu-memory-utilization",
            "0.70",
        ]
    )
    _build_or_load_pipeline(args)

    cfg = captured["cfg"]
    assert isinstance(cfg, Config)
    assert cfg.prepared_transcripts_path == "dataset/audio_text_segments.parquet"
    assert cfg.fragment_generation_strategy == "multi_scale_windows"
    assert cfg.fragment_multi_windows_sec == (20.0, 40.0, 60.0, 90.0, 120.0)
    assert cfg.fragment_stride_sec == 20.0
    assert cfg.text_model_name == "output/models/Qwen3-Embedding-4B"
    assert cfg.text_encoder_backend == "vllm"
    assert cfg.text_model_trust_remote_code is True
    assert cfg.text_batch_size == 1
    assert cfg.text_max_seq_length == 512
    assert cfg.vllm_gpu_memory_utilization == 0.70
