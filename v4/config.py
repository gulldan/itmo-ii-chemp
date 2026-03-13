"""V4 pipeline configuration — v3 retrieval + local vLLM RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass

from v3.config import Config as V3Config


def _is_kaggle() -> bool:
    """Return True when running inside a Kaggle notebook session."""
    return bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.getenv("KAGGLE_URL_BASE"))


@dataclass
class Config(V3Config):
    """V4 config — extends v3 with lazy local-vLLM-backed RAG settings."""

    runtime_profile: str = "auto"

    # vLLM server connectivity / lifecycle
    vllm_server_url: str | None = None
    vllm_host: str = "127.0.0.1"
    vllm_port: int = 8000
    vllm_api_key: str = "EMPTY"
    vllm_autostart: bool = True
    vllm_command: str = "vllm"
    vllm_launch_timeout_sec: int = 600
    vllm_request_timeout_sec: int = 180

    # vLLM engine tuning
    vllm_gpu_devices: str | None = None
    vllm_tensor_parallel_size: int = 1
    vllm_gpu_memory_utilization: float = 0.9
    vllm_max_model_len: int | str = 32768
    vllm_max_num_seqs: int = 4
    vllm_dtype: str = "float16"
    vllm_kv_cache_dtype: str = "auto"
    vllm_swap_space: int = 4
    vllm_cpu_offload_gb: int = 0
    vllm_enable_prefix_caching: bool = True
    vllm_reasoning_parser: str = "qwen3"
    vllm_language_model_only: bool = True
    vllm_disable_thinking: bool = True
    vllm_extra_args: str = ""

    # generation defaults
    vllm_top_k: int = 20
    vllm_repetition_penalty: float = 1.05
    vllm_presence_penalty: float = 0.0

    # memory coordination with retrieval stack
    search_preload_on_start: bool = False
    vllm_offload_reranker_for_rag: bool = True
    vllm_offload_search_models_for_rag: bool = True

    @property
    def rag_enabled(self) -> bool:
        """Return True when a vLLM endpoint is configured for RAG answers."""
        return self.vllm_server_url is not None or self.vllm_autostart

    def __post_init__(self) -> None:
        """Apply runtime defaults for local serving and Kaggle retrieval-only."""
        profile = self.runtime_profile
        if profile == "auto":
            profile = "kaggle" if _is_kaggle() else "local"
        self.runtime_profile = profile

        if profile == "kaggle":
            # Kaggle runs retrieval/indexing; local vLLM is opt-in via explicit URL.
            self.vllm_autostart = False
            self.search_preload_on_start = False
            return

        if self.vllm_server_url is None:
            self.vllm_server_url = f"http://{self.vllm_host}:{self.vllm_port}/v1"

        if self.vllm_gpu_devices is None:
            self.vllm_gpu_devices = "0"
