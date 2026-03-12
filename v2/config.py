"""V2 pipeline configuration."""

from __future__ import annotations

from dataclasses import dataclass

from v1.config import Config as V1Config


@dataclass
class Config(V1Config):
    """V2 config — extends V1 with multimodal reranker and RAG LLM.

    Attributes:
        multimodal_model_name: HF ID of Qwen3-VL-Embedding-2B.
        reranker_model_name: HF ID of Qwen3-VL-Reranker-2B.
        llm_model_name: HF ID of the LLM for RAG answers.
        rerank_top_n: Candidates to fetch before reranking.
        reranker_enabled: Whether to use the VL reranker.
        llm_max_new_tokens: Max tokens for RAG answer generation.
    """

    multimodal_model_name: str = "Qwen/Qwen3-VL-Embedding-2B"
    reranker_model_name: str = "Qwen/Qwen3-VL-Reranker-2B"
    llm_model_name: str = "Qwen/Qwen3.5-4B"

    rerank_top_n: int = 20
    reranker_enabled: bool = True
    llm_max_new_tokens: int = 512
