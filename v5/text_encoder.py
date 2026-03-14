"""Text encoding stage for the V5 baseline."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer

from v5.contracts import TextDevice

DEFAULT_QWEN3_QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


def can_use_cuda() -> bool:
    """Check CUDA usability more robustly than ``torch.cuda.is_available()`` alone."""
    try:
        if torch.cuda.is_available():
            return True
    except Exception as exc:
        logger.warning("torch.cuda.is_available() failed during device probe: {}", exc)

    try:
        probe = torch.empty(1, device="cuda")
        del probe
        return True
    except Exception:
        return False


def resolve_text_device(requested_device: TextDevice) -> str:
    """Resolve the runtime device for the dense encoder.

    Args:
        requested_device: User-selected device mode.

    Returns:
        Concrete device string passed to sentence-transformers.

    Raises:
        RuntimeError: If CUDA was explicitly requested but is unavailable.
    """
    if requested_device == "auto":
        return "cuda" if can_use_cuda() else "cpu"
    if requested_device == "cuda":
        if can_use_cuda():
            return "cuda"
        msg = (
            "CUDA was requested via --text-device cuda, but torch.cuda.is_available() is False. "
            f"torch.version.cuda={torch.version.cuda!r}"
        )
        raise RuntimeError(msg)
    return "cpu"


def resolve_vllm_text_device(requested_device: TextDevice) -> str:
    """Resolve the runtime device for the vLLM backend without touching CUDA eagerly."""
    if requested_device == "cpu":
        msg = "The vLLM text encoder backend does not support --text-device cpu."
        raise RuntimeError(msg)
    return "cuda"


def resolve_query_prompt_name(model_name: str, configured_prompt_name: str | None = None) -> str | None:
    """Resolve the sentence-transformers prompt name used for queries."""
    if configured_prompt_name is not None:
        return configured_prompt_name
    normalized_name = model_name.strip().lower()
    if "qwen3-embedding" in normalized_name:
        return "query"
    return None


def _load_local_sentence_transformer_prompts(model_name: str) -> dict[str, str]:
    """Load sentence-transformers prompt definitions from a local model directory."""
    config_path = Path(model_name) / "config_sentence_transformers.json"
    if not config_path.is_file():
        return {}
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("failed to read sentence-transformers prompt config {}: {}", config_path, exc)
        return {}
    prompts = payload.get("prompts")
    if not isinstance(prompts, dict):
        return {}
    return {key: value for key, value in prompts.items() if isinstance(key, str) and isinstance(value, str)}


def resolve_query_prompt_text(model_name: str, configured_prompt_name: str | None = None) -> str | None:
    """Resolve the textual query prompt prefix for non-sentence-transformers backends."""
    prompt_name = resolve_query_prompt_name(model_name, configured_prompt_name)
    if prompt_name is None:
        return None
    prompts = _load_local_sentence_transformer_prompts(model_name)
    if prompt_name in prompts:
        return prompts[prompt_name]
    normalized_name = model_name.strip().lower()
    if "qwen3-embedding" in normalized_name and prompt_name == "query":
        return DEFAULT_QWEN3_QUERY_PROMPT
    return None


def prepare_query_inputs(
    queries: Sequence[str],
    *,
    query_prompt_name: str | None,
    query_prompt_text: str | None = None,
) -> list[str]:
    """Prepare query texts and encode kwargs for the active embedding model."""
    if query_prompt_text:
        return [f"{query_prompt_text}{query}" for query in queries]
    if query_prompt_name:
        return list(queries)
    prompts = [f"Instruct: Retrieve the most relevant video fragment.\nQuery: {query}" for query in queries]
    return prompts


def _normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D embedding matrix."""
    if vectors.size == 0:
        return vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vectors / norms).astype(np.float32, copy=False)


class _VllmEmbeddingBackend:
    """Embed texts through vLLM pooling models."""

    def __init__(
        self,
        model_name: str,
        *,
        trust_remote_code: bool,
        gpu_memory_utilization: float,
        tensor_parallel_size: int,
        max_seq_length: int | None,
        device: str,
    ) -> None:
        if device != "cuda":
            msg = "The vLLM text encoder backend currently requires CUDA."
            raise RuntimeError(msg)
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        try:
            llm_cls = importlib.import_module("vllm").LLM
        except ImportError as exc:
            msg = "vLLM is not installed. Run `uv sync --extra vllm` before using --text-encoder-backend vllm."
            raise RuntimeError(msg) from exc

        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "runner": "pooling",
            "convert": "embed",
            "trust_remote_code": trust_remote_code,
            "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": tensor_parallel_size,
        }
        if max_seq_length is not None:
            llm_kwargs["max_model_len"] = max_seq_length
        self._max_seq_length = max_seq_length
        self._llm = llm_cls(**llm_kwargs)

    def encode(self, texts: Sequence[str], *, batch_size: int) -> np.ndarray:
        """Encode texts through vLLM in explicit chunks to cap peak memory."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors: list[np.ndarray] = []
        effective_batch_size = max(1, batch_size)
        for start in range(0, len(texts), effective_batch_size):
            chunk = list(texts[start : start + effective_batch_size])
            tokenization_kwargs: dict[str, Any] | None = None
            if self._max_seq_length is not None:
                tokenization_kwargs = {
                    "truncation": True,
                    "max_length": self._max_seq_length,
                }
            outputs = self._llm.embed(chunk, use_tqdm=False, tokenization_kwargs=tokenization_kwargs)
            for output in outputs:
                embedding = getattr(output.outputs, "embedding", None)
                if embedding is None:
                    pooled = getattr(output.outputs, "data", None)
                    if pooled is None:
                        msg = "vLLM embed output did not contain an embedding vector."
                        raise RuntimeError(msg)
                    if hasattr(pooled, "detach"):
                        pooled = pooled.detach().cpu().numpy()
                    embedding = pooled
                vectors.append(np.asarray(embedding, dtype=np.float32))
        return _normalize_embeddings(np.vstack(vectors))


class TextEncoder:
    """Wrap sentence-transformers for V5 document and query embeddings."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base",
        *,
        backend: str = "sentence_transformers",
        local_files_only: bool = True,
        trust_remote_code: bool = False,
        query_prompt_name: str | None = None,
        encode_batch_size: int = 64,
        max_seq_length: int | None = None,
        text_device: TextDevice = "auto",
        vllm_gpu_memory_utilization: float = 0.9,
        vllm_tensor_parallel_size: int = 1,
    ) -> None:
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.backend = backend
        if backend == "vllm":
            self.device = resolve_vllm_text_device(text_device)
        else:
            self.device = resolve_text_device(text_device)
        self.query_prompt_name = resolve_query_prompt_name(model_name, query_prompt_name)
        self.query_prompt_text = resolve_query_prompt_text(model_name, query_prompt_name)
        self.encode_batch_size = encode_batch_size
        self.dim = 0
        self.model: SentenceTransformer | _VllmEmbeddingBackend
        if backend == "sentence_transformers":
            model = SentenceTransformer(
                model_name,
                device=self.device,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            )
            model.to(self.device)
            if max_seq_length is not None:
                model.max_seq_length = max_seq_length
            self.model = model
            self.dim = int(model.get_sentence_embedding_dimension())  # type: ignore[arg-type]
        elif backend == "vllm":
            self.model = _VllmEmbeddingBackend(
                model_name,
                trust_remote_code=trust_remote_code,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
                tensor_parallel_size=vllm_tensor_parallel_size,
                max_seq_length=max_seq_length,
                device=self.device,
            )
        else:
            msg = f"Unsupported text encoder backend: {backend}"
            raise ValueError(msg)
        logger.info("TextEncoder initialized: model={}, backend={}, device={}", model_name, backend, self.device)

    def encode_documents(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        """Encode corpus documents into normalized embeddings.

        Args:
            texts: Corpus texts to encode.
            batch_size: Optional batch size override for the encoder backend.

        Returns:
            A two-dimensional array of normalized embeddings.
        """
        effective_batch_size = self.encode_batch_size if batch_size is None else batch_size
        if self.backend == "sentence_transformers":
            model = self.model
            if not isinstance(model, SentenceTransformer):
                msg = "Sentence-transformers backend is not initialized correctly."
                raise RuntimeError(msg)
            vectors = model.encode(
                list(texts),
                batch_size=effective_batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            return np.asarray(vectors, dtype=np.float32)
        model = self.model
        if not isinstance(model, _VllmEmbeddingBackend):
            msg = "vLLM backend is not initialized correctly."
            raise TypeError(msg)
        vectors = model.encode(texts, batch_size=effective_batch_size)
        if vectors.size != 0:
            self.dim = int(vectors.shape[1])
        return vectors

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single retrieval query with the active model-specific prompt.

        Args:
            query: Query text to encode.

        Returns:
            A normalized embedding vector.
        """
        return self.encode_queries([query])[0]

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Encode multiple queries with the active model-specific prompt.

        Args:
            queries: Query texts to encode.

        Returns:
            A two-dimensional array of normalized query embeddings.
        """
        if self.backend == "sentence_transformers":
            query_inputs = prepare_query_inputs(queries, query_prompt_name=self.query_prompt_name)
            model = self.model
            if not isinstance(model, SentenceTransformer):
                msg = "Sentence-transformers backend is not initialized correctly."
                raise RuntimeError(msg)
            if self.query_prompt_name is None:
                vectors = model.encode(query_inputs, normalize_embeddings=True, show_progress_bar=False)
            else:
                vectors = model.encode(
                    query_inputs,
                    prompt_name=self.query_prompt_name,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            return np.atleast_2d(np.asarray(vectors, dtype=np.float32))

        query_inputs = prepare_query_inputs(
            queries,
            query_prompt_name=self.query_prompt_name,
            query_prompt_text=self.query_prompt_text,
        )
        model = self.model
        if not isinstance(model, _VllmEmbeddingBackend):
            msg = "vLLM backend is not initialized correctly."
            raise TypeError(msg)
        vectors = model.encode(query_inputs, batch_size=self.encode_batch_size)
        if vectors.size != 0:
            self.dim = int(vectors.shape[1])
        return np.atleast_2d(vectors)
