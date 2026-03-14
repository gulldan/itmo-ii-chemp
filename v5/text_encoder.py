"""Text encoding stage for the V5 baseline."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer

from v5.contracts import TextDevice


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


def resolve_query_prompt_name(model_name: str, configured_prompt_name: str | None = None) -> str | None:
    """Resolve the sentence-transformers prompt name used for queries."""
    if configured_prompt_name is not None:
        return configured_prompt_name
    normalized_name = model_name.strip().lower()
    if "qwen3-embedding" in normalized_name:
        return "query"
    return None


def prepare_query_inputs(
    queries: Sequence[str],
    *,
    query_prompt_name: str | None,
) -> list[str]:
    """Prepare query texts and encode kwargs for the active embedding model."""
    if query_prompt_name:
        return list(queries)
    prompts = [f"Instruct: Retrieve the most relevant video fragment.\nQuery: {query}" for query in queries]
    return prompts


class TextEncoder:
    """Wrap sentence-transformers for V5 document and query embeddings."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base",
        *,
        local_files_only: bool = True,
        trust_remote_code: bool = False,
        query_prompt_name: str | None = None,
        encode_batch_size: int = 64,
        max_seq_length: int | None = None,
        text_device: TextDevice = "auto",
    ) -> None:
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.device = resolve_text_device(text_device)
        self.query_prompt_name = resolve_query_prompt_name(model_name, query_prompt_name)
        self.encode_batch_size = encode_batch_size
        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        self.model.to(self.device)
        if max_seq_length is not None:
            self.model.max_seq_length = max_seq_length
        self.dim = int(self.model.get_sentence_embedding_dimension())  # type: ignore[arg-type]
        logger.info("TextEncoder initialized: model={}, device={}", model_name, self.device)

    def encode_documents(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        """Encode corpus documents into normalized embeddings.

        Args:
            texts: Corpus texts to encode.
            batch_size: Optional batch size override for the encoder backend.

        Returns:
            A two-dimensional array of normalized embeddings.
        """
        effective_batch_size = self.encode_batch_size if batch_size is None else batch_size
        vectors = self.model.encode(
            list(texts),
            batch_size=effective_batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single retrieval query with the active model-specific prompt.

        Args:
            query: Query text to encode.

        Returns:
            A normalized embedding vector.
        """
        query_inputs = prepare_query_inputs([query], query_prompt_name=self.query_prompt_name)
        if self.query_prompt_name is None:
            vector = self.model.encode(query_inputs[0], normalize_embeddings=True, show_progress_bar=False)
        else:
            vector = self.model.encode(
                query_inputs[0],
                prompt_name=self.query_prompt_name,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return np.asarray(vector, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Encode multiple queries with the active model-specific prompt.

        Args:
            queries: Query texts to encode.

        Returns:
            A two-dimensional array of normalized query embeddings.
        """
        query_inputs = prepare_query_inputs(queries, query_prompt_name=self.query_prompt_name)
        if self.query_prompt_name is None:
            vectors = self.model.encode(query_inputs, normalize_embeddings=True, show_progress_bar=False)
        else:
            vectors = self.model.encode(
                query_inputs,
                prompt_name=self.query_prompt_name,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return np.atleast_2d(np.asarray(vectors, dtype=np.float32))
