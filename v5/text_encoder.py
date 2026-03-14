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


class TextEncoder:
    """Wrap sentence-transformers for V5 document and query embeddings."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base",
        *,
        local_files_only: bool = True,
        text_device: TextDevice = "auto",
    ) -> None:
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.device = resolve_text_device(text_device)
        self.model = SentenceTransformer(model_name, device=self.device, local_files_only=local_files_only)
        self.model.to(self.device)
        self.dim = int(self.model.get_sentence_embedding_dimension())  # type: ignore[arg-type]
        logger.info("TextEncoder initialized: model={}, device={}", model_name, self.device)

    def encode_documents(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode corpus documents into normalized embeddings.

        Args:
            texts: Corpus texts to encode.
            batch_size: Batch size for the encoder backend.

        Returns:
            A two-dimensional array of normalized embeddings.
        """
        vectors = self.model.encode(list(texts), batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single retrieval query with the E5 instruction prefix.

        Args:
            query: Query text to encode.

        Returns:
            A normalized embedding vector.
        """
        prompt = f"Instruct: Retrieve the most relevant video fragment.\nQuery: {query}"
        vector = self.model.encode(prompt, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vector, dtype=np.float32)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Encode multiple queries with the same retrieval prompt.

        Args:
            queries: Query texts to encode.

        Returns:
            A two-dimensional array of normalized query embeddings.
        """
        prompts = [f"Instruct: Retrieve the most relevant video fragment.\nQuery: {query}" for query in queries]
        vectors = self.model.encode(prompts, normalize_embeddings=True, show_progress_bar=False)
        return np.atleast_2d(np.asarray(vectors, dtype=np.float32))
