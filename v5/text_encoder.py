"""Text encoding stage for the V5 baseline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


class TextEncoder:
    """Wrap sentence-transformers for V5 document and query embeddings."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base") -> None:
        self.model = SentenceTransformer(model_name, device=DEVICE)
        self.dim = int(self.model.get_sentence_embedding_dimension())  # type: ignore[arg-type]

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
