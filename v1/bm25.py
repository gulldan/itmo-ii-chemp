"""Minimal BM25 for Qdrant sparse vectors."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

import numpy as np


class SimpleBM25:
    """Minimal BM25 implementation producing sparse vectors for Qdrant.

    Attributes:
        k1: TF saturation parameter.
        b: Document length normalization parameter.
        vocab: Token -> index mapping.
        idf: Index -> IDF weight.
        avg_dl: Average document length.
        n_docs: Number of documents.
    """

    _RE = re.compile(r"[\w]+")

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: dict[int, float] = {}
        self.avg_dl: float = 1.0
        self.n_docs: int = 0

    def _tok(self, text: str) -> list[str]:
        return [t for t in self._RE.findall(text.lower()) if len(t) > 1]

    def fit(self, docs: Sequence[str]) -> None:
        """Fit BM25 on a corpus.

        Args:
            docs: Document texts.
        """
        self.n_docs = len(docs)
        df: Counter[str] = Counter()
        lens: list[int] = []
        for doc in docs:
            tokens = self._tok(doc)
            lens.append(len(tokens))
            for t in set(tokens):
                if t not in self.vocab:
                    self.vocab[t] = len(self.vocab)
                df[t] += 1
        self.avg_dl = float(np.mean(lens)) if lens else 1.0
        for t, d in df.items():
            self.idf[self.vocab[t]] = math.log((self.n_docs - d + 0.5) / (d + 0.5) + 1)
        print(f"BM25: {self.n_docs} docs, {len(self.vocab)} terms")

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        """Produce a sparse vector for a document.

        Args:
            text: Document text.

        Returns:
            ``(indices, values)`` for Qdrant.
        """
        tokens = self._tok(text)
        dl = len(tokens)
        tf = Counter(tokens)
        idx: list[int] = []
        val: list[float] = []
        for t, freq in tf.items():
            if t not in self.vocab:
                continue
            ix = self.vocab[t]
            idf = self.idf.get(ix, 0.0)
            score = idf * (freq * (self.k1 + 1)) / (freq + self.k1 * (1 - self.b + self.b * dl / self.avg_dl))
            if score > 0:
                idx.append(ix)
                val.append(score)
        return idx, val

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        """Produce a sparse vector for a query (IDF weights).

        Args:
            text: Query text.

        Returns:
            ``(indices, values)``.
        """
        seen: set[str] = set()
        idx: list[int] = []
        val: list[float] = []
        for t in self._tok(text):
            if t in self.vocab and t not in seen:
                seen.add(t)
                ix = self.vocab[t]
                idf = self.idf.get(ix, 0.0)
                if idf > 0:
                    idx.append(ix)
                    val.append(idf)
        return idx, val
