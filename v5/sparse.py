"""Generic BM25 sparse index helpers for V5."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from v5.normalize import char_ngrams, tokenize_words

Tokenizer = Callable[[str], list[str]]


def word_tokenizer(text: str) -> list[str]:
    """Tokenize words for sparse lexical retrieval."""
    return tokenize_words(text)


def char_trigram_tokenizer(text: str) -> list[str]:
    """Tokenize char trigrams for typo-tolerant sparse retrieval."""
    return char_ngrams(text, n=3)


class SparseBM25:
    """BM25 implementation parameterized by a tokenizer."""

    def __init__(self, tokenizer: Tokenizer, k1: float = 1.5, b: float = 0.75) -> None:
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: dict[int, float] = {}
        self.avg_dl: float = 1.0
        self.n_docs: int = 0

    def fit(self, docs: Sequence[str]) -> None:
        """Fit BM25 on a sequence of documents."""
        self.n_docs = len(docs)
        df: Counter[str] = Counter()
        lengths: list[int] = []

        for doc in docs:
            tokens = self.tokenizer(doc)
            lengths.append(len(tokens))
            for token in set(tokens):
                if token not in self.vocab:
                    self.vocab[token] = len(self.vocab)
                df[token] += 1

        self.avg_dl = float(np.mean(lengths)) if lengths else 1.0
        for token, freq in df.items():
            idx = self.vocab[token]
            self.idf[idx] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        """Encode one document into sparse vector format for Qdrant."""
        tokens = self.tokenizer(text)
        dl = len(tokens)
        tf = Counter(tokens)
        indices: list[int] = []
        values: list[float] = []

        for token, freq in tf.items():
            idx = self.vocab.get(token)
            if idx is None:
                continue
            idf = self.idf.get(idx, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avg_dl, 1e-9))
            score = idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)
            if score > 0:
                indices.append(idx)
                values.append(score)

        return indices, values

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        """Encode one query into sparse vector format for Qdrant."""
        seen: set[str] = set()
        indices: list[int] = []
        values: list[float] = []

        for token in self.tokenizer(text):
            idx = self.vocab.get(token)
            if idx is None or token in seen:
                continue
            seen.add(token)
            idf = self.idf.get(idx, 0.0)
            if idf > 0:
                indices.append(idx)
                values.append(idf)

        return indices, values
