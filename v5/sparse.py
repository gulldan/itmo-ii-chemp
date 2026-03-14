"""Generic BM25 sparse index helpers for V5."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from heapq import nlargest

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
        self.doc_lengths: np.ndarray = np.array([], dtype=np.int32)
        self.postings: dict[int, list[tuple[int, int]]] = {}

    def __getstate__(self) -> dict[str, object]:
        """Drop runtime-only postings from pickle payloads."""
        state = self.__dict__.copy()
        state["doc_lengths"] = np.array([], dtype=np.int32)
        state["postings"] = {}
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore persisted state with empty runtime caches."""
        self.__dict__.update(state)
        if "doc_lengths" not in self.__dict__:
            self.doc_lengths = np.array([], dtype=np.int32)
        if "postings" not in self.__dict__:
            self.postings = {}

    def fit(self, docs: Sequence[str]) -> None:
        """Fit BM25 on a sequence of documents."""
        self.n_docs = len(docs)
        df: Counter[str] = Counter()
        doc_term_counts: list[tuple[int, Counter[str]]] = []

        for doc_index, doc in enumerate(docs):
            tokens = self.tokenizer(doc)
            tf = Counter(tokens)
            doc_term_counts.append((doc_index, tf))
            for token in tf:
                if token not in self.vocab:
                    self.vocab[token] = len(self.vocab)
                df[token] += 1

        self.avg_dl = float(np.mean([sum(tf.values()) for _, tf in doc_term_counts])) if doc_term_counts else 1.0
        for token, freq in df.items():
            idx = self.vocab[token]
            self.idf[idx] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        self._build_runtime(doc_term_counts)

    def prepare_runtime(self, docs: Sequence[str]) -> None:
        """Build transient postings/doc-length caches for fast in-memory search."""
        doc_term_counts = [(doc_index, Counter(self.tokenizer(doc))) for doc_index, doc in enumerate(docs)]
        self.n_docs = len(docs)
        self.avg_dl = float(np.mean([sum(tf.values()) for _, tf in doc_term_counts])) if doc_term_counts else 1.0
        self._build_runtime(doc_term_counts)

    def _build_runtime(self, doc_term_counts: Sequence[tuple[int, Counter[str]]]) -> None:
        """Materialize runtime postings from token counts."""
        self.doc_lengths = np.zeros(len(doc_term_counts), dtype=np.int32)
        self.postings = {}
        for doc_index, tf in doc_term_counts:
            self.doc_lengths[doc_index] = int(sum(tf.values()))
            for token, freq in tf.items():
                idx = self.vocab.get(token)
                if idx is None:
                    continue
                self.postings.setdefault(idx, []).append((doc_index, int(freq)))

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

    def score_text(self, query: str, document: str) -> float:
        """Score one raw document text against a raw query with fitted BM25 statistics.

        Args:
            query: Raw query text.
            document: Raw document text.

        Returns:
            BM25 score using the tokenizer and corpus statistics fitted earlier.
        """
        query_tokens = self.tokenizer(query)
        doc_tokens = self.tokenizer(document)
        if not query_tokens or not doc_tokens:
            return 0.0

        doc_len = len(doc_tokens)
        tf = Counter(doc_tokens)
        score = 0.0
        seen: set[str] = set()

        for token in query_tokens:
            if token in seen:
                continue
            seen.add(token)
            idx = self.vocab.get(token)
            freq = tf.get(token, 0)
            if idx is None or freq <= 0:
                continue

            idf = self.idf.get(idx, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * doc_len / max(self.avg_dl, 1e-9))
            score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)

        return float(score)

    def top_k_search(
        self,
        query: str,
        limit: int,
        *,
        allowed_doc_indexes: Sequence[int] | None = None,
    ) -> list[tuple[int, float]]:
        """Return the best BM25-scored document ids for the given query.

        Args:
            query: Raw query text.
            limit: Number of results to keep.
            allowed_doc_indexes: Optional subset restriction for localized search.

        Returns:
            Ranked ``(doc_index, score)`` pairs.
        """
        if limit <= 0:
            return []
        if self.doc_lengths.size == 0 or not self.postings:
            return []

        allowed = set(allowed_doc_indexes) if allowed_doc_indexes is not None else None
        scores: dict[int, float] = {}
        seen: set[str] = set()

        for token in self.tokenizer(query):
            if token in seen:
                continue
            seen.add(token)
            token_index = self.vocab.get(token)
            if token_index is None:
                continue

            idf = self.idf.get(token_index, 0.0)
            if idf <= 0:
                continue

            for doc_index, freq in self.postings.get(token_index, ()):
                if allowed is not None and doc_index not in allowed:
                    continue
                doc_len = int(self.doc_lengths[doc_index]) if doc_index < len(self.doc_lengths) else 0
                denom = freq + self.k1 * (1 - self.b + self.b * doc_len / max(self.avg_dl, 1e-9))
                contribution = idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)
                scores[doc_index] = scores.get(doc_index, 0.0) + contribution

        if not scores:
            return []

        top_hits = nlargest(limit, scores.items(), key=lambda item: item[1])
        return [(doc_index, float(score)) for doc_index, score in top_hits]
