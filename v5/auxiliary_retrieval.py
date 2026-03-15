"""Offline artifacts for auxiliary retrieval heads used by the V5 baseline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from loguru import logger
from tqdm.auto import tqdm

from v5.contracts import FragmentRecord, TrainQaExample, canonical_video_file, load_train_qa_examples
from v5.normalize import normalize_text
from v5.sparse import SparseBM25, char_trigram_tokenizer, word_tokenizer

if TYPE_CHECKING:
    from v5.text_encoder import TextEncoder

MEMORY_FIELD_NAMES = ("question_ru", "question_en", "answer_en", "question_answer")


@dataclass(frozen=True)
class MemoryDocument:
    """One query-level train example aggregated to a target video."""

    document_id: str
    question_id: str
    topic: str
    video_id: str
    question_ru: str = ""
    question_en: str = ""
    answer_en: str = ""
    question_answer_text: str = ""
    text: str = ""
    intervals_ms: tuple[tuple[int, int], ...] = ()


@dataclass
class MemoryArtifacts:
    """Persisted field-aware memory-retrieval state aligned with the fragment index."""

    documents: list[MemoryDocument]
    dense_vectors_by_field: dict[str, np.ndarray]
    word_bm25_by_field: dict[str, SparseBM25]
    char_bm25_by_field: dict[str, SparseBM25]
    exact_question_lookup: dict[str, list[int]]
    video_primary_topic: dict[str, str]


@dataclass
class OcrArtifacts:
    """OCR-only lexical retrieval state aligned with indexed fragments."""

    fragment_texts: list[str]
    word_bm25: SparseBM25
    char_bm25: SparseBM25


def discover_memory_ground_truth_path(corpus_root: str | None, configured_path: str | None) -> str | None:
    """Resolve the train QA path for the memory retriever."""
    if configured_path:
        path = Path(configured_path)
        return str(path) if path.exists() else None
    if corpus_root is None:
        return None
    candidate = Path(corpus_root) / "train" / "train_qa.csv"
    if candidate.exists():
        return str(candidate)
    return None


def discover_ocr_results_path(corpus_root: str | None, configured_path: str | None) -> str | None:
    """Resolve the OCR results parquet used by the lexical OCR branch."""
    if configured_path:
        path = Path(configured_path)
        return str(path) if path.exists() else None
    if corpus_root is None:
        return None

    root = Path(corpus_root)
    candidates = (
        root / "ocr_results.parquet",
        root.parent / "ocr_results.parquet",
        root.parent / "dataset" / "ocr_results.parquet",
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def prepare_memory_artifacts_runtime(artifacts: MemoryArtifacts) -> None:
    """Materialize BM25 runtime state after unpickling persisted memory artifacts."""
    _upgrade_memory_artifacts(artifacts)
    for field_name, bm25 in artifacts.word_bm25_by_field.items():
        bm25.prepare_runtime(_memory_field_texts(artifacts.documents, field_name))
    for field_name, bm25 in artifacts.char_bm25_by_field.items():
        bm25.prepare_runtime(_memory_field_texts(artifacts.documents, field_name))


def prepare_ocr_artifacts_runtime(artifacts: OcrArtifacts) -> None:
    """Materialize BM25 runtime state after unpickling persisted OCR artifacts."""
    artifacts.word_bm25.prepare_runtime(artifacts.fragment_texts)
    artifacts.char_bm25.prepare_runtime(artifacts.fragment_texts)


def build_memory_artifacts(
    ground_truth_path: str,
    text_encoder: TextEncoder,
    *,
    show_progress: bool,
) -> MemoryArtifacts | None:
    """Build dense + sparse field-aware memory artifacts from train QA annotations."""
    examples = load_train_qa_examples(ground_truth_path)
    if not examples:
        logger.warning("memory retriever disabled: no train QA examples found in {}", ground_truth_path)
        return None

    documents = _build_memory_documents(examples)
    if not documents:
        logger.warning("memory retriever disabled: no aggregated train QA documents built from {}", ground_truth_path)
        return None

    dense_vectors_by_field: dict[str, np.ndarray] = {}
    word_bm25_by_field: dict[str, SparseBM25] = {}
    char_bm25_by_field: dict[str, SparseBM25] = {}
    for field_name in MEMORY_FIELD_NAMES:
        texts = _memory_field_texts(documents, field_name)
        dense_vectors_by_field[field_name] = text_encoder.encode_documents(texts)

        word_bm25 = SparseBM25(word_tokenizer)
        word_bm25.fit(texts)
        word_bm25_by_field[field_name] = word_bm25

        char_bm25 = SparseBM25(char_trigram_tokenizer)
        char_bm25.fit(texts)
        char_bm25_by_field[field_name] = char_bm25

    exact_question_lookup: defaultdict[str, list[int]] = defaultdict(list)
    for index, document in enumerate(documents):
        for text in (document.question_ru, document.question_en):
            normalized = normalize_text(text)
            if normalized:
                exact_question_lookup[normalized].append(index)

    video_topics: dict[str, Counter[str]] = defaultdict(Counter)
    for document in documents:
        video_topics[document.video_id][document.topic] += 1
    video_primary_topic = {
        video_id: topic_counts.most_common(1)[0][0] for video_id, topic_counts in video_topics.items() if topic_counts
    }

    logger.info(
        "memory artifacts: {} docs, fields={}, exact_keys={}",
        len(documents),
        ",".join(MEMORY_FIELD_NAMES),
        len(exact_question_lookup),
    )
    del show_progress
    return MemoryArtifacts(
        documents=documents,
        dense_vectors_by_field=dense_vectors_by_field,
        word_bm25_by_field=word_bm25_by_field,
        char_bm25_by_field=char_bm25_by_field,
        exact_question_lookup=dict(exact_question_lookup),
        video_primary_topic=video_primary_topic,
    )


def build_ocr_artifacts(
    ocr_results_path: str,
    fragments: list[FragmentRecord],
    *,
    show_progress: bool,
) -> OcrArtifacts | None:
    """Build OCR-only lexical artifacts aligned with indexed fragments."""
    path = Path(ocr_results_path)
    if not path.exists():
        logger.warning("ocr lexical branch disabled: {} does not exist", ocr_results_path)
        return None

    rows = pl.read_parquet(path).select("video_id", "start_ms", "end_ms", "text").to_dicts()
    if not rows:
        logger.warning("ocr lexical branch disabled: no OCR rows found in {}", ocr_results_path)
        return None

    ocr_by_video: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for row in rows:
        text = str(row.get("text") or "").strip()
        video_id = str(row.get("video_id") or "").strip()
        if not text or not video_id:
            continue
        start_ms = int(row.get("start_ms") or 0)
        end_ms = int(row.get("end_ms") or 0)
        if end_ms <= start_ms:
            continue
        ocr_by_video[canonical_video_file(video_id)].append((start_ms, end_ms, text))

    fragment_texts: list[str] = []
    iterator = tqdm(
        fragments,
        desc="align ocr",
        unit="frag",
        disable=not show_progress,
    )
    for fragment in iterator:
        fragment_texts.append(_compose_fragment_ocr_text(fragment, ocr_by_video))

    word_bm25 = SparseBM25(word_tokenizer)
    word_bm25.fit(fragment_texts)
    char_bm25 = SparseBM25(char_trigram_tokenizer)
    char_bm25.fit(fragment_texts)
    logger.info(
        "ocr artifacts: {} fragments with OCR branch, word_vocab={}, char_vocab={}",
        sum(1 for text in fragment_texts if text),
        len(word_bm25.vocab),
        len(char_bm25.vocab),
    )
    return OcrArtifacts(fragment_texts=fragment_texts, word_bm25=word_bm25, char_bm25=char_bm25)


def _build_memory_documents(examples: list[TrainQaExample]) -> list[MemoryDocument]:
    """Aggregate train rows into one query-level document per `(question_id, video)` pair."""
    grouped: dict[tuple[str, str], list[TrainQaExample]] = defaultdict(list)
    for example in examples:
        grouped[(example.question_id, canonical_video_file(example.video_file))].append(example)

    documents: list[MemoryDocument] = []
    for (question_id, video_id), group_examples in sorted(grouped.items()):
        first = group_examples[0]
        question_answer_text = _compose_memory_question_answer_text(first)
        text = _compose_memory_text(first)
        if not text:
            continue
        intervals_ms = tuple(
            sorted(
                {
                    (example.start_ms, example.end_ms)
                    for example in group_examples
                    if example.end_ms > example.start_ms
                }
            )
        )
        documents.append(
            MemoryDocument(
                document_id=f"{question_id}:{video_id}",
                question_id=question_id,
                topic=first.topic or "unknown",
                video_id=video_id,
                question_ru=first.question_ru.strip(),
                question_en=first.question_en.strip(),
                answer_en=first.answer_en.strip(),
                question_answer_text=question_answer_text,
                text=text,
                intervals_ms=intervals_ms,
            )
        )
    return documents


def _compose_memory_text(example: TrainQaExample) -> str:
    """Compose the legacy combined memory text."""
    parts: list[str] = []
    for value in (example.question_ru, example.question_en, example.answer_en):
        cleaned = value.strip()
        if cleaned and cleaned not in parts:
            parts.append(cleaned)
    return "\n".join(parts)


def _compose_memory_question_answer_text(example: TrainQaExample) -> str:
    """Compose the question-answer field used by the field-aware memory branch."""
    parts: list[str] = []
    for value in (example.question_en, example.answer_en):
        cleaned = value.strip()
        if cleaned:
            parts.append(cleaned)
    return "\n".join(parts)


def _memory_field_value(document: MemoryDocument, field_name: str) -> str:
    """Return one field-aligned text for the memory document."""
    if field_name == "question_ru":
        return document.question_ru
    if field_name == "question_en":
        return document.question_en
    if field_name == "answer_en":
        return document.answer_en
    if field_name == "question_answer":
        return document.question_answer_text or document.text
    msg = f"Unknown memory field: {field_name}"
    raise KeyError(msg)


def _memory_field_texts(documents: list[MemoryDocument], field_name: str) -> list[str]:
    """Materialize one field-aligned text list for sparse/dense encoders."""
    texts: list[str] = []
    for document in documents:
        value = _memory_field_value(document, field_name).strip()
        texts.append(value or "[no text]")
    return texts


def _upgrade_memory_artifacts(artifacts: MemoryArtifacts) -> None:
    """Upgrade legacy pickled memory artifacts in-place."""
    for document in artifacts.documents:
        if not hasattr(document, "question_ru"):
            object.__setattr__(document, "question_ru", "")
        if not hasattr(document, "question_en"):
            object.__setattr__(document, "question_en", str(getattr(document, "text", "")))
        if not hasattr(document, "answer_en"):
            object.__setattr__(document, "answer_en", "")
        if not hasattr(document, "question_answer_text"):
            object.__setattr__(document, "question_answer_text", str(getattr(document, "text", "")))
        if not hasattr(document, "intervals_ms"):
            object.__setattr__(document, "intervals_ms", ())

    if not hasattr(artifacts, "dense_vectors_by_field"):
        legacy_vectors = getattr(artifacts, "dense_vectors", np.zeros((len(artifacts.documents), 0), dtype=np.float32))
        artifacts.dense_vectors_by_field = {"question_answer": legacy_vectors}
    if not hasattr(artifacts, "word_bm25_by_field"):
        artifacts.word_bm25_by_field = {}
    if not hasattr(artifacts, "char_bm25_by_field"):
        legacy_char_bm25 = getattr(artifacts, "char_bm25", None)
        artifacts.char_bm25_by_field = {"question_answer": legacy_char_bm25} if legacy_char_bm25 is not None else {}
    if not hasattr(artifacts, "exact_question_lookup"):
        exact_question_lookup: defaultdict[str, list[int]] = defaultdict(list)
        for index, document in enumerate(artifacts.documents):
            for text in (document.question_ru, document.question_en):
                normalized = normalize_text(text)
                if normalized:
                    exact_question_lookup[normalized].append(index)
        artifacts.exact_question_lookup = dict(exact_question_lookup)


def _compose_fragment_ocr_text(
    fragment: FragmentRecord,
    ocr_by_video: dict[str, list[tuple[int, int, str]]],
) -> str:
    """Join OCR snippets that overlap the fragment interval."""
    spans = ocr_by_video.get(canonical_video_file(fragment.video_file), [])
    if not spans:
        return ""

    seen: set[str] = set()
    parts: list[str] = []
    for start_ms, end_ms, text in spans:
        if end_ms <= fragment.start_ms or start_ms >= fragment.end_ms:
            continue
        normalized_text = text.strip()
        if not normalized_text or normalized_text in seen:
            continue
        seen.add(normalized_text)
        parts.append(normalized_text)
        if len(parts) >= 8:
            break
    return " ".join(parts)
