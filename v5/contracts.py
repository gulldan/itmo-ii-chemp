"""Data contracts and loaders for the V5 baseline."""

from __future__ import annotations

import csv
import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, cast

from v5.subtitle_io import parse_srt, parse_vtt

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
TRANSCRIPT_EXTENSIONS = (".srt", ".vtt", ".csv", ".json", ".jsonl", ".parquet")
FULL_VIDEO_TRANSCRIPT_TARGET_CHARS = 240
FULL_VIDEO_TRANSCRIPT_MIN_CHARS = 80
FULL_VIDEO_TRANSCRIPT_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
type AsrLanguage = Literal["ru", "en", "unknown"]
type AsrBackend = Literal["gigaam_v3", "parakeet_tdt_0_6b_v2"]
type TranscriptStrategy = Literal["prefer_asr", "manifest", "asr_only"]
type AsrSelectionStrategy = Literal["by_language_hint", "default_backend"]
type RetrievalBackend = Literal["dense_flat", "qdrant_hybrid"]
type FragmentGenerationStrategy = Literal["fixed_windows", "multi_scale_windows", "legacy_spans"]
type DenseSearchStrategy = Literal["fragment_only", "scene_then_fragment"]
type TextDevice = Literal["auto", "cuda", "cpu"]
type TextEncoderBackend = Literal["sentence_transformers", "vllm", "vllm_multimodal"]


@dataclass
class SubtitleEntry:
    """Timestamped transcript segment.

    Attributes:
        start_ms: Start timestamp in milliseconds.
        end_ms: End timestamp in milliseconds.
        text: Raw transcript text for the segment.
    """

    start_ms: int
    end_ms: int
    text: str


@dataclass
class VideoAsset:
    """Input item for corpus indexing.

    Attributes:
        video_file: Public file name used in submissions.
        video_path: Absolute path to the local video file, if available.
        transcript_path: Absolute path to a prepared transcript file, if available.
        transcript_entries: Preloaded transcript entries for the asset, if available.
        language_hint: Optional language hint used for ASR backend routing.
        asr_backend_hint: Optional explicit ASR backend override.
    """

    video_file: str
    video_path: str | None = None
    transcript_path: str | None = None
    transcript_entries: list[SubtitleEntry] | None = None
    language_hint: AsrLanguage | None = None
    asr_backend_hint: AsrBackend | None = None


@dataclass
class SceneRecord:
    """Coarse video-level grouping kept for compatibility and debugging.

    Attributes:
        scene_id: Stable scene identifier.
        title_id: Stable title-level identifier derived from the file name.
        video_file: Public file name used in submissions.
        start_ms: Scene start timestamp in milliseconds.
        end_ms: Scene end timestamp in milliseconds.
        keyframe_paths: Reserved for future extensions; empty in the current baseline.
        subtitle_text: Concatenated transcript text for the whole video item.
        ocr_text: Reserved for future extensions; empty in the current baseline.
        transcript_entries: Source transcript entries used to build fragments.
    """

    scene_id: str
    title_id: str
    video_file: str
    start_ms: int
    end_ms: int
    keyframe_paths: list[str] = field(default_factory=list)
    subtitle_text: str = ""
    ocr_text: str = ""
    transcript_entries: list[SubtitleEntry] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        """Scene duration in seconds."""
        return (self.end_ms - self.start_ms) / 1000.0

    @property
    def scene_text(self) -> str:
        """Combined searchable text for the scene."""
        parts = [part for part in (self.subtitle_text, self.ocr_text) if part.strip()]
        return " ".join(parts)


@dataclass
class FragmentRecord:
    """Fragment-level candidate used for final top-5 submission.

    Attributes:
        fragment_id: Stable fragment identifier.
        scene_id: Parent scene identifier.
        video_file: Public file name used in submissions.
        start_ms: Fragment start timestamp in milliseconds.
        end_ms: Fragment end timestamp in milliseconds.
        text: Searchable text assigned to the fragment.
        keyframe_paths: Reserved for future extensions; empty in the current baseline.
    """

    fragment_id: str
    scene_id: str
    video_file: str
    start_ms: int
    end_ms: int
    text: str
    keyframe_paths: list[str] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        """Fragment duration in seconds."""
        return (self.end_ms - self.start_ms) / 1000.0

    @property
    def fragment_text(self) -> str:
        """Searchable fragment text."""
        return self.text.strip()


@dataclass
class QueryEntry:
    """Hackathon query entry.

    Attributes:
        entry_id: Stable query identifier from the dataset.
        query: User-facing natural language query.
        id_column: Original identifier column name used by the source dataset.
    """

    entry_id: str
    query: str
    id_column: str = "entry_id"


@dataclass
class RelevantFragment:
    """Ground-truth fragment for one query.

    Attributes:
        video_file: Ground-truth video file.
        start_ms: Ground-truth fragment start timestamp in milliseconds.
        end_ms: Ground-truth fragment end timestamp in milliseconds.
    """

    video_file: str
    start_ms: int
    end_ms: int


@dataclass
class QueryJudgement:
    """Ground-truth entry with one or more relevant fragments.

    Attributes:
        entry_id: Stable query identifier.
        query: Query text.
        relevant_fragments: One or more acceptable target fragments.
    """

    entry_id: str
    query: str
    relevant_fragments: list[RelevantFragment]


@dataclass(frozen=True)
class TrainQaExample:
    """Annotated train-set example used by memory/topic retrieval branches.

    Attributes:
        question_id: Stable training question identifier.
        topic: Topic label attached to the train example.
        question_ru: Russian phrasing of the question, if present.
        question_en: English phrasing of the question, if present.
        answer_en: English answer text, if present.
        video_file: Ground-truth video identifier from the annotation file.
        start_ms: Ground-truth fragment start timestamp in milliseconds.
        end_ms: Ground-truth fragment end timestamp in milliseconds.
    """

    question_id: str
    topic: str
    question_ru: str
    question_en: str
    answer_en: str
    video_file: str
    start_ms: int
    end_ms: int


@dataclass
class SearchHit:
    """Typed search result used across retrieval, metrics, and submission code.

    Attributes:
        video_file: Public file name used in submissions.
        start_ms: Fragment start timestamp in milliseconds.
        end_ms: Fragment end timestamp in milliseconds.
        score: Final ranking score.
        fragment_id: Stable fragment identifier.
        scene_id: Parent scene identifier.
        text: Fragment text.
        duration_sec: Fragment duration in seconds.
        start_fmt: Human-readable start timestamp.
        end_fmt: Human-readable end timestamp.
        query_variant: Query variant that produced the best hit.
        base_rank_score: Optional score derived from the initial fused ranking.
        scene_score: Optional dense similarity score from the parent scene.
        semantic_score: Optional dense similarity score from secondary reranking.
        lexical_score: Optional lexical similarity score from secondary reranking.
        cross_encoder_score: Optional score from an external pairwise reranker.
        memory_question: Optional matched train question used as memory evidence.
        memory_answer: Optional matched train answer used as bridge/rerank evidence.
        memory_match_type: Optional memory fast-path label such as exact or near-duplicate.
        ocr_text: Optional OCR evidence aligned with the fragment.
        topic_name: Optional topic attached to the best supporting evidence.
        source_bucket: Optional coarse bucket used by bucket-aware weighting.
        segment_score: Optional segment-aware rerank score.
        learned_fusion_score: Optional learned fusion score.
    """

    video_file: str
    start_ms: int
    end_ms: int
    score: float = 0.0
    fragment_id: str = ""
    scene_id: str = ""
    text: str = ""
    duration_sec: float = 0.0
    start_fmt: str = ""
    end_fmt: str = ""
    query_variant: str = ""
    base_rank_score: float = 0.0
    scene_score: float = 0.0
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    cross_encoder_score: float = 0.0
    memory_question: str = ""
    memory_answer: str = ""
    memory_match_type: str = ""
    ocr_text: str = ""
    topic_name: str = ""
    source_bucket: str = ""
    segment_score: float = 0.0
    learned_fusion_score: float = 0.0


def _resolve_path(base_dir: Path, value: object | None) -> str | None:
    """Resolve a possibly relative manifest path against the manifest directory."""
    if not value:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def _relative_name(root: Path, path: Path) -> str:
    """Return a stable relative file name for submission-facing identifiers."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def canonical_video_file(value: str) -> str:
    """Return the submission-facing video identifier without path or extension."""
    return Path(value).stem


def _media_hash(value: str) -> str:
    """Extract the stable media hash from ``video_*`` or ``audio_*`` file names."""
    stem = Path(value).stem
    if "_" in stem:
        prefix, suffix = stem.split("_", 1)
        if prefix in {"video", "audio"} and suffix:
            return suffix
    return stem


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows from CSV, JSON, or JSONL into a uniform list-of-dicts shape.

    Args:
        path: Source data file.

    Returns:
        Parsed rows from the file.

    Raises:
        ValueError: If the JSON payload does not contain a supported structure.
    """
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() == ".parquet":
        import polars as pl

        return pl.read_parquet(path).to_dicts()
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "rows", "queries", "segments", "videos"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    msg = f"Unsupported JSON structure in {path}"
    raise ValueError(msg)


def _pick_first(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first non-empty value among a list of possible column names."""
    for key in keys:
        if key in row and row[key] is not None and row[key] != "":
            return row[key]
    return None


def _detect_column(rows: Iterable[dict[str, Any]], candidates: tuple[str, ...], default: str) -> str:
    """Return the first populated column name from ``candidates``."""
    for candidate in candidates:
        if any(candidate in row and row[candidate] not in {"", None} for row in rows):
            return candidate
    return default


def _parse_time(value: Any, *, assume_ms: bool) -> int:
    """Convert numeric or ``HH:MM:SS``-like values into milliseconds."""
    if value in {"", None}:
        return 0
    if isinstance(value, (int, float)):
        return int(round(float(value) if assume_ms else float(value) * 1000.0))

    text = str(value).strip()
    if ":" in text:
        parts = text.replace(",", ".").split(":")
        numbers = [float(part) for part in parts]
        seconds = 0.0
        for number in numbers:
            seconds = seconds * 60.0 + number
        return int(round(seconds * 1000.0))

    number = float(text)
    return int(round(number if assume_ms else number * 1000.0))


def _normalize_language_hint(value: object | None) -> AsrLanguage | None:
    """Normalize a manifest language hint into a supported ASR language."""
    if value is None or value == "":
        return None
    normalized = str(value).strip().lower()
    mapping: dict[str, AsrLanguage] = {
        "ru": "ru",
        "rus": "ru",
        "russian": "ru",
        "en": "en",
        "eng": "en",
        "english": "en",
        "unknown": "unknown",
        "auto": "unknown",
    }
    return mapping.get(normalized, "unknown")


def _normalize_asr_backend_hint(value: object | None) -> AsrBackend | None:
    """Normalize a manifest ASR backend hint into a supported identifier."""
    if value is None or value == "":
        return None
    normalized = str(value).strip().lower().replace("-", "_").replace(".", "_")
    mapping: dict[str, AsrBackend] = {
        "gigaam": "gigaam_v3",
        "gigaam_v3": "gigaam_v3",
        "parakeet": "parakeet_tdt_0_6b_v2",
        "parakeet_tdt_0_6b_v2": "parakeet_tdt_0_6b_v2",
        "parakeet_tdt_0_6b_v2_int8": "parakeet_tdt_0_6b_v2",
    }
    return mapping.get(normalized)


def discover_transcript_path(video_path: Path, corpus_root: Path) -> str | None:
    """Find a transcript file near a video when no manifest is provided.

    Args:
        video_path: Absolute path to the source video file.
        corpus_root: Root directory of the scanned corpus.

    Returns:
        The absolute transcript path if one is found, otherwise ``None``.
    """
    candidates: list[Path] = []
    for ext in TRANSCRIPT_EXTENSIONS:
        candidates.append(video_path.with_suffix(ext))
        candidates.append(video_path.parent / "transcripts" / f"{video_path.stem}{ext}")
        candidates.append(corpus_root / "transcripts" / f"{video_path.stem}{ext}")
        candidates.append(corpus_root / "subtitles" / f"{video_path.stem}{ext}")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return None


def _segments_to_entries(segments: object) -> list[SubtitleEntry]:
    """Normalize bundle transcript segments into ``SubtitleEntry`` objects."""
    if not isinstance(segments, list):
        return []
    if len(segments) == 1 and isinstance(segments[0], dict):
        maybe_full_video = cast("dict[str, Any]", segments[0])
        if _is_full_video_transcript_row(maybe_full_video):
            return _expand_full_video_transcript_row(maybe_full_video)

    entries: list[SubtitleEntry] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        segment_row = cast("dict[str, Any]", segment)
        start = _pick_first(segment_row, ("start_ms", "start", "begin"))
        end = _pick_first(segment_row, ("end_ms", "end", "finish"))
        text = _pick_first(segment_row, ("text", "transcript", "utterance", "segment"))
        if start is None or end is None or text is None:
            continue
        entries.append(
            SubtitleEntry(
                start_ms=_parse_time(start, assume_ms="start_ms" in segment_row),
                end_ms=_parse_time(end, assume_ms="end_ms" in segment_row),
                text=str(text).strip(),
            )
        )
    return entries


def _is_full_video_transcript_row(row: dict[str, Any]) -> bool:
    """Return ``True`` when a parquet row contains one transcript for the whole video."""
    text = _pick_first(row, ("text", "transcript", "utterance", "segment"))
    start = _pick_first(row, ("start_ms", "start", "begin"))
    end = _pick_first(row, ("end_ms", "end", "finish"))
    if text is None or start is None or end is None:
        return False
    return any(key in row for key in ("audio_path", "duration_sec", "text_len", "asr_mode"))


def _split_text_words(text: str, *, target_chars: int) -> list[str]:
    """Split long text into approximately balanced word chunks."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        next_len = current_len + len(word) + (1 if current else 0)
        if current and next_len > target_chars:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
            continue
        current.append(word)
        current_len = next_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_full_video_text(text: str) -> list[str]:
    """Split a full-video transcript into pseudo-segments for fragment indexing."""
    cleaned_text = str(text).strip()
    if not cleaned_text:
        return []

    sentence_candidates = [
        sentence.strip() for sentence in FULL_VIDEO_TRANSCRIPT_SENTENCE_SPLIT_RE.split(cleaned_text) if sentence.strip()
    ]
    if not sentence_candidates:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            chunks.append(" ".join(current_parts).strip())
            current_parts = []
            current_len = 0

    for sentence in sentence_candidates:
        sentence_pieces = (
            _split_text_words(sentence, target_chars=FULL_VIDEO_TRANSCRIPT_TARGET_CHARS)
            if len(sentence) > FULL_VIDEO_TRANSCRIPT_TARGET_CHARS * 2
            else [sentence]
        )
        for piece in sentence_pieces:
            piece_len = len(piece)
            next_len = current_len + piece_len + (1 if current_parts else 0)
            if current_parts and current_len >= FULL_VIDEO_TRANSCRIPT_MIN_CHARS and next_len > FULL_VIDEO_TRANSCRIPT_TARGET_CHARS:
                flush_current()
            current_parts.append(piece)
            current_len += piece_len + (1 if current_len else 0)
    flush_current()

    if len(chunks) >= 2 and len(chunks[-1]) < FULL_VIDEO_TRANSCRIPT_MIN_CHARS:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}".strip()
        chunks.pop()

    return [chunk for chunk in chunks if chunk]


def _expand_full_video_transcript_row(row: dict[str, Any]) -> list[SubtitleEntry]:
    """Expand one full-video transcript row into pseudo-segments with proportional timing."""
    start = _pick_first(row, ("start_ms", "start", "begin"))
    end = _pick_first(row, ("end_ms", "end", "finish"))
    text = _pick_first(row, ("text", "transcript", "utterance", "segment"))
    if start is None or end is None or text is None:
        return []

    start_ms = _parse_time(start, assume_ms="start_ms" in row)
    end_ms = _parse_time(end, assume_ms="end_ms" in row)
    if end_ms <= start_ms:
        return []

    chunks = _split_full_video_text(str(text))
    if len(chunks) <= 1:
        cleaned_text = str(text).strip()
        return [SubtitleEntry(start_ms=start_ms, end_ms=end_ms, text=cleaned_text)] if cleaned_text else []

    span_ms = end_ms - start_ms
    weights = [max(len(chunk), 1) for chunk in chunks]
    total_weight = sum(weights)

    entries: list[SubtitleEntry] = []
    cursor_ms = start_ms
    consumed_weight = 0
    for index, (chunk, weight) in enumerate(zip(chunks, weights, strict=True)):
        consumed_weight += weight
        if index == len(chunks) - 1:
            next_end_ms = end_ms
        else:
            ideal_end_ms = start_ms + round(span_ms * consumed_weight / total_weight)
            remaining_chunks = len(chunks) - index - 1
            min_end_ms = cursor_ms + 1
            max_end_ms = end_ms - remaining_chunks
            next_end_ms = max(min_end_ms, min(ideal_end_ms, max_end_ms))
        entries.append(SubtitleEntry(start_ms=cursor_ms, end_ms=next_end_ms, text=chunk))
        cursor_ms = next_end_ms
    return entries


def _iter_transcript_bundle_items(bundle: object) -> Iterable[tuple[str, object]]:
    """Yield ``(media_key, segments)`` items from supported transcript bundle shapes."""
    if isinstance(bundle, dict):
        for key, segments in bundle.items():
            yield str(key), segments
        return

    if isinstance(bundle, list):
        for row in bundle:
            if not isinstance(row, dict):
                continue
            bundle_row = cast("dict[str, Any]", row)
            media_key = _pick_first(bundle_row, ("video_file", "video_path", "audio_file", "file", "id"))
            segments = bundle_row.get("segments")
            if media_key is None:
                continue
            yield str(media_key), segments


def _load_prepared_transcript_bundle(bundle_path: Path) -> Iterable[tuple[str, object]]:
    """Yield transcript bundle items from a pickle or parquet transcript bundle."""
    if bundle_path.suffix.lower() == ".parquet":
        rows = _read_rows(bundle_path)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            media_key = _pick_first(row, ("video_file", "video_path", "audio_file", "file", "id"))
            if media_key is None:
                continue
            grouped.setdefault(str(media_key), []).append(row)
        for media_key, segments in grouped.items():
            yield media_key, segments
        return

    with bundle_path.open("rb") as handle:
        transcript_bundle = pickle.load(handle)  # noqa: S301
    yield from _iter_transcript_bundle_items(transcript_bundle)


def _apply_transcript_bundle(
    video_index: dict[str, VideoAsset],
    *,
    bundle_path: Path,
    has_explicit_video_index: bool,
    only_missing: bool = False,
    root: Path,
) -> None:
    """Apply transcripts from one bundle onto the current video index."""
    for media_key, segments in _load_prepared_transcript_bundle(bundle_path):
        media_hash = _media_hash(media_key)
        asset = video_index.get(media_hash)
        if asset is None:
            if has_explicit_video_index:
                continue
            fallback_file = str(Path("videos") / Path(media_key).name)
            fallback_path = root / fallback_file
            asset = VideoAsset(
                video_file=fallback_file,
                video_path=str(fallback_path.resolve()) if fallback_path.exists() else None,
            )
            video_index[media_hash] = asset
        if only_missing and asset.transcript_entries:
            continue
        entries = _segments_to_entries(segments)
        if entries:
            asset.transcript_entries = entries


def _load_kaggle_corpus(root: Path, *, prepared_transcripts_path: str | None = None) -> list[VideoAsset]:
    """Load the Kaggle dataset layout rooted at ``root``.

    The dataset ships transcript segments in a shared ``transcripts.pkl`` bundle,
    while ``video_files.csv`` contains the actual video extensions. We join both
    sources via the stable media hash.
    """
    video_index: dict[str, VideoAsset] = {}
    has_explicit_video_index = False
    video_files_csv = root / "video_files.csv"
    if video_files_csv.exists():
        has_explicit_video_index = True
        for row in _read_rows(video_files_csv):
            video_file = _pick_first(row, ("video_file", "video_path", "path", "file"))
            if video_file is None:
                continue
            video_path = root / str(video_file)
            video_index[_media_hash(str(video_file))] = VideoAsset(
                video_file=str(video_file),
                video_path=str(video_path.resolve()) if video_path.exists() else None,
            )

    default_bundle_path = root / "transcripts.pkl"
    transcript_bundle_path = Path(prepared_transcripts_path).resolve() if prepared_transcripts_path else default_bundle_path
    _apply_transcript_bundle(
        video_index,
        bundle_path=transcript_bundle_path,
        has_explicit_video_index=has_explicit_video_index,
        root=root,
    )
    if prepared_transcripts_path and transcript_bundle_path != default_bundle_path and default_bundle_path.exists():
        _apply_transcript_bundle(
            video_index,
            bundle_path=default_bundle_path,
            has_explicit_video_index=has_explicit_video_index,
            only_missing=True,
            root=root,
        )

    return sorted(
        [asset for asset in video_index.values() if asset.transcript_entries],
        key=lambda asset: asset.video_file,
    )


def load_corpus(path_or_dir: str, *, prepared_transcripts_path: str | None = None) -> list[VideoAsset]:
    """Load corpus videos from a manifest file or a directory scan.

    Args:
        path_or_dir: Path to a manifest file or corpus directory.
        prepared_transcripts_path: Optional transcript bundle overriding the default dataset transcripts.

    Returns:
        A list of video assets ready for preprocessing.
    """
    source = Path(path_or_dir).resolve()

    if source.is_dir():
        if prepared_transcripts_path or (source / "transcripts.pkl").exists():
            return _load_kaggle_corpus(source, prepared_transcripts_path=prepared_transcripts_path)

        assets: list[VideoAsset] = []
        for video_path in sorted(path for path in source.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS):
            assets.append(
                VideoAsset(
                    video_file=_relative_name(source, video_path),
                    video_path=str(video_path),
                    transcript_path=discover_transcript_path(video_path, source),
                )
            )
        return assets

    rows = _read_rows(source)
    base_dir = source.parent
    assets = []
    for row in rows:
        video_path = _resolve_path(base_dir, _pick_first(row, ("video_path", "path", "file")))
        transcript_path = _resolve_path(
            base_dir,
            _pick_first(row, ("transcript_path", "subtitle_path", "text_path", "transcript_file", "subtitle_file")),
        )
        language_hint = _normalize_language_hint(
            _pick_first(row, ("language_hint", "language", "lang", "audio_language", "transcript_language"))
        )
        asr_backend_hint = _normalize_asr_backend_hint(
            _pick_first(row, ("asr_backend_hint", "asr_backend", "asr_model", "asr_provider"))
        )
        if video_path is None and transcript_path is None:
            continue

        video_file = _pick_first(row, ("video_file", "video_name", "id"))
        if video_file is None:
            fallback_path = video_path or transcript_path
            if fallback_path is None:
                continue
            video_file = Path(fallback_path).name

        assets.append(
            VideoAsset(
                video_file=str(video_file),
                video_path=video_path,
                transcript_path=transcript_path,
                language_hint=language_hint,
                asr_backend_hint=asr_backend_hint,
            )
        )

    return assets


def load_transcript_entries(path: str) -> list[SubtitleEntry]:
    """Load transcript entries from SRT, VTT, CSV, JSON, or JSONL.

    Args:
        path: Path to the transcript file.

    Returns:
        Normalized transcript entries with millisecond timestamps.
    """
    transcript_path = Path(path)
    ext = transcript_path.suffix.lower()

    if ext == ".srt":
        rows = parse_srt(str(transcript_path))
        return [SubtitleEntry(start_ms=int(row["start_ms"]), end_ms=int(row["end_ms"]), text=str(row["text"])) for row in rows]
    if ext == ".vtt":
        rows = parse_vtt(str(transcript_path))
        return [SubtitleEntry(start_ms=int(row["start_ms"]), end_ms=int(row["end_ms"]), text=str(row["text"])) for row in rows]

    rows = _read_rows(transcript_path)
    entries: list[SubtitleEntry] = []
    for row in rows:
        start_value = _pick_first(row, ("start_ms", "start", "begin"))
        end_value = _pick_first(row, ("end_ms", "end", "finish"))
        text_value = _pick_first(row, ("text", "transcript", "utterance", "segment"))

        if isinstance(text_value, dict):
            text_value = _pick_first(text_value, ("text", "content"))
        if start_value is None or end_value is None or text_value is None:
            continue

        assume_ms = "start_ms" in row or "end_ms" in row
        entries.append(
            SubtitleEntry(
                start_ms=_parse_time(start_value, assume_ms=assume_ms),
                end_ms=_parse_time(end_value, assume_ms=assume_ms),
                text=str(text_value).strip(),
            )
        )

    return entries


def load_queries(path: str) -> list[QueryEntry]:
    """Load the query set from CSV, JSON, or JSONL.

    Args:
        path: Path to the query file.

    Returns:
        Parsed query entries.
    """
    rows = _read_rows(Path(path).resolve())
    queries: list[QueryEntry] = []
    id_column = _detect_column(rows, ("entry_id", "query_id", "question_id", "id"), "entry_id")

    for index, row in enumerate(rows, start=1):
        query = _pick_first(row, ("query", "text", "question", "question_ru", "question_en"))
        if query is None:
            continue
        entry_id = str(_pick_first(row, ("entry_id", "query_id", "question_id", "id")) or index)
        queries.append(QueryEntry(entry_id=entry_id, query=str(query).strip(), id_column=id_column))

    return queries


def load_ground_truth(path: str) -> list[QueryJudgement]:
    """Load grouped ground-truth annotations from CSV, JSON, or JSONL.

    Args:
        path: Path to the labelled dataset file.

    Returns:
        Parsed query judgements grouped by ``entry_id``.
    """
    rows = _read_rows(Path(path).resolve())
    grouped: dict[str, QueryJudgement] = {}

    for index, row in enumerate(rows, start=1):
        entry_id = str(_pick_first(row, ("entry_id", "query_id", "question_id", "id")) or index)
        query = str(_pick_first(row, ("query", "text", "question", "question_ru", "question_en")) or "").strip()

        if entry_id not in grouped:
            grouped[entry_id] = QueryJudgement(entry_id=entry_id, query=query, relevant_fragments=[])
        elif query and not grouped[entry_id].query:
            grouped[entry_id].query = query

        if isinstance(row.get("relevant_fragments"), list):
            for fragment in row["relevant_fragments"]:
                grouped[entry_id].relevant_fragments.append(
                    RelevantFragment(
                        video_file=str(_pick_first(fragment, ("video_file", "video_name", "file"))),
                        start_ms=_parse_time(_pick_first(fragment, ("start_ms", "start")), assume_ms="start_ms" in fragment),
                        end_ms=_parse_time(_pick_first(fragment, ("end_ms", "end")), assume_ms="end_ms" in fragment),
                    )
                )
            continue

        video_file = _pick_first(row, ("video_file", "video_name", "file"))
        start_value = _pick_first(row, ("start_ms", "start"))
        end_value = _pick_first(row, ("end_ms", "end"))
        if video_file is None or start_value is None or end_value is None:
            continue

        grouped[entry_id].relevant_fragments.append(
            RelevantFragment(
                video_file=str(video_file),
                start_ms=_parse_time(start_value, assume_ms="start_ms" in row),
                end_ms=_parse_time(end_value, assume_ms="end_ms" in row),
            )
        )

    return list(grouped.values())


def load_train_qa_examples(path: str) -> list[TrainQaExample]:
    """Load multilingual train QA annotations used by auxiliary retrieval heads.

    Args:
        path: CSV/JSON/JSONL/Parquet file with train annotations.

    Returns:
        Parsed train examples preserving topic, multilingual questions, answer text,
        and ground-truth video interval metadata.
    """
    rows = _read_rows(Path(path))
    examples: list[TrainQaExample] = []
    for row in rows:
        question_id = str(_pick_first(row, ("question_id", "entry_id", "query_id", "id")) or "").strip()
        video_file = str(_pick_first(row, ("video_file", "video", "file")) or "").strip()
        if not question_id or not video_file:
            continue
        start = _pick_first(row, ("start_ms", "start", "begin"))
        end = _pick_first(row, ("end_ms", "end", "finish"))
        examples.append(
            TrainQaExample(
                question_id=question_id,
                topic=str(_pick_first(row, ("topic",)) or "unknown").strip() or "unknown",
                question_ru=str(_pick_first(row, ("question_ru",)) or "").strip(),
                question_en=str(_pick_first(row, ("question_en", "question", "query", "text")) or "").strip(),
                answer_en=str(_pick_first(row, ("answer_en", "answer")) or "").strip(),
                video_file=video_file,
                start_ms=_parse_time(start, assume_ms="start_ms" in row) if start is not None else 0,
                end_ms=_parse_time(end, assume_ms="end_ms" in row) if end is not None else 0,
            )
        )
    return examples
