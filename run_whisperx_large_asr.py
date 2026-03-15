"""Run WhisperX large-v3 ASR on the full corpus and save organizers-style transcripts.

The output bundle keeps the original ``transcripts.pkl`` contract:

- top-level object: ``dict[str, list[segment]]``
- key: organizer-style media key such as ``videos/video_02578eb3.opus``
- segment: ``{"start": float, "end": float, "text": str}``

By default the script reads audio from ``dataset/video-rag/audio`` and writes
the enhanced bundle to ``dataset/transcripts_large.pkl``.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import pickle
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from loguru import logger

DEFAULT_DATASET_ROOT = Path("dataset/video-rag")
DEFAULT_OUTPUT_PATH = Path("dataset/transcripts_large.pkl")
DEFAULT_CHECKPOINT_PATH = Path("dataset/transcripts_large_checkpoint.pkl")
DEFAULT_SUMMARY_PATH = Path("dataset/transcripts_large_summary.json")
DEFAULT_MODEL_NAME = "large-v3"

TranscriptSegment = dict[str, float | str]
TranscriptBundle = dict[str, list[TranscriptSegment]]


@dataclass(slots=True)
class FileSummary:
    """Per-file transcription summary for the run report."""

    audio_file: str
    organizer_key: str
    segments: int
    language: str
    aligned: bool
    elapsed_s: float
    audio_source: str


class AlignmentCache:
    """Lazy cache for WhisperX alignment models keyed by language."""

    def __init__(self, device: str) -> None:
        self.device = device
        self._cache: dict[str, tuple[Any, Any]] = {}

    def get(self, language_code: str) -> tuple[Any, Any]:
        """Load and cache the alignment model for a language code."""
        if language_code not in self._cache:
            import whisperx

            self._cache[language_code] = whisperx.load_align_model(language_code=language_code, device=self.device)
        return self._cache[language_code]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--language", default=None, help="Optional fixed language code, e.g. 'en' or 'ru'.")
    parser.add_argument(
        "--disable-alignment",
        action="store_true",
        help="Skip WhisperX forced alignment and keep raw Whisper segment timestamps.",
    )
    parser.add_argument(
        "--prefer-16k-wav",
        action="store_true",
        help="Prefer an existing sibling '*_16k.wav' file when available.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional debug limit for the number of audio files.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore existing checkpoint/output files and start from scratch.",
    )
    return parser.parse_args()


def load_original_keys(bundle_path: Path) -> dict[str, str]:
    """Load organizer transcript keys and build a hash-to-key lookup."""
    with bundle_path.open("rb") as handle:
        raw_bundle: dict[str, list[dict[str, object]]] = pickle.load(handle)  # noqa: S301

    key_lookup: dict[str, str] = {}
    for media_key in raw_bundle:
        match = re.search(r"([0-9a-f]{8})", media_key)
        if match is None:
            continue
        key_lookup[match.group(1)] = media_key
    return key_lookup


def load_existing_bundle(path: Path) -> TranscriptBundle:
    """Load a checkpoint/output bundle if it exists."""
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        loaded: TranscriptBundle = pickle.load(handle)  # noqa: S301
    return loaded


def save_bundle(path: Path, bundle: TranscriptBundle) -> None:
    """Persist a transcript bundle to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(bundle, handle)


def save_summary(path: Path, payload: dict[str, object]) -> None:
    """Persist the run summary as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def pick_audio_source(audio_path: Path, *, prefer_16k_wav: bool) -> Path:
    """Pick the source file for transcription."""
    if prefer_16k_wav:
        wav_path = audio_path.with_suffix("").with_name(f"{audio_path.stem}_16k.wav")
        if wav_path.exists():
            return wav_path
    return audio_path


def organizer_key_for_audio(audio_path: Path, key_lookup: dict[str, str]) -> str:
    """Map an audio file to the exact organizer bundle key."""
    match = re.search(r"([0-9a-f]{8})", audio_path.name)
    if match is None:
        return f"videos/{audio_path.name.replace('audio_', 'video_')}"
    media_hash = match.group(1)
    return key_lookup.get(media_hash, f"videos/video_{media_hash}{audio_path.suffix}")


def normalize_segments(segments: list[dict[str, Any]]) -> list[TranscriptSegment]:
    """Convert WhisperX output into the organizer segment schema."""
    normalized: list[TranscriptSegment] = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        start = round(float(segment.get("start", 0.0)), 2)
        end = round(float(segment.get("end", start)), 2)
        end = max(end, start)
        normalized.append({"start": start, "end": end, "text": text})
    return normalized


def empty_cuda_cache() -> None:
    """Release transient CUDA allocations after a file finishes."""
    with contextlib.suppress(ImportError):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def patch_torchaudio_compat() -> None:
    """Patch removed TorchAudio symbols expected by pyannote/WhisperX."""
    with contextlib.suppress(ImportError):
        import soundfile as sf
        import torchaudio

        if not hasattr(torchaudio, "AudioMetaData"):

            @dataclass(slots=True)
            class AudioMetaData:
                sample_rate: int
                num_frames: int
                num_channels: int
                bits_per_sample: int = 0
                encoding: str = ""

            torchaudio.AudioMetaData = AudioMetaData

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]

        if not hasattr(torchaudio, "info"):

            def info(path_or_file: Any, _backend: str | None = None) -> Any:
                metadata = sf.info(path_or_file)
                return torchaudio.AudioMetaData(
                    sample_rate=int(metadata.samplerate),
                    num_frames=int(metadata.frames),
                    num_channels=int(metadata.channels),
                    encoding=str(getattr(metadata, "subtype", "")),
                )

            torchaudio.info = info


def load_whisperx_model(
    *,
    model_name: str,
    device: str,
    compute_type: str,
    language: str | None,
) -> Any:
    """Load the WhisperX ASR model."""
    patch_torchaudio_compat()
    import whisperx

    return whisperx.load_model(
        model_name,
        device,
        compute_type=compute_type,
        language=language,
        vad_method="silero",
    )


def transcribe_file(
    *,
    audio_source: Path,
    model: Any,
    align_cache: AlignmentCache | None,
    device: str,
    batch_size: int,
) -> tuple[list[TranscriptSegment], str, bool]:
    """Transcribe one file and optionally refine timestamps with forced alignment."""
    import whisperx

    audio = whisperx.load_audio(str(audio_source))
    result: dict[str, Any] = model.transcribe(audio, batch_size=batch_size)
    language = str(result.get("language") or "unknown")
    segments = list(result.get("segments", []))
    aligned = False

    if align_cache is not None and language not in {"", "unknown"} and segments:
        try:
            align_model, metadata = align_cache.get(language)
            aligned_result = whisperx.align(
                segments,
                align_model,
                metadata,
                audio,
                device,
                return_char_alignments=False,
            )
            segments = list(aligned_result.get("segments", segments))
            aligned = True
        except Exception as exc:
            logger.warning("Alignment failed for {} (lang={}): {}", audio_source.name, language, exc)

    return normalize_segments(segments), language, aligned


def infer_compute_type(device: str, explicit_value: str | None) -> str:
    """Choose the compute type for WhisperX."""
    if explicit_value is not None:
        return explicit_value
    return "int8_float16" if device.startswith("cuda") else "int8"


def main() -> None:
    """Run the full WhisperX transcription pipeline."""
    args = parse_args()

    dataset_root = args.dataset_root.resolve()
    audio_dir = dataset_root / "audio"
    organizer_bundle_path = dataset_root / "transcripts.pkl"
    output_path = args.output.resolve()
    checkpoint_path = args.checkpoint.resolve()
    summary_path = args.summary.resolve()
    compute_type = infer_compute_type(args.device, args.compute_type)

    logger.info("=== WhisperX large ASR pipeline ===")
    logger.info("Dataset root: {}", dataset_root)
    logger.info("Output bundle: {}", output_path)
    logger.info("Checkpoint: {}", checkpoint_path)
    logger.info("Summary: {}", summary_path)
    logger.info(
        "Model config: name={}, device={}, compute_type={}, batch_size={}, align={}",
        args.model_name,
        args.device,
        compute_type,
        args.batch_size,
        not args.disable_alignment,
    )

    if not audio_dir.exists():
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
    if not organizer_bundle_path.exists():
        raise FileNotFoundError(f"Organizer bundle not found: {organizer_bundle_path}")

    key_lookup = load_original_keys(organizer_bundle_path)
    logger.info("Loaded {} organizer key mappings", len(key_lookup))

    if args.overwrite:
        results: TranscriptBundle = {}
    else:
        results = load_existing_bundle(checkpoint_path)
        if not results:
            results = load_existing_bundle(output_path)
    logger.info("Loaded {} existing transcripts from resume state", len(results))

    model = load_whisperx_model(
        model_name=args.model_name,
        device=args.device,
        compute_type=compute_type,
        language=args.language,
    )
    align_cache = None if args.disable_alignment else AlignmentCache(args.device)

    audio_files = sorted(path for path in audio_dir.iterdir() if path.is_file() and not path.name.endswith("_16k.wav"))
    if args.limit is not None:
        audio_files = audio_files[: args.limit]
    logger.info("Will process {} audio files", len(audio_files))

    done = 0
    skipped = 0
    errors = 0
    started_at = time.perf_counter()
    summaries: list[FileSummary] = []
    failed_files: list[dict[str, str]] = []

    try:
        for index, audio_path in enumerate(audio_files, start=1):
            organizer_key = organizer_key_for_audio(audio_path, key_lookup)
            if organizer_key in results:
                skipped += 1
                continue

            source_path = pick_audio_source(audio_path, prefer_16k_wav=args.prefer_16k_wav)
            file_started_at = time.perf_counter()
            try:
                segments, language, aligned = transcribe_file(
                    audio_source=source_path,
                    model=model,
                    align_cache=align_cache,
                    device=args.device,
                    batch_size=args.batch_size,
                )
                results[organizer_key] = segments
                elapsed_s = time.perf_counter() - file_started_at
                summaries.append(
                    FileSummary(
                        audio_file=audio_path.name,
                        organizer_key=organizer_key,
                        segments=len(segments),
                        language=language,
                        aligned=aligned,
                        elapsed_s=round(elapsed_s, 2),
                        audio_source=source_path.name,
                    )
                )
                done += 1
                logger.info(
                    "[{}/{}] {} -> {} segments, lang={}, aligned={}, {:.1f}s",
                    index,
                    len(audio_files),
                    audio_path.name,
                    len(segments),
                    language,
                    aligned,
                    elapsed_s,
                )
            except Exception as exc:
                errors += 1
                failed_files.append({"audio_file": audio_path.name, "error": str(exc)})
                logger.exception("[{}/{}] FAILED {}", index, len(audio_files), audio_path.name)
            finally:
                gc.collect()
                empty_cuda_cache()

            if done > 0 and done % 5 == 0:
                save_bundle(checkpoint_path, results)
                logger.info("Checkpoint saved with {} transcripts", len(results))
    except KeyboardInterrupt:
        logger.warning("Interrupted by user, saving checkpoint before exit")
        save_bundle(checkpoint_path, results)
        raise

    save_bundle(output_path, results)
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    total_elapsed_s = time.perf_counter() - started_at
    summary_payload = {
        "dataset_root": str(dataset_root),
        "output_path": str(output_path),
        "model_name": args.model_name,
        "device": args.device,
        "compute_type": compute_type,
        "batch_size": args.batch_size,
        "alignment_enabled": not args.disable_alignment,
        "audio_files_seen": len(audio_files),
        "transcripts_written": len(results),
        "done": done,
        "skipped": skipped,
        "errors": errors,
        "elapsed_s": round(total_elapsed_s, 2),
        "files": [asdict(item) for item in summaries],
        "failed_files": failed_files,
    }
    save_summary(summary_path, summary_payload)

    logger.info(
        "=== DONE === wrote {} transcript entries to {} (done={}, skipped={}, errors={}, elapsed={:.1f}s)",
        len(results),
        output_path,
        done,
        skipped,
        errors,
        total_elapsed_s,
    )


if __name__ == "__main__":
    main()
