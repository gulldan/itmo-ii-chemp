"""Runtime implementations for sherpa-onnx ASR backends used in V5."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from loguru import logger
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

from v5.asr import AsrModelSpec, AsrPlan

SAMPLE_RATE: int = 16_000

try:
    import sherpa_onnx
except Exception as exc:  # pragma: no cover - depends on local native runtime
    sherpa_onnx = None  # type: ignore[assignment]
    _SHERPA_ONNX_IMPORT_ERROR: Exception | None = exc
else:
    _SHERPA_ONNX_IMPORT_ERROR = None


def _require_asr_runtime() -> Any:
    """Return the sherpa-onnx module or raise a clear runtime error."""
    if sherpa_onnx is not None:
        return sherpa_onnx
    msg = "sherpa_onnx runtime is unavailable; install the native onnxruntime dependencies before using ASR."
    raise RuntimeError(msg) from _SHERPA_ONNX_IMPORT_ERROR


def download_model(model: AsrModelSpec) -> str:
    """Ensure that an ASR checkpoint is available locally.

    Args:
        model: ASR model specification.

    Returns:
        Local path to the downloaded model directory.
    """
    path = model.model_dir
    required_files = (
        model.encoder_filename,
        model.decoder_filename,
        model.joiner_filename,
        model.tokens_filename,
    )
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        snapshot_download(repo_id=model.repo_id, local_dir=path)
        return path

    if all(os.path.exists(os.path.join(path, filename)) for filename in required_files):
        return path

    shutil.rmtree(path, ignore_errors=True)
    snapshot_download(repo_id=model.repo_id, local_dir=path)
    return path


def download_gigaam(model: AsrModelSpec) -> str:
    """Ensure the GigaAM checkpoint is available locally."""
    return download_model(model)


def download_parakeet(model: AsrModelSpec) -> str:
    """Ensure the Parakeet checkpoint is available locally."""
    return download_model(model)


def extract_audio(video_path: str) -> str:
    """Extract mono 16k WAV from video via ffmpeg.

    Args:
        video_path: Path to the source video file.

    Returns:
        Local path to the extracted WAV file.
    """
    wav_path = os.path.splitext(video_path)[0] + "_16k.wav"
    if os.path.exists(wav_path):
        logger.debug("audio already extracted: {}", wav_path)
        return wav_path

    t0 = time.perf_counter()
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", wav_path],
        check=True,
        capture_output=True,
    )
    logger.info("ffmpeg extract_audio: {:.2f}s -> {}", time.perf_counter() - t0, wav_path)
    return wav_path


def run_transducer_asr(video_path: str, model: AsrModelSpec) -> list[dict[str, int | str]]:
    """Recognize speech with a sherpa-onnx transducer backend.

    Args:
        video_path: Path to the source video file.
        model: ASR model specification.

    Returns:
        Recognized transcript rows with millisecond timestamps.
    """
    sherpa = _require_asr_runtime()
    total_t0 = time.perf_counter()

    t0 = time.perf_counter()
    model_path = download_model(model)
    logger.info("ASR model download/check: {:.2f}s ({})", time.perf_counter() - t0, model.repo_id)

    wav_path = extract_audio(video_path)

    t0 = time.perf_counter()
    vad_model = load_silero_vad(onnx=True)
    logger.info("VAD model load: {:.2f}s", time.perf_counter() - t0)

    t0 = time.perf_counter()
    wav_tensor = read_audio(wav_path, sampling_rate=SAMPLE_RATE)
    audio_duration_sec = len(wav_tensor) / SAMPLE_RATE
    logger.info("read_audio: {:.2f}s (audio duration: {:.1f}s)", time.perf_counter() - t0, audio_duration_sec)

    t0 = time.perf_counter()
    speech_timestamps: list[dict] = get_speech_timestamps(
        wav_tensor,
        vad_model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=500,
        min_speech_duration_ms=250,
        max_speech_duration_s=30,
    )
    logger.info("VAD: {:.2f}s, {} speech segments", time.perf_counter() - t0, len(speech_timestamps))

    t0 = time.perf_counter()
    recognizer = sherpa.OfflineRecognizer.from_transducer(
        encoder=os.path.join(model_path, model.encoder_filename),
        decoder=os.path.join(model_path, model.decoder_filename),
        joiner=os.path.join(model_path, model.joiner_filename),
        tokens=os.path.join(model_path, model.tokens_filename),
        model_type=model.model_type,
        num_threads=model.num_threads,
        sample_rate=SAMPLE_RATE,
        feature_dim=model.feature_dim,
        decoding_method=model.decoding_method,
    )
    logger.info("ASR recognizer init: {:.2f}s", time.perf_counter() - t0)

    t0 = time.perf_counter()
    wav_array: np.ndarray = wav_tensor.numpy()
    entries: list[dict[str, int | str]] = []
    for timestamp in speech_timestamps:
        segment = wav_array[timestamp["start"] : timestamp["end"]]
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, segment.tolist())
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        if not text:
            continue
        entries.append(
            {
                "start_ms": int(timestamp["start"] / SAMPLE_RATE * 1000),
                "end_ms": int(timestamp["end"] / SAMPLE_RATE * 1000),
                "text": text,
            }
        )
    logger.info("ASR decode: {:.2f}s, {} segments -> {} entries", time.perf_counter() - t0, len(speech_timestamps), len(entries))
    logger.info(
        "ASR TOTAL for {}: {:.2f}s (RTF={:.2f}x)",
        os.path.basename(video_path),
        time.perf_counter() - total_t0,
        (time.perf_counter() - total_t0) / max(audio_duration_sec, 0.01),
    )

    return entries


def run_gigaam_asr(video_path: str, model: AsrModelSpec) -> list[dict[str, int | str]]:
    """Recognize speech with the GigaAM v3 backend.

    Args:
        video_path: Path to the source video file.
        model: GigaAM model specification.

    Returns:
        Recognized transcript rows with millisecond timestamps.
    """
    return run_transducer_asr(video_path, model)


def run_parakeet_asr(video_path: str, model: AsrModelSpec) -> list[dict[str, int | str]]:
    """Recognize speech with the Parakeet TDT 0.6B v2 backend.

    Args:
        video_path: Path to the source video file.
        model: Parakeet model specification.

    Returns:
        Recognized transcript rows with millisecond timestamps.
    """
    return run_transducer_asr(video_path, model)


def run_asr(video_path: str, plan: AsrPlan) -> list[dict[str, int | str]]:
    """Run the backend selected by an ASR plan.

    Args:
        video_path: Path to the source video file.
        plan: ASR execution plan resolved for this asset.

    Returns:
        Recognized transcript rows with millisecond timestamps.
    """
    if plan.backend == "gigaam_v3":
        return run_gigaam_asr(video_path, plan.model)
    return run_parakeet_asr(video_path, plan.model)
