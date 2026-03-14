"""Run Parakeet TDT 0.6B v2 ASR on all audio files and save transcripts.pkl."""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from loguru import logger
from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

SAMPLE_RATE = 16_000
DATASET_ROOT = "dataset/video-rag"
AUDIO_DIR = os.path.join(DATASET_ROOT, "audio")
VIDEO_DIR = os.path.join(DATASET_ROOT, "videos")
OUTPUT_PKL = os.path.join(DATASET_ROOT, "transcripts_parakeet.pkl")
CHECKPOINT_PKL = os.path.join(DATASET_ROOT, "transcripts_parakeet_checkpoint.pkl")

# Parakeet model config
REPO_ID = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
MODEL_DIR = "./parakeet_tdt_0_6b_v2"
ENCODER = "encoder.int8.onnx"
DECODER = "decoder.int8.onnx"
JOINER = "joiner.int8.onnx"
TOKENS = "tokens.txt"


def download_model() -> str:
    """Download parakeet model if not present."""
    required = (ENCODER, DECODER, JOINER, TOKENS)
    if os.path.exists(MODEL_DIR) and all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in required):
        logger.info("Model already downloaded at {}", MODEL_DIR)
        return MODEL_DIR
    os.makedirs(MODEL_DIR, exist_ok=True)
    logger.info("Downloading parakeet model from {}...", REPO_ID)
    snapshot_download(repo_id=REPO_ID, local_dir=MODEL_DIR)
    logger.info("Model downloaded to {}", MODEL_DIR)
    return MODEL_DIR


def extract_audio_wav(source_path: str) -> str:
    """Extract mono 16kHz WAV from audio/video file."""
    import subprocess

    wav_path = os.path.splitext(source_path)[0] + "_16k.wav"
    if os.path.exists(wav_path):
        return wav_path
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            source_path,
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            wav_path,
        ],
        check=True,
        capture_output=True,
    )
    return wav_path


def build_recognizer(model_path: str) -> Any:
    """Create sherpa-onnx offline recognizer."""
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(model_path, ENCODER),
        decoder=os.path.join(model_path, DECODER),
        joiner=os.path.join(model_path, JOINER),
        tokens=os.path.join(model_path, TOKENS),
        model_type="nemo_transducer",
        num_threads=4,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def transcribe_file(audio_path: str, recognizer: Any, vad_model: Any) -> list[dict]:
    """Transcribe one audio file, return segments in transcripts.pkl format."""
    wav_path = extract_audio_wav(audio_path)
    wav_tensor = read_audio(wav_path, sampling_rate=SAMPLE_RATE)

    speech_timestamps = get_speech_timestamps(
        wav_tensor,
        vad_model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=500,
        min_speech_duration_ms=250,
        max_speech_duration_s=30,
    )

    wav_array: np.ndarray = wav_tensor.numpy()
    segments = []
    for ts in speech_timestamps:
        segment = wav_array[ts["start"] : ts["end"]]
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, segment.tolist())
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        if not text:
            continue
        segments.append(
            {
                "start": round(ts["start"] / SAMPLE_RATE, 2),
                "end": round(ts["end"] / SAMPLE_RATE, 2),
                "text": text,
            }
        )

    return segments


def get_original_key(audio_filename: str, original_keys: set[str]) -> str | None:
    """Map audio filename to original transcripts.pkl key format.

    Original keys look like: 'videos/video_02578eb3.opus'
    Audio files look like: 'audio_02578eb3.opus'
    """
    # Extract hash from audio filename
    base = os.path.splitext(audio_filename)[0]  # audio_02578eb3
    ext = os.path.splitext(audio_filename)[1]  # .opus
    hash_id = base.replace("audio_", "")  # 02578eb3

    # Try to find matching key in original transcripts
    for key in original_keys:
        if hash_id in key:
            return key

    # Fallback: construct key
    return f"videos/video_{hash_id}{ext}"


def main() -> None:
    logger.info("=== Parakeet TDT 0.6B v2 ASR pipeline ===")

    # Load original transcripts to get the key mapping
    with open(os.path.join(DATASET_ROOT, "transcripts.pkl"), "rb") as f:
        original_transcripts = pickle.load(f)  # noqa: S301
    original_keys = set(original_transcripts.keys())
    logger.info("Original transcripts: {} keys", len(original_keys))

    # Download model
    model_path = download_model()

    # Build recognizer
    logger.info("Building recognizer...")
    recognizer = build_recognizer(model_path)
    logger.info("Loading VAD model...")
    vad_model = load_silero_vad(onnx=True)

    # Get list of audio files (skip extracted _16k.wav files)
    audio_files = sorted(f.name for f in Path(AUDIO_DIR).iterdir() if not f.name.endswith("_16k.wav"))
    logger.info("Found {} audio files", len(audio_files))

    # Load checkpoint if exists
    results = {}
    if os.path.exists(CHECKPOINT_PKL):
        with open(CHECKPOINT_PKL, "rb") as f:
            results = pickle.load(f)  # noqa: S301
        logger.info("Loaded checkpoint with {} completed files", len(results))

    total = len(audio_files)
    done = 0
    skipped = 0
    errors = 0

    for i, audio_file in enumerate(audio_files):
        audio_path = os.path.join(AUDIO_DIR, audio_file)
        key = get_original_key(audio_file, original_keys)

        if key in results:
            skipped += 1
            continue

        t0 = time.perf_counter()
        try:
            segments = transcribe_file(audio_path, recognizer, vad_model)
            results[key] = segments
            done += 1
            elapsed = time.perf_counter() - t0
            logger.info(
                "[{}/{}] {} -> {} segments ({:.1f}s)",
                i + 1,
                total,
                audio_file,
                len(segments),
                elapsed,
            )
        except Exception as e:
            errors += 1
            logger.error("[{}/{}] FAILED {}: {}", i + 1, total, audio_file, e)
            continue

        # Save checkpoint every 10 files
        if done % 10 == 0:
            with open(CHECKPOINT_PKL, "wb") as f:
                pickle.dump(results, f)
            logger.info("Checkpoint saved: {} files done", len(results))

    # Save final result
    with open(OUTPUT_PKL, "wb") as f:
        pickle.dump(results, f)
    logger.info(
        "=== DONE === Saved {} transcripts to {} (done={}, skipped={}, errors={})",
        len(results),
        OUTPUT_PKL,
        done,
        skipped,
        errors,
    )

    # Clean up checkpoint
    if os.path.exists(CHECKPOINT_PKL):
        os.remove(CHECKPOINT_PKL)


if __name__ == "__main__":
    main()
