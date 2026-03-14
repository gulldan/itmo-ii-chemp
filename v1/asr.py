"""Subtitle parsing (SRT/VTT) and ASR via GigaAM v3 + Silero VAD v6."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import subprocess
from typing import Sequence

import numpy as np

SAMPLE_RATE: int = 16_000
GIGAAM_MODEL_NAME: str = "sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16"


# ------------------------------------------------------------------
# Subtitle parsers
# ------------------------------------------------------------------


def parse_srt(srt_path: str) -> list[dict[str, int | str]]:
    """Parse an SRT subtitle file.

    Args:
        srt_path: Path to .srt file.

    Returns:
        List of ``{start_ms, end_ms, text}``.
    """
    import pysrt

    subs = pysrt.open(srt_path)
    entries: list[dict[str, int | str]] = []
    for sub in subs:
        entries.append(
            {
                "start_ms": (sub.start.hours * 3_600 + sub.start.minutes * 60 + sub.start.seconds) * 1000
                + sub.start.milliseconds,
                "end_ms": (sub.end.hours * 3_600 + sub.end.minutes * 60 + sub.end.seconds) * 1000 + sub.end.milliseconds,
                "text": sub.text.replace("\n", " ").strip(),
            }
        )
    print(f"Parsed {len(entries)} entries from {srt_path}")
    return entries


def parse_vtt(vtt_path: str) -> list[dict[str, int | str]]:
    """Parse a WebVTT subtitle file.

    Args:
        vtt_path: Path to .vtt file.

    Returns:
        List of ``{start_ms, end_ms, text}``.
    """
    import webvtt

    def _to_ms(ts: str) -> int:
        p = ts.replace(".", ":").split(":")
        return int((float(p[0]) * 3600 + float(p[1]) * 60 + float(p[2])) * 1000)

    entries = [{"start_ms": _to_ms(c.start), "end_ms": _to_ms(c.end), "text": c.text.strip()} for c in webvtt.read(vtt_path)]
    print(f"Parsed {len(entries)} entries from {vtt_path}")
    return entries


# ------------------------------------------------------------------
# GigaAM v3 + Silero VAD v6
# ------------------------------------------------------------------


def _download_gigaam(model_dir: str) -> str:
    """Download GigaAM v3 punct transducer from HuggingFace.

    Args:
        model_dir: Root directory for models.

    Returns:
        Path to the ONNX model directory.
    """
    from huggingface_hub import snapshot_download

    path = os.path.join(model_dir, GIGAAM_MODEL_NAME)
    if not os.path.exists(path):
        os.makedirs(model_dir, exist_ok=True)
        print(f"Downloading {GIGAAM_MODEL_NAME}...")
        snapshot_download(repo_id=f"csukuangfj/{GIGAAM_MODEL_NAME}", local_dir=path)
        print(f"Model downloaded to {path}")
    else:
        enc = os.path.join(path, "encoder.int8.onnx")
        if os.path.exists(enc) and os.path.getsize(enc) < 1_000_000:
            import shutil

            print("LFS pointers detected — re-downloading...")
            shutil.rmtree(path)
            snapshot_download(repo_id=f"csukuangfj/{GIGAAM_MODEL_NAME}", local_dir=path)
        else:
            print(f"GigaAM already at {path}")
    return path


def _extract_audio(video_path: str) -> str:
    """Extract mono 16 kHz WAV from video via ffmpeg.

    Args:
        video_path: Path to the video file.

    Returns:
        Path to the WAV file.
    """
    wav = os.path.splitext(video_path)[0] + "_16k.wav"
    if not os.path.exists(wav):
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", wav],
            check=True,
            capture_output=True,
        )
        print(f"Audio -> {wav}")
    return wav


def _prepare_onnxruntime_shared_lib() -> None:
    """Preload libonnxruntime for sherpa-onnx when the loader cannot resolve it."""
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return

    package_dir = spec.submodule_search_locations[0]
    candidates = [
        os.path.join(package_dir, "capi", "libonnxruntime.so"),
        os.path.join(package_dir, "capi", "libonnxruntime.so.1.23.2"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
            return


def run_gigaam_asr(
    video_path: str,
    model_dir: str = "./gigaam_v3",
) -> list[dict[str, int | str]]:
    """Recognize speech: Silero VAD v6 -> GigaAM v3 transducer.

    Args:
        video_path: Path to the video file.
        model_dir: Directory for storing the model.

    Returns:
        List of ``{start_ms, end_ms, text}``.
    """
    _prepare_onnxruntime_shared_lib()
    import sherpa_onnx
    from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

    model_path = _download_gigaam(model_dir)
    wav_path = _extract_audio(video_path)

    print("Loading Silero VAD v6...")
    vad_model = load_silero_vad(onnx=True)
    wav_tensor = read_audio(wav_path, sampling_rate=SAMPLE_RATE)
    print(f"Audio: {len(wav_tensor) / SAMPLE_RATE:.1f}s")

    speech_ts: list[dict] = get_speech_timestamps(
        wav_tensor,
        vad_model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=500,
        min_speech_duration_ms=250,
        max_speech_duration_s=30,
    )
    print(f"VAD: {len(speech_ts)} speech segments")

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(model_path, "encoder.int8.onnx"),
        decoder=os.path.join(model_path, "decoder.onnx"),
        joiner=os.path.join(model_path, "joiner.onnx"),
        tokens=os.path.join(model_path, "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=4,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
    )

    wav_np: np.ndarray = wav_tensor.numpy()
    entries: list[dict[str, int | str]] = []

    for i, ts in enumerate(speech_ts):
        seg = wav_np[ts["start"] : ts["end"]]
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, seg.tolist())
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()

        if text:
            entries.append(
                {
                    "start_ms": int(ts["start"] / SAMPLE_RATE * 1000),
                    "end_ms": int(ts["end"] / SAMPLE_RATE * 1000),
                    "text": text,
                }
            )
        if (i + 1) % 100 == 0:
            print(f"  ASR: {i + 1}/{len(speech_ts)}...")

    print(f"GigaAM v3: {len(entries)} text segments")
    return entries


# ------------------------------------------------------------------
# Text -> scene mapping
# ------------------------------------------------------------------


def map_text_to_scenes(
    entries: Sequence[dict[str, int | str]],
    scenes: Sequence[tuple[int, int]],
) -> list[str]:
    """Distribute text segments across scenes by time overlap.

    Args:
        entries: ``{start_ms, end_ms, text}``.
        scenes: ``(start_ms, end_ms)``.

    Returns:
        Combined text for each scene.
    """
    result: list[str] = []
    for s_start, s_end in scenes:
        parts = [str(e["text"]) for e in entries if max(int(e["start_ms"]), s_start) < min(int(e["end_ms"]), s_end)]
        result.append(" ".join(parts))

    non_empty = sum(1 for t in result if t.strip())
    print(f"Text mapped: {non_empty}/{len(result)} scenes have text")
    return result


def get_subtitles(
    video_path: str,
    subtitle_path: str | None,
    gigaam_model_dir: str,
) -> list[dict[str, int | str]]:
    """Load subtitles from file or run ASR.

    Args:
        video_path: Path to video.
        subtitle_path: Path to SRT/VTT or None.
        gigaam_model_dir: Directory for GigaAM model.

    Returns:
        List of ``{start_ms, end_ms, text}``.
    """
    if subtitle_path and os.path.exists(subtitle_path):
        ext = os.path.splitext(subtitle_path)[1].lower()
        parsers = {".srt": parse_srt, ".vtt": parse_vtt}
        if ext not in parsers:
            msg = f"Unsupported subtitle format: {ext}"
            raise ValueError(msg)
        return parsers[ext](subtitle_path)

    print("No subtitles found -> GigaAM v3 ASR")
    return run_gigaam_asr(video_path, gigaam_model_dir)
