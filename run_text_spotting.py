"""Standalone text spotting script — no project imports required.

Samples frames at fixed intervals from each video, runs batched OCR (OnnxTR),
embeds recognized text (sentence-transformers), saves to CSV.

Output CSV columns: video_id, start_ms, end_ms, text, embedding

Usage:
    python run_text_spotting.py --device cuda
    python run_text_spotting.py --device cuda --sample-interval 3 --ocr-batch 32
    python run_text_spotting.py --embed-model intfloat/multilingual-e5-small

Dependencies (pip install):
    onnxtr  sentence-transformers  torch  opencv-python  tqdm  numpy
    onnxruntime-gpu   (for --device cuda)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Must be set BEFORE any import of numpy/torch/onnxruntime
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import cv2
import numpy as np
import torch
from tqdm import tqdm


@dataclass
class Config:
    """Runtime options for standalone OCR extraction."""

    videos_dir: str = "dataset/video-rag/videos"
    output: str = "ocr_results.csv"
    device: str = "auto"
    embed_model: str = "intfloat/multilingual-e5-base"
    embed_batch_size: int = 64
    ocr_det: str = "db_mobilenet_v3_large"
    ocr_reco: str = "parseq"
    ocr_conf_min: float = 0.5
    ocr_batch: int = 8
    sample_interval: float = 5.0

    def resolve_device(self) -> str:
        """Resolve the effective execution device."""
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


# ── Frame sampling via ffmpeg (fast keyframe seeking) ────────────────────────


def get_video_duration(video_path: Path) -> float:
    """Get video duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def extract_frame_ffmpeg(video_path: Path, timestamp_sec: float) -> np.ndarray | None:
    """Extract a single frame at timestamp using ffmpeg (fast keyframe seek)."""
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-ss",
                str(timestamp_sec),
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-v",
                "quiet",
                "-",
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0 or not result.stdout:
            return None

        # Need dimensions — re-extract with image format
        result = subprocess.run(
            [
                "ffmpeg",
                "-ss",
                str(timestamp_sec),
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "bmp",
                "-v",
                "quiet",
                "-",
            ],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if result.returncode != 0 or not result.stdout:
            return None

        img_array = np.frombuffer(result.stdout, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def sample_video_frames(video_path: Path, interval_sec: float) -> list[tuple[np.ndarray, str, float]]:
    """Sample RGB frames at fixed intervals. Uses ffmpeg for fast seeking."""
    duration = get_video_duration(video_path)
    if duration <= 0:
        # Fallback to cv2
        return _sample_video_frames_cv2(video_path, interval_sec)

    video_id = video_path.stem
    results = []
    ts = 0.0
    while ts < duration:
        frame = extract_frame_ffmpeg(video_path, ts)
        if frame is not None:
            results.append((frame, video_id, ts))
        ts += interval_sec

    # If ffmpeg failed on all frames, try cv2 fallback
    if not results:
        return _sample_video_frames_cv2(video_path, interval_sec)
    return results


def _sample_video_frames_cv2(video_path: Path, interval_sec: float) -> list[tuple[np.ndarray, str, float]]:
    """Fallback: sample via cv2 with sequential read + skip (faster than seek)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = max(int(interval_sec * fps), 1)
    video_id = video_path.stem

    results = []
    frame_idx = 0
    next_grab = 0
    while frame_idx < total_frames:
        ret = cap.grab()
        if not ret:
            break
        if frame_idx == next_grab:
            ret, frame = cap.retrieve()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results.append((rgb, video_id, frame_idx / fps))
            next_grab += skip
        frame_idx += 1

    cap.release()
    return results


# ── OCR ──────────────────────────────────────────────────────────────────────


def load_ocr(cfg: Config) -> Any:
    """Create OCR predictor. Uses official OnnxTR GPU API.

    See: https://github.com/felixdittrich92/OnnxTR#gpu-support
    Install GPU: pip install "onnxtr[gpu]"
    """
    import onnxruntime as ort
    from onnxtr.models import EngineConfig, ocr_predictor

    available = ort.get_available_providers()
    print(f"OCR: onnxruntime providers = {available}")

    device = cfg.resolve_device()
    engine_config = None

    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider not available!\nFix: pip install 'onnxtr[gpu]'\nAvailable: {available}")

        # Official OnnxTR GPU configuration
        # https://github.com/felixdittrich92/OnnxTR#gpu-support
        general_options = ort.SessionOptions()
        general_options.enable_cpu_mem_arena = False

        engine_config = EngineConfig(
            session_options=general_options,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "cudnn_conv_algo_search": "DEFAULT",
                        "do_copy_in_default_stream": True,
                    },
                ),
                (
                    "CPUExecutionProvider",
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                ),
            ],
        )
        print("OCR: configured CUDAExecutionProvider")

    print(f"OCR: det={cfg.ocr_det}, reco={cfg.ocr_reco}")
    predictor = ocr_predictor(
        det_arch=cfg.ocr_det,
        reco_arch=cfg.ocr_reco,
        det_engine_cfg=engine_config,
        reco_engine_cfg=engine_config,
        clf_engine_cfg=engine_config,
    )

    # Verify active providers
    for label, submodel in [("det", predictor.det_predictor), ("reco", predictor.reco_predictor)]:
        model_obj = getattr(submodel, "model", submodel)
        runtime = getattr(model_obj, "runtime", None)
        if runtime and hasattr(runtime, "get_providers"):
            print(f"OCR {label}: ACTIVE = {runtime.get_providers()}")
        else:
            print(f"OCR {label}: could not verify provider")

    return predictor


def ocr_batch(ocr_model: Any, rgb_images: list[np.ndarray], conf_min: float) -> list[str]:
    """Run OCR on a batch of RGB images."""
    if not rgb_images:
        return []
    doc = ocr_model(rgb_images)
    results = []
    for page in doc.pages:
        words = [
            word.value for block in page.blocks for line in block.lines for word in line.words if word.confidence >= conf_min
        ]
        results.append(" ".join(words).strip())
    return results


# ── Embedder ─────────────────────────────────────────────────────────────────


def load_embedder(cfg: Config) -> tuple[Any, int]:
    from sentence_transformers import SentenceTransformer

    device = cfg.resolve_device()
    print(f"Embedder: {cfg.embed_model} on {device}")
    return SentenceTransformer(cfg.embed_model, device=device), cfg.embed_batch_size


# ── CSV output ───────────────────────────────────────────────────────────────


def write_csv(records: list[dict], embeddings: np.ndarray, output_path: str) -> None:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "start_ms", "end_ms", "text", "embedding"])
        for rec, emb in zip(records, embeddings):
            writer.writerow(
                [
                    rec["video_id"],
                    rec["start_ms"],
                    rec["end_ms"],
                    rec["text"],
                    json.dumps(emb.tolist()),
                ]
            )


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Text spotting → CSV")
    parser.add_argument("--videos-dir", type=str, default="dataset/video-rag/videos")
    parser.add_argument("--output", type=str, default="ocr_results.csv")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--embed-model", type=str, default="intfloat/multilingual-e5-base")
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument("--ocr-det", type=str, default="db_mobilenet_v3_large")
    parser.add_argument("--ocr-reco", type=str, default="parseq")
    parser.add_argument("--ocr-conf-min", type=float, default=0.5)
    parser.add_argument("--ocr-batch", type=int, default=8, help="Frames per OCR batch")
    parser.add_argument("--sample-interval", type=float, default=5.0)
    args = parser.parse_args()

    cfg = Config(
        videos_dir=args.videos_dir,
        output=args.output,
        device=args.device,
        embed_model=args.embed_model,
        embed_batch_size=args.embed_batch_size,
        ocr_det=args.ocr_det,
        ocr_reco=args.ocr_reco,
        ocr_conf_min=args.ocr_conf_min,
        ocr_batch=args.ocr_batch,
        sample_interval=args.sample_interval,
    )

    videos_dir = Path(cfg.videos_dir)
    video_paths = sorted(p for p in videos_dir.iterdir() if p.is_file())
    print(f"Videos: {len(video_paths)}, interval: {cfg.sample_interval}s, OCR batch: {cfg.ocr_batch}")

    ocr_model = load_ocr(cfg)
    embedder, embed_bs = load_embedder(cfg)

    # Phase 1: collect all frames from all videos (ffmpeg fast seek)
    print("Sampling frames...")
    all_frames: list[tuple[np.ndarray, str, float]] = []
    for vp in tqdm(video_paths, desc="Reading videos", unit="vid"):
        all_frames.extend(sample_video_frames(vp, cfg.sample_interval))
    print(f"Total frames: {len(all_frames)}")

    if not all_frames:
        print("No frames. Exiting.")
        return

    # Phase 2: batched OCR
    print("Running batched OCR...")
    raw_records: list[dict] = []
    for i in tqdm(range(0, len(all_frames), cfg.ocr_batch), desc="OCR", unit="batch"):
        batch = all_frames[i : i + cfg.ocr_batch]
        rgb_images = [f[0] for f in batch]
        texts = ocr_batch(ocr_model, rgb_images, cfg.ocr_conf_min)

        for (_, video_id, ts), text in zip(batch, texts):
            if not text:
                continue
            raw_records.append(
                {
                    "video_id": video_id,
                    "start_ms": int(ts * 1000),
                    "end_ms": int((ts + cfg.sample_interval) * 1000),
                    "text": text,
                }
            )

    print(f"OCR done: {len(all_frames)} frames → {len(raw_records)} with text.")
    if not raw_records:
        print("No text found. Exiting.")
        return

    # Phase 3: batch embed
    print("Embedding texts...")
    texts = [r["text"] for r in raw_records]
    vectors = embedder.encode(texts, batch_size=embed_bs, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.asarray(vectors, dtype=np.float32)

    # Phase 4: write CSV
    write_csv(raw_records, embeddings, cfg.output)
    print(f"Saved {len(raw_records)} rows to {cfg.output}")


if __name__ == "__main__":
    main()
