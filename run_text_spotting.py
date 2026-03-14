"""Standalone scene-first text spotting preprocessor.

This script:
1. Splits videos into scenes via PySceneDetect.
2. Caches scene boundaries on disk.
3. Samples a small number of frames inside each scene.
4. Runs batched OCR on sampled frames.
5. Aggregates OCR text per scene.
6. Embeds each unique scene text once and writes scene-level CSV output.

Output CSV columns:
- ``video_id``
- ``start_ms``
- ``end_ms``
- ``text``
- ``embedding``

Examples:
    python run_text_spotting.py --device cuda
    python run_text_spotting.py --scene-detector adaptive --scene-samples-max 3
    python run_text_spotting.py --ocr-backend onnxtr --ocr-det fast_tiny --ocr-reco crnn_mobilenet_v3_small
    python run_text_spotting.py --embed-model intfloat/multilingual-e5-small
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent import futures
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# Must be set BEFORE any import of numpy/torch/onnxruntime.
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
import torch
from tqdm import tqdm

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
SCENE_CACHE_VERSION = 1
type SampleMode = Literal["auto", "seek", "sequential"]
type SceneDetectorType = Literal["adaptive", "content", "threshold"]
type OcrBackend = Literal["onnxtr", "doctr"]


@dataclass(slots=True)
class Config:
    """Runtime configuration for scene-first text spotting preprocessing."""

    videos_dir: str = "dataset/video-rag/videos"
    output: str = "ocr_results.csv"
    scene_cache_dir: str = "output/text_spotting_scene_cache"
    device: str = "auto"
    embed_model: str = "intfloat/multilingual-e5-base"
    embed_batch_size: int = 128
    ocr_backend: OcrBackend = "onnxtr"
    ocr_det: str = "db_mobilenet_v3_large"
    ocr_reco: str = "parseq"
    ocr_conf_min: float = 0.5
    ocr_batch: int = 64
    sample_interval: float = 5.0
    sample_mode: SampleMode = "auto"
    max_side: int = 960
    min_text_chars: int = 2
    prefetch_batches: int = 16
    sample_workers: int = 8
    opencv_threads: int = 1
    fp16: bool = True
    auto_seek_min_duration_sec: float = 900.0
    scene_detector: SceneDetectorType = "adaptive"
    scene_min_sec: float = 5.0
    scene_max_sec: float = 45.0
    scene_samples_max: int = 3

    def resolve_device(self) -> str:
        """Return the effective runtime device."""
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


@dataclass(slots=True)
class SceneSpan:
    """One detected scene interval."""

    start_ms: int
    end_ms: int


@dataclass(slots=True)
class SceneSample:
    """One sampled frame associated with a specific scene."""

    image_rgb: np.ndarray
    video_id: str
    scene_start_ms: int
    scene_end_ms: int


@dataclass(slots=True)
class ScenePlanEntry:
    """Plan entry describing where to sample one scene frame."""

    frame_idx: int
    scene_start_ms: int
    scene_end_ms: int


@dataclass(slots=True)
class TextSpotRecord:
    """Scene-level OCR record ready for embedding and export."""

    video_id: str
    start_ms: int
    end_ms: int
    text: str


@dataclass(slots=True)
class SceneAccumulator:
    """Mutable accumulator for OCR text within one scene."""

    video_id: str
    start_ms: int
    end_ms: int
    texts: list[str] = field(default_factory=list)
    seen_texts: set[str] = field(default_factory=set)


@dataclass(slots=True)
class SampledVideo:
    """All scene samples for one video together with scene counts."""

    samples: list[SceneSample]
    scene_count: int


def parse_args() -> Config:
    """Parse CLI arguments into a typed config."""
    parser = argparse.ArgumentParser(description="Scene-first text spotting preprocessing -> CSV")
    parser.add_argument("--videos-dir", type=str, default="dataset/video-rag/videos")
    parser.add_argument("--output", type=str, default="ocr_results.csv")
    parser.add_argument("--scene-cache-dir", type=str, default="output/text_spotting_scene_cache")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--embed-model", type=str, default="intfloat/multilingual-e5-base")
    parser.add_argument("--embed-batch-size", type=int, default=128)
    parser.add_argument(
        "--ocr-backend",
        choices=("onnxtr", "doctr"),
        default="onnxtr",
        help="OCR runtime backend. 'onnxtr' matches the upstream script, 'doctr' is kept as a fallback.",
    )
    parser.add_argument("--ocr-det", type=str, default="db_mobilenet_v3_large")
    parser.add_argument("--ocr-reco", type=str, default="parseq")
    parser.add_argument("--ocr-conf-min", type=float, default=0.5)
    parser.add_argument("--ocr-batch", type=int, default=64, help="Frames per OCR batch")
    parser.add_argument("--sample-interval", type=float, default=5.0, help="Target scene sampling interval in seconds")
    parser.add_argument("--sample-mode", choices=("auto", "seek", "sequential"), default="auto")
    parser.add_argument("--max-side", type=int, default=960, help="Resize frames before OCR; 0 disables resizing")
    parser.add_argument("--min-text-chars", type=int, default=2, help="Drop OCR outputs shorter than this threshold")
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=16,
        help="How many sampled frame batches to prefetch while GPU/CPU OCR is running",
    )
    parser.add_argument(
        "--sample-workers",
        type=int,
        default=8,
        help="How many videos to process in parallel while preparing OCR batches",
    )
    parser.add_argument(
        "--opencv-threads",
        type=int,
        default=1,
        help="Global OpenCV thread limit; keep low when using multiple sample workers",
    )
    parser.add_argument(
        "--auto-seek-min-duration-sec",
        type=float,
        default=900.0,
        help="In auto mode prefer seek only for videos at least this long; shorter videos use sequential readback",
    )
    parser.add_argument(
        "--scene-detector",
        choices=("adaptive", "content", "threshold"),
        default="adaptive",
        help="PySceneDetect detector to use for the canonical scene split",
    )
    parser.add_argument("--scene-min-sec", type=float, default=5.0, help="Merge scenes shorter than this threshold")
    parser.add_argument("--scene-max-sec", type=float, default=45.0, help="Split scenes longer than this threshold")
    parser.add_argument(
        "--scene-samples-max",
        type=int,
        default=3,
        help="Maximum OCR samples to take within one final scene",
    )
    parser.add_argument("--no-fp16", action="store_true", help="Disable half precision on CUDA")
    args = parser.parse_args()
    return Config(
        videos_dir=args.videos_dir,
        output=args.output,
        scene_cache_dir=args.scene_cache_dir,
        device=args.device,
        embed_model=args.embed_model,
        embed_batch_size=args.embed_batch_size,
        ocr_backend=args.ocr_backend,
        ocr_det=args.ocr_det,
        ocr_reco=args.ocr_reco,
        ocr_conf_min=args.ocr_conf_min,
        ocr_batch=args.ocr_batch,
        sample_interval=args.sample_interval,
        sample_mode=args.sample_mode,
        max_side=args.max_side,
        min_text_chars=args.min_text_chars,
        prefetch_batches=max(0, args.prefetch_batches),
        sample_workers=max(1, args.sample_workers),
        opencv_threads=max(0, args.opencv_threads),
        fp16=not args.no_fp16,
        auto_seek_min_duration_sec=args.auto_seek_min_duration_sec,
        scene_detector=args.scene_detector,
        scene_min_sec=args.scene_min_sec,
        scene_max_sec=args.scene_max_sec,
        scene_samples_max=max(1, args.scene_samples_max),
    )


def iter_video_paths(videos_dir: Path) -> list[Path]:
    """Return sorted local video files from the configured directory."""
    return sorted(path for path in videos_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)


def resize_for_ocr(frame_bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Resize a BGR frame to a bounded max side and convert it to contiguous RGB."""
    if max_side > 0:
        height, width = frame_bgr.shape[:2]
        longest_side = max(height, width)
        if longest_side > max_side:
            scale = max_side / float(longest_side)
            target_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            frame_bgr = cv2.resize(frame_bgr, target_size, interpolation=cv2.INTER_AREA)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(frame_rgb)


def open_video_capture(video_path: Path) -> cv2.VideoCapture:
    """Open a video capture while explicitly disabling OpenCV hw acceleration."""
    params: list[int] = []
    if hasattr(cv2, "CAP_PROP_HW_ACCELERATION") and hasattr(cv2, "VIDEO_ACCELERATION_NONE"):
        params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]

    if params:
        try:
            return cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG, params)
        except (TypeError, cv2.error):
            return cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)

    return cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)


def scene_cache_path(video_path: Path, cfg: Config) -> Path:
    """Return the cache path for the given video and scene configuration."""
    digest = hashlib.sha256(str(video_path.resolve()).encode("utf-8")).hexdigest()[:12]
    stem = video_path.stem.replace(" ", "_")
    suffix = f"{cfg.scene_detector}_min{cfg.scene_min_sec:g}_max{cfg.scene_max_sec:g}"
    return Path(cfg.scene_cache_dir) / f"{stem}.{digest}.{suffix}.json"


def load_scene_cache(video_path: Path, cfg: Config) -> list[SceneSpan] | None:
    """Load cached scenes if the cache is valid for the current video and config."""
    cache_path = scene_cache_path(video_path, cfg)
    if not cache_path.exists():
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    stat = video_path.stat()
    expected_meta = {
        "version": SCENE_CACHE_VERSION,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "detector": cfg.scene_detector,
        "min_sec": cfg.scene_min_sec,
        "max_sec": cfg.scene_max_sec,
    }
    meta = payload.get("meta", {})
    if any(meta.get(key) != value for key, value in expected_meta.items()):
        return None

    try:
        scenes = [SceneSpan(start_ms=int(item["start_ms"]), end_ms=int(item["end_ms"])) for item in payload["scenes"]]
    except (KeyError, TypeError, ValueError):
        return None
    return scenes or None


def save_scene_cache(video_path: Path, cfg: Config, scenes: Sequence[SceneSpan]) -> None:
    """Persist scene boundaries to disk for reuse across OCR runs."""
    cache_path = scene_cache_path(video_path, cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    stat = video_path.stat()
    payload = {
        "meta": {
            "version": SCENE_CACHE_VERSION,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "detector": cfg.scene_detector,
            "min_sec": cfg.scene_min_sec,
            "max_sec": cfg.scene_max_sec,
        },
        "scenes": [{"start_ms": scene.start_ms, "end_ms": scene.end_ms} for scene in scenes],
    }
    cache_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def make_scene_detector(detector_type: SceneDetectorType, fps: float, min_sec: float) -> Any:
    """Construct a PySceneDetect detector using the shared team configuration."""
    from scenedetect.detectors import AdaptiveDetector, ContentDetector, ThresholdDetector

    min_scene_len = max(1, int(round(min_sec * fps)))
    if detector_type == "adaptive":
        return AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=min_scene_len)
    if detector_type == "content":
        return ContentDetector(threshold=27.0, min_scene_len=min_scene_len)
    return ThresholdDetector(threshold=12)


def merge_and_split_scenes(raw_scenes: Sequence[SceneSpan], *, min_sec: float, max_sec: float) -> list[SceneSpan]:
    """Merge very short scenes and split scenes that are too long."""
    if not raw_scenes:
        return []

    min_ms = int(round(min_sec * 1000.0))
    max_ms = int(round(max_sec * 1000.0))

    merged: list[SceneSpan] = []
    for scene in raw_scenes:
        if merged and (scene.end_ms - merged[-1].start_ms) < min_ms:
            merged[-1] = SceneSpan(start_ms=merged[-1].start_ms, end_ms=scene.end_ms)
        else:
            merged.append(scene)

    final: list[SceneSpan] = []
    for scene in merged:
        duration_ms = scene.end_ms - scene.start_ms
        if duration_ms <= max_ms:
            final.append(scene)
            continue

        split_start = scene.start_ms
        while split_start < scene.end_ms:
            split_end = min(split_start + max_ms, scene.end_ms)
            final.append(SceneSpan(start_ms=split_start, end_ms=split_end))
            split_start = split_end
    return final


def detect_scenes(video_path: Path, cfg: Config) -> list[SceneSpan]:
    """Detect canonical scenes via PySceneDetect."""
    from scenedetect import SceneManager, open_video

    video = open_video(str(video_path), backend="opencv")
    fps = float(video.frame_rate or 25.0)
    manager = SceneManager()
    manager.add_detector(make_scene_detector(cfg.scene_detector, fps=fps, min_sec=cfg.scene_min_sec))
    manager.detect_scenes(video, show_progress=False)

    raw_scene_list = manager.get_scene_list(start_in_scene=True)
    raw_scenes = [
        SceneSpan(start_ms=int(start.get_seconds() * 1000.0), end_ms=int(end.get_seconds() * 1000.0))
        for start, end in raw_scene_list
        if end.get_seconds() > start.get_seconds()
    ]

    final_scenes = merge_and_split_scenes(raw_scenes, min_sec=cfg.scene_min_sec, max_sec=cfg.scene_max_sec)
    if not final_scenes:
        raise RuntimeError(f"PySceneDetect produced no scenes for {video_path}")
    return final_scenes


def load_or_detect_scenes(video_path: Path, cfg: Config) -> list[SceneSpan]:
    """Load cached scene boundaries or detect them when cache is missing."""
    cached = load_scene_cache(video_path, cfg)
    if cached is not None:
        return cached

    scenes = detect_scenes(video_path, cfg)
    save_scene_cache(video_path, cfg, scenes)
    return scenes


def choose_sample_mode(
    sample_mode: SampleMode,
    *,
    total_frames: int,
    planned_frames: int,
    duration_ms: int,
    auto_seek_min_duration_sec: float,
) -> SampleMode:
    """Pick the frame readback mode for planned scene samples."""
    if sample_mode != "auto":
        return sample_mode

    if duration_ms > 0 and duration_ms < int(auto_seek_min_duration_sec * 1000.0):
        return "sequential"

    if planned_frames > 0 and total_frames > 0 and (total_frames / planned_frames) >= 96:
        return "seek"
    return "sequential"


def build_scene_sampling_plan(
    scenes: Sequence[SceneSpan],
    *,
    fps: float,
    total_frames: int,
    cfg: Config,
) -> list[ScenePlanEntry]:
    """Build scene-aligned sampling timestamps for OCR."""
    interval_ms = max(1, int(round(cfg.sample_interval * 1000.0)))
    plan: list[ScenePlanEntry] = []

    for scene in scenes:
        duration_ms = max(1, scene.end_ms - scene.start_ms)
        target_samples = max(1, min(cfg.scene_samples_max, math.ceil(duration_ms / interval_ms)))
        frame_indices: set[int] = set()

        for sample_idx in range(target_samples):
            fraction = (sample_idx + 0.5) / target_samples
            sample_ms = scene.start_ms + int(round(duration_ms * fraction))
            sample_ms = min(max(scene.start_ms, sample_ms), max(scene.start_ms, scene.end_ms - 1))
            frame_idx = int(round((sample_ms / 1000.0) * fps))
            if total_frames > 0:
                frame_idx = min(max(0, frame_idx), max(0, total_frames - 1))
            if frame_idx in frame_indices:
                continue
            frame_indices.add(frame_idx)
            plan.append(ScenePlanEntry(frame_idx=frame_idx, scene_start_ms=scene.start_ms, scene_end_ms=scene.end_ms))

    plan.sort(key=lambda item: item.frame_idx)
    return plan


def sample_scene_frames(video_path: Path, cfg: Config) -> SampledVideo:
    """Sample OCR frames inside canonical scenes for one video."""
    scenes = load_or_detect_scenes(video_path, cfg)
    cap = open_video_capture(video_path)
    if not cap.isOpened():
        return SampledVideo(samples=[], scene_count=len(scenes))

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int(round((total_frames / fps) * 1000.0)) if total_frames > 0 else 0
        plan = build_scene_sampling_plan(scenes, fps=fps, total_frames=total_frames, cfg=cfg)
        mode = choose_sample_mode(
            cfg.sample_mode,
            total_frames=total_frames,
            planned_frames=len(plan),
            duration_ms=duration_ms,
            auto_seek_min_duration_sec=cfg.auto_seek_min_duration_sec,
        )
        if mode == "seek":
            samples = list(sample_scene_frames_seek(cap, video_path.stem, plan, cfg.max_side))
        else:
            samples = list(sample_scene_frames_sequential(cap, video_path.stem, plan, cfg.max_side))
    finally:
        cap.release()

    return SampledVideo(samples=samples, scene_count=len(scenes))


def sample_scene_frames_seek(
    cap: cv2.VideoCapture,
    video_id: str,
    plan: Sequence[ScenePlanEntry],
    max_side: int,
) -> Iterator[SceneSample]:
    """Read planned scene samples using direct random seeks."""
    for entry in plan:
        cap.set(cv2.CAP_PROP_POS_FRAMES, entry.frame_idx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        yield SceneSample(
            image_rgb=resize_for_ocr(frame_bgr, max_side),
            video_id=video_id,
            scene_start_ms=entry.scene_start_ms,
            scene_end_ms=entry.scene_end_ms,
        )


def sample_scene_frames_sequential(
    cap: cv2.VideoCapture,
    video_id: str,
    plan: Sequence[ScenePlanEntry],
    max_side: int,
) -> Iterator[SceneSample]:
    """Read planned scene samples in one sequential pass over the video."""
    if not plan:
        return

    plan_iter = iter(plan)
    current = next(plan_iter, None)
    frame_idx = 0

    while current is not None and cap.grab():
        if frame_idx == current.frame_idx:
            ok, frame_bgr = cap.retrieve()
            if ok and frame_bgr is not None:
                yield SceneSample(
                    image_rgb=resize_for_ocr(frame_bgr, max_side),
                    video_id=video_id,
                    scene_start_ms=current.scene_start_ms,
                    scene_end_ms=current.scene_end_ms,
                )
            current = next(plan_iter, None)
        frame_idx += 1


def iter_sampled_videos(video_paths: Sequence[Path], cfg: Config) -> Iterator[SampledVideo]:
    """Yield sampled scene frames for each video, optionally in parallel."""
    if cfg.sample_workers <= 1:
        for video_path in tqdm(video_paths, desc="Sampling videos", unit="video"):
            yield sample_scene_frames(video_path, cfg)
        return

    video_iter = iter(video_paths)
    pending: dict[futures.Future[SampledVideo], Path] = {}

    with (
        futures.ThreadPoolExecutor(max_workers=cfg.sample_workers, thread_name_prefix="scene-video") as executor,
        tqdm(
            total=len(video_paths),
            desc="Sampling videos",
            unit="video",
        ) as progress,
    ):
        for _ in range(min(cfg.sample_workers, len(video_paths))):
            try:
                video_path = next(video_iter)
            except StopIteration:
                break
            pending[executor.submit(sample_scene_frames, video_path, cfg)] = video_path

        while pending:
            done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
            for future in done:
                pending.pop(future)
                yield future.result()
                progress.update(1)

                try:
                    next_video_path = next(video_iter)
                except StopIteration:
                    continue
                pending[executor.submit(sample_scene_frames, next_video_path, cfg)] = next_video_path


def iter_frame_batches(video_paths: Sequence[Path], cfg: Config) -> Iterator[tuple[list[SceneSample], int]]:
    """Yield bounded OCR-ready frame batches and the cumulative scene count they cover."""
    batch: list[SceneSample] = []
    batch_scene_count = 0
    for sampled_video in iter_sampled_videos(video_paths, cfg):
        batch_scene_count += sampled_video.scene_count
        for sample in sampled_video.samples:
            batch.append(sample)
            if len(batch) >= cfg.ocr_batch:
                yield batch, batch_scene_count
                batch = []
                batch_scene_count = 0
    if batch:
        yield batch, batch_scene_count


def prefetched_frame_batches(video_paths: Sequence[Path], cfg: Config) -> Iterator[tuple[list[SceneSample], int]]:
    """Prefetch OCR batches in a background thread to overlap scene prep and OCR."""
    if cfg.prefetch_batches <= 0:
        yield from iter_frame_batches(video_paths, cfg)
        return

    sentinel = object()
    batch_queue: queue.Queue[tuple[list[SceneSample], int] | object] = queue.Queue(maxsize=cfg.prefetch_batches)
    error_holder: list[BaseException] = []

    def producer() -> None:
        try:
            for batch in iter_frame_batches(video_paths, cfg):
                batch_queue.put(batch)
        except BaseException as exc:  # pragma: no cover - surfaced in consumer
            error_holder.append(exc)
        finally:
            batch_queue.put(sentinel)

    thread = threading.Thread(target=producer, name="scene-prefetch", daemon=True)
    thread.start()

    while True:
        item = batch_queue.get()
        if item is sentinel:
            break
        if error_holder:
            raise RuntimeError("Scene sampling failed in background worker") from error_holder[0]
        yield item

    if error_holder:
        raise RuntimeError("Scene sampling failed in background worker") from error_holder[0]


def load_ocr(cfg: Config) -> Any:
    """Load the OCR predictor on the requested device."""
    if cfg.ocr_backend == "onnxtr":
        return load_ocr_onnxtr(cfg)
    return load_ocr_doctr(cfg)


def load_ocr_onnxtr(cfg: Config) -> Any:
    """Load the upstream OnnxTR OCR pipeline with explicit CUDA provider config."""
    try:
        import onnxruntime as ort
        from onnxtr.models import EngineConfig, ocr_predictor
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise SystemExit("Missing dependency 'onnxtr'. Install it before running this script.") from exc

    device = cfg.resolve_device()
    available = ort.get_available_providers()
    print(f"OCR backend: onnxtr ({cfg.ocr_det}/{cfg.ocr_reco}) on {device}")
    print(f"OCR providers available: {available}")

    engine_config = None
    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise SystemExit(
                "CUDAExecutionProvider not available for onnxtr. "
                "Install GPU runtime, for example 'onnxtr[gpu]' / 'onnxruntime-gpu'."
            )

        session_options = ort.SessionOptions()
        session_options.enable_cpu_mem_arena = False
        engine_config = EngineConfig(
            session_options=session_options,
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

    predictor = ocr_predictor(
        det_arch=cfg.ocr_det,
        reco_arch=cfg.ocr_reco,
        det_engine_cfg=engine_config,
        reco_engine_cfg=engine_config,
        clf_engine_cfg=engine_config,
    )

    for label, submodel in [("det", predictor.det_predictor), ("reco", predictor.reco_predictor)]:
        model_obj = getattr(submodel, "model", submodel)
        runtime = getattr(model_obj, "runtime", None)
        if runtime and hasattr(runtime, "get_providers"):
            print(f"OCR {label}: active providers = {runtime.get_providers()}")
        else:
            print(f"OCR {label}: provider verification unavailable")

    return predictor


def load_ocr_doctr(cfg: Config) -> Any:
    """Load doctr OCR as a fallback backend."""
    try:
        from doctr.models import ocr_predictor
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise SystemExit("Missing dependency 'python-doctr'. Install it before running this script.") from exc

    device = cfg.resolve_device()
    print(f"OCR backend: doctr ({cfg.ocr_det}/{cfg.ocr_reco}) on {device}")
    predictor = ocr_predictor(det_arch=cfg.ocr_det, reco_arch=cfg.ocr_reco, pretrained=True)
    predictor.eval()

    if device == "cuda":
        predictor = predictor.cuda()
        if cfg.fp16 and hasattr(predictor, "half"):
            predictor = predictor.half()

    return predictor


def run_ocr_batch(ocr_model: Any, rgb_images: Sequence[np.ndarray], *, conf_min: float, device: str, fp16: bool) -> list[str]:
    """Run OCR on a batch of images and return one cleaned string per frame."""
    if not rgb_images:
        return []

    autocast_context = torch.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" and fp16 else nullcontext()
    with torch.inference_mode(), autocast_context:
        doc = ocr_model(list(rgb_images))

    results: list[str] = []
    for page in doc.pages:
        words = [
            word.value for block in page.blocks for line in block.lines for word in line.words if word.confidence >= conf_min
        ]
        results.append(normalize_ocr_text(" ".join(words)))
    return results


def normalize_ocr_text(text: str) -> str:
    """Collapse OCR whitespace for stable dedupe and export."""
    return " ".join(text.split()).strip()


def add_scene_text(
    accumulators: dict[tuple[str, int, int], SceneAccumulator],
    sample: SceneSample,
    text: str,
) -> None:
    """Add OCR text to the owning scene, deduplicating repeated samples."""
    key = (sample.video_id, sample.scene_start_ms, sample.scene_end_ms)
    if key not in accumulators:
        accumulators[key] = SceneAccumulator(
            video_id=sample.video_id,
            start_ms=sample.scene_start_ms,
            end_ms=sample.scene_end_ms,
        )

    accumulator = accumulators[key]
    if text in accumulator.seen_texts:
        return
    accumulator.seen_texts.add(text)
    accumulator.texts.append(text)


def build_records(accumulators: dict[tuple[str, int, int], SceneAccumulator]) -> list[TextSpotRecord]:
    """Convert accumulated scene OCR text into sorted scene-level records."""
    records = [
        TextSpotRecord(
            video_id=acc.video_id,
            start_ms=acc.start_ms,
            end_ms=acc.end_ms,
            text=" ".join(acc.texts).strip(),
        )
        for acc in accumulators.values()
        if acc.texts
    ]
    records.sort(key=lambda record: (record.video_id, record.start_ms, record.end_ms))
    return records


def collect_ocr_records(video_paths: Sequence[Path], cfg: Config) -> tuple[list[TextSpotRecord], int, int]:
    """Run scene-first OCR over videos and return one record per scene with text."""
    device = cfg.resolve_device()
    ocr_model = load_ocr(cfg)
    sampled_frames = 0
    planned_scenes = 0
    accumulators: dict[tuple[str, int, int], SceneAccumulator] = {}
    started_at = time.perf_counter()

    try:
        for batch, batch_scene_count in tqdm(prefetched_frame_batches(video_paths, cfg), desc="OCR", unit="batch"):
            sampled_frames += len(batch)
            planned_scenes += batch_scene_count
            texts = run_ocr_batch(
                ocr_model,
                [sample.image_rgb for sample in batch],
                conf_min=cfg.ocr_conf_min,
                device=device,
                fp16=cfg.fp16,
            )
            for sample, text in zip(batch, texts, strict=True):
                if len(text) < cfg.min_text_chars:
                    continue
                add_scene_text(accumulators, sample, text)
    finally:
        del ocr_model
        if device == "cuda":
            torch.cuda.empty_cache()

    elapsed_sec = max(time.perf_counter() - started_at, 1e-6)
    print(
        f"OCR throughput: {sampled_frames / elapsed_sec:.1f} sampled frames/s, "
        f"{planned_scenes / elapsed_sec:.1f} planned scenes/s"
    )
    return build_records(accumulators), sampled_frames, planned_scenes


def load_embedder(cfg: Config) -> Any:
    """Load the sentence-transformers embedder after OCR to save GPU memory."""
    from sentence_transformers import SentenceTransformer

    device = cfg.resolve_device()
    print(f"Embedder: {cfg.embed_model} on {device}")
    model = SentenceTransformer(cfg.embed_model, device=device)
    if device == "cuda" and cfg.fp16 and hasattr(model, "half"):
        model = model.half()
    return model


def encode_unique_texts(records: Sequence[TextSpotRecord], cfg: Config) -> dict[str, np.ndarray]:
    """Encode each distinct scene text once and reuse the vector everywhere."""
    unique_texts = sorted({record.text for record in records})
    if not unique_texts:
        return {}

    embedder = load_embedder(cfg)
    try:
        vectors = embedder.encode(
            unique_texts,
            batch_size=cfg.embed_batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    finally:
        del embedder
        if cfg.resolve_device() == "cuda":
            torch.cuda.empty_cache()

    matrix = np.asarray(vectors, dtype=np.float32)
    return {text: matrix[idx] for idx, text in enumerate(unique_texts)}


def write_csv(records: Sequence[TextSpotRecord], embeddings_by_text: dict[str, np.ndarray], output_path: Path) -> None:
    """Write scene-level OCR records and serialized embeddings to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized_embeddings = {
        text: json.dumps(embedding.tolist(), separators=(",", ":")) for text, embedding in embeddings_by_text.items()
    }

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "start_ms", "end_ms", "text", "embedding"])
        for record in records:
            writer.writerow(
                [
                    record.video_id,
                    record.start_ms,
                    record.end_ms,
                    record.text,
                    serialized_embeddings[record.text],
                ],
            )


def main() -> None:
    """Run scene-first text spotting preprocessing end to end."""
    cfg = parse_args()
    cv2.setNumThreads(cfg.opencv_threads)
    if cfg.resolve_device() == "cuda":
        torch.backends.cudnn.benchmark = True

    videos_dir = Path(cfg.videos_dir)
    if not videos_dir.exists():
        raise SystemExit(f"Videos directory does not exist: {videos_dir}")

    video_paths = iter_video_paths(videos_dir)
    if not video_paths:
        raise SystemExit(f"No supported video files found in: {videos_dir}")

    resolved_device = cfg.resolve_device()
    print(
        "Videos: "
        f"{len(video_paths)}, scene detector: {cfg.scene_detector}, "
        f"OCR batch: {cfg.ocr_batch}, mode: {cfg.sample_mode}, device: {resolved_device}"
    )
    print(
        f"Scene policy: min={cfg.scene_min_sec:g}s, max={cfg.scene_max_sec:g}s, "
        f"samples_max={cfg.scene_samples_max}, target_interval={cfg.sample_interval:g}s"
    )
    print(f"Sampling workers: {cfg.sample_workers}, OpenCV threads: {cfg.opencv_threads}")
    print(f"Scene cache: {cfg.scene_cache_dir}")
    if cfg.sample_mode == "auto":
        print(f"Auto sampling: seek only for videos >= {cfg.auto_seek_min_duration_sec:.0f}s")
    if cfg.max_side > 0:
        print(f"Frame resize: max side {cfg.max_side}px")

    records, sampled_frames, planned_scenes = collect_ocr_records(video_paths, cfg)
    print(f"OCR done: {planned_scenes} planned scenes, {sampled_frames} sampled frames -> {len(records)} scenes with text.")
    if not records:
        print("No text found. Exiting.")
        return

    embeddings_by_text = encode_unique_texts(records, cfg)
    print(f"Embedding done: {len(embeddings_by_text)} unique scene texts.")

    output_path = Path(cfg.output)
    write_csv(records, embeddings_by_text, output_path)
    print(f"Saved {len(records)} rows to {output_path}")


if __name__ == "__main__":
    main()
