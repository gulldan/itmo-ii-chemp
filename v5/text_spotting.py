"""Text spotting module for OCR-based video fragment retrieval.

For each video file:
  1. PySceneDetect splits the video into scenes (start_ms / end_ms)
  2. OnnxTR reads text from the middle frame of each scene
  3. An embedder encodes the recognized text

Output: list of TextSpotRecord with video_id, start_ms, end_ms, text, embedding.
"""

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import torch
from loguru import logger
from onnxtr.models import ocr_predictor
from onnxtr.models.engine import EngineConfig
from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ── Configuration ────────────────────────────────────────────────────────────


@dataclass
class TextSpottingConfig:
    """Configuration for the text spotting pipeline.

    Attributes:
        scene_threshold: Content detector sensitivity (lower = more cuts).
        ocr_conf_min: Minimum OCR word confidence to keep.
        ocr_det_arch: OnnxTR detection backbone.
        ocr_reco_arch: OnnxTR recognition backbone.
        embed_model_name: Sentence-transformers model for text embedding.
        embed_batch_size: Batch size for the embedder.
        device: Device for embedding model ('auto', 'cuda', 'cpu').
    """

    scene_threshold: float = 27.0
    ocr_conf_min: float = 0.5
    ocr_det_arch: str = "db_mobilenet_v3_large"
    ocr_reco_arch: str = "parseq"
    embed_model_name: str = "intfloat/multilingual-e5-base"
    embed_batch_size: int = 64
    device: str = "auto"

    def resolve_device(self) -> str:
        """Resolve 'auto' to a concrete device string."""
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


# ── Data contract ────────────────────────────────────────────────────────────


@dataclass
class TextSpotRecord:
    """Single OCR detection from a video scene.

    Attributes:
        video_id: Stem of the video file name.
        start_ms: Scene start timestamp in milliseconds.
        end_ms: Scene end timestamp in milliseconds.
        text: Recognized text from the middle frame.
        embedding: Dense embedding vector for the recognized text.
    """

    video_id: str
    start_ms: int
    end_ms: int
    text: str
    embedding: np.ndarray


# ── Abstract interfaces ──────────────────────────────────────────────────────


class OCREngine(ABC):
    """Interface for OCR engines that extract text from a BGR frame."""

    @abstractmethod
    def recognize(self, frame_bgr: np.ndarray) -> str:
        """Return recognized text from a BGR image."""


class TextEmbedder(ABC):
    """Interface for batch text embedding."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return (N, dim) normalized float32 embeddings."""


# ── Concrete implementations ─────────────────────────────────────────────────


class OnnxTROCR(OCREngine):
    """OnnxTR-based OCR (DBNet + PARSeq by default)."""

    def __init__(self, cfg: TextSpottingConfig) -> None:
        device = cfg.resolve_device()
        engine_cfg = None
        if device == "cuda":
            engine_cfg = EngineConfig(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            logger.info("OnnxTR OCR will use CUDA")

        logger.info("Loading OnnxTR OCR: det={}, reco={}", cfg.ocr_det_arch, cfg.ocr_reco_arch)
        self._model = ocr_predictor(
            det_arch=cfg.ocr_det_arch,
            reco_arch=cfg.ocr_reco_arch,
            det_engine_cfg=engine_cfg,
            reco_engine_cfg=engine_cfg,
        )
        self._conf_min = cfg.ocr_conf_min

    def recognize(self, frame_bgr: np.ndarray) -> str:
        """Run OCR on one BGR frame and return normalized text."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        doc = self._model([rgb])
        words = [
            word.value
            for page in doc.pages
            for block in page.blocks
            for line in block.lines
            for word in line.words
            if word.confidence >= self._conf_min
        ]
        return " ".join(words).strip()


class SentenceTransformerEmbedder(TextEmbedder):
    """sentence-transformers based embedder with GPU support."""

    def __init__(self, cfg: TextSpottingConfig) -> None:
        self._device = cfg.resolve_device()
        logger.info("Loading embedder: model={}, device={}", cfg.embed_model_name, self._device)
        self._model = SentenceTransformer(cfg.embed_model_name, device=self._device)
        self._batch_size = cfg.embed_batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode one batch of texts into normalized float32 vectors."""
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)


# ── Video frame helpers ──────────────────────────────────────────────────────


def detect_scenes(video_path: Path, threshold: float = 27.0) -> list[tuple[float, float, int, int]]:
    """Detect scene boundaries using PySceneDetect.

    Returns:
        List of (start_sec, end_sec, start_frame, end_frame) tuples.
        Falls back to one scene covering the entire file when no cuts are found.
    """
    video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold))
    sm.detect_scenes(video)
    scene_list = sm.get_scene_list()

    if scene_list:
        return [(s.get_seconds(), e.get_seconds(), s.get_frames(), e.get_frames()) for s, e in scene_list]

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return [(0.0, total / fps, 0, total)]


def read_mid_frame(video_path: Path, start_frame: int, end_frame: int) -> np.ndarray | None:
    """Read the middle frame of a scene. Returns BGR ndarray or None."""
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, (start_frame + end_frame) // 2)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


# ── Kept for test compatibility ──────────────────────────────────────────────


def ocr_frame(ocr_model: Callable[[list[np.ndarray]], object], frame_bgr: np.ndarray, conf_min: float = 0.5) -> str:
    """Run OnnxTR OCR on a single BGR frame (legacy helper)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    doc = cast("Any", ocr_model([rgb]))
    words = [
        word.value
        for page in doc.pages
        for block in page.blocks
        for line in block.lines
        for word in line.words
        if word.confidence >= conf_min
    ]
    return " ".join(words).strip()


# ── Pipeline ─────────────────────────────────────────────────────────────────


class TextSpottingPipeline:
    """Modular text spotting pipeline: scene detection → OCR → embedding."""

    def __init__(self, cfg: TextSpottingConfig, ocr: OCREngine, embedder: TextEmbedder) -> None:
        self.cfg = cfg
        self.ocr = ocr
        self.embedder = embedder

    @classmethod
    def from_config(cls, cfg: TextSpottingConfig) -> TextSpottingPipeline:
        """Build a pipeline with default OCR and embedder from config."""
        return cls(cfg, OnnxTROCR(cfg), SentenceTransformerEmbedder(cfg))

    def process_videos(self, video_paths: list[Path]) -> list[TextSpotRecord]:
        """Run OCR + embedding on all videos. Scenes without text are skipped."""
        raw_records: list[dict] = []

        for video_path in tqdm(video_paths, desc="Text Spotting"):
            if not video_path.exists():
                logger.warning("file not found: {}", video_path)
                continue

            try:
                scenes = detect_scenes(video_path, threshold=self.cfg.scene_threshold)
            except Exception:
                logger.exception("SceneDetect failed for {}", video_path.name)
                continue

            for start_sec, end_sec, start_frame, end_frame in scenes:
                frame = read_mid_frame(video_path, start_frame, end_frame)
                if frame is None:
                    continue

                text = self.ocr.recognize(frame)
                if not text:
                    continue

                raw_records.append(
                    {
                        "video_id": video_path.stem,
                        "start_ms": int(start_sec * 1000),
                        "end_ms": int(end_sec * 1000),
                        "text": text,
                    }
                )

        if not raw_records:
            logger.info("No text found in any video.")
            return []

        logger.info("Embedding {} text spotting records...", len(raw_records))
        texts = [r["text"] for r in raw_records]
        embeddings = self.embedder.embed(texts)

        return [
            TextSpotRecord(
                video_id=rec["video_id"],
                start_ms=rec["start_ms"],
                end_ms=rec["end_ms"],
                text=rec["text"],
                embedding=emb,
            )
            for rec, emb in zip(raw_records, embeddings)
        ]


# ── CSV I/O ──────────────────────────────────────────────────────────────────


def write_records_csv(records: list[TextSpotRecord], path: Path) -> None:
    """Write TextSpotRecords to CSV with columns: video_id, start_ms, end_ms, text, embedding."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "start_ms", "end_ms", "text", "embedding"])
        for rec in records:
            writer.writerow(
                [
                    rec.video_id,
                    rec.start_ms,
                    rec.end_ms,
                    rec.text,
                    json.dumps(rec.embedding.tolist()),
                ]
            )
    logger.info("Saved {} rows to {}", len(records), path)


def load_records_csv(path: Path) -> list[TextSpotRecord]:
    """Load TextSpotRecords from a CSV previously written by write_records_csv."""
    records: list[TextSpotRecord] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records.append(
                TextSpotRecord(
                    video_id=row["video_id"],
                    start_ms=int(row["start_ms"]),
                    end_ms=int(row["end_ms"]),
                    text=row["text"],
                    embedding=np.asarray(json.loads(row["embedding"]), dtype=np.float32),
                )
            )
    return records


# ── Legacy wrapper (backward compat with tests) ─────────────────────────────


def process_videos(
    video_paths: list[Path],
    ocr_model: Callable[[list[np.ndarray]], object],
    encode_fn: Callable[[list[str]], np.ndarray],
    *,
    scene_threshold: float = 27.0,
    ocr_conf_min: float = 0.5,
) -> list[TextSpotRecord]:
    """Legacy entry point wrapping an OCR model and encode callable."""

    class _WrapOCR(OCREngine):
        def recognize(self, frame_bgr: np.ndarray) -> str:
            return ocr_frame(ocr_model, frame_bgr, conf_min=ocr_conf_min)

    class _WrapEmbed(TextEmbedder):
        def embed(self, texts: list[str]) -> np.ndarray:
            return encode_fn(texts)

    cfg = TextSpottingConfig(scene_threshold=scene_threshold, ocr_conf_min=ocr_conf_min)
    pipeline = TextSpottingPipeline(cfg, _WrapOCR(), _WrapEmbed())
    return pipeline.process_videos(video_paths)
