"""Transcript source stage for the V5 baseline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from loguru import logger

from v5.asr import AsrPlan, resolve_asr_plan
from v5.asr_runtime import run_asr
from v5.config import Config
from v5.contracts import SubtitleEntry, VideoAsset, load_transcript_entries
from v5.fragment_builder import build_video_key


class TranscriptProvider:
    """Load transcripts from manifest files or build them with ASR backends."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def load_entries(self, asset: VideoAsset) -> list[SubtitleEntry]:
        """Resolve transcript entries for one asset.

        Args:
            asset: Source video asset.

        Returns:
            Transcript entries selected according to the configured strategy.
        """
        strategy = self.cfg.transcript_strategy
        if strategy != "asr_only" and asset.transcript_entries:
            return list(asset.transcript_entries)

        if strategy == "prefer_asr" and asset.video_path:
            asr_entries = self._load_or_build_asr_entries(asset)
            if asr_entries:
                return asr_entries

        if strategy != "asr_only" and asset.transcript_path and os.path.exists(asset.transcript_path):
            return load_transcript_entries(asset.transcript_path)

        if asset.video_path and (self.cfg.enable_asr_fallback or strategy in {"prefer_asr", "asr_only"}):
            return self._load_or_build_asr_entries(asset)
        return []

    def resolve_asr_plan(self, asset: VideoAsset) -> AsrPlan:
        """Resolve which ASR backend should process one asset."""
        return resolve_asr_plan(self.cfg, asset)

    def _transcript_cache_path(self, asset: VideoAsset, plan: AsrPlan) -> Path:
        """Return the JSONL cache file used for one asset and ASR backend."""
        cache_dir = Path(self.cfg.transcript_cache_dir)
        cache_dir = cache_dir / plan.cache_namespace
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"{build_video_key(asset.video_file)}.jsonl"

    def _load_or_build_asr_entries(self, asset: VideoAsset) -> list[SubtitleEntry]:
        """Load cached ASR output or build and persist it on demand.

        Args:
            asset: Source video asset.

        Returns:
            Transcript entries produced by the selected ASR backend.
        """
        plan = self.resolve_asr_plan(asset)
        cache_path = self._transcript_cache_path(asset, plan)
        if cache_path.exists():
            logger.info("ASR cache hit: {}", cache_path)
            return load_transcript_entries(str(cache_path))
        if not asset.video_path:
            return []

        logger.info("ASR cache miss, running ASR for {} (backend={})", asset.video_file, plan.backend)
        t0 = time.perf_counter()
        rows = run_asr(asset.video_path, plan)
        logger.info("ASR completed for {}: {:.2f}s, {} rows", asset.video_file, time.perf_counter() - t0, len(rows))

        entries = [SubtitleEntry(start_ms=int(row["start_ms"]), end_ms=int(row["end_ms"]), text=str(row["text"])) for row in rows]
        if entries:
            with cache_path.open("w", encoding="utf-8") as handle:
                for entry in entries:
                    handle.write(
                        json.dumps(
                            {
                                "start_ms": entry.start_ms,
                                "end_ms": entry.end_ms,
                                "text": entry.text,
                                "language_hint": plan.language,
                                "asr_backend_hint": plan.backend,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        return entries
