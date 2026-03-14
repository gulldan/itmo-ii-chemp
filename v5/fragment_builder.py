"""Fragment builder stage for the V5 baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from v5.config import Config
from v5.contracts import FragmentRecord, SceneRecord, SubtitleEntry, VideoAsset
from v5.normalize import normalize_text


def build_video_key(video_file: str) -> str:
    """Build a stable file-derived key for caches and IDs.

    Args:
        video_file: Public file name used in submissions.

    Returns:
        A filesystem-safe stable identifier.
    """
    return Path(video_file).with_suffix("").as_posix().replace("/", "__")


def normalize_entries(entries: list[SubtitleEntry]) -> list[SubtitleEntry]:
    """Normalize transcript entries for downstream indexing.

    Args:
        entries: Raw transcript entries.

    Returns:
        Cleaned transcript entries sorted by time.
    """
    cleaned = [
        SubtitleEntry(start_ms=entry.start_ms, end_ms=entry.end_ms, text=normalize_text(entry.text))
        for entry in entries
        if entry.text.strip() and entry.end_ms > entry.start_ms
    ]
    cleaned.sort(key=lambda entry: (entry.start_ms, entry.end_ms, entry.text))
    return cleaned


@dataclass
class BuiltVideoArtifacts:
    """Built scene and fragment artifacts for one video item.

    Attributes:
        scene: Coarse scene record for the whole video item.
        fragments: Retrieval fragments derived from transcript entries.
    """

    scene: SceneRecord
    fragments: list[FragmentRecord]


class FragmentBuilder:
    """Convert transcript entries into coarse scene and fine fragment records."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def build(self, asset: VideoAsset, entries: list[SubtitleEntry]) -> BuiltVideoArtifacts | None:
        """Build retrieval artifacts for one video asset.

        Args:
            asset: Source video asset.
            entries: Raw transcript entries for the asset.

        Returns:
            Built scene and fragment artifacts, or ``None`` when no usable
            transcript entries remain after normalization.
        """
        normalized_entries = normalize_entries(entries)
        if not normalized_entries:
            return None

        video_key = build_video_key(asset.video_file)
        title_id = Path(asset.video_file).stem
        scene = self._build_scene_record(video_key, title_id, asset, normalized_entries)
        fragments = self._build_fragments_for_asset(asset, scene)
        return BuiltVideoArtifacts(scene=scene, fragments=fragments)

    def _build_scene_record(
        self,
        video_key: str,
        title_id: str,
        asset: VideoAsset,
        entries: list[SubtitleEntry],
    ) -> SceneRecord:
        """Create the coarse video-level scene record for one asset."""
        start_ms = min(entry.start_ms for entry in entries)
        end_ms = max(entry.end_ms for entry in entries)
        subtitle_text = " ".join(entry.text for entry in entries)
        return SceneRecord(
            scene_id=f"{video_key}_root",
            title_id=title_id,
            video_file=asset.video_file,
            start_ms=start_ms,
            end_ms=end_ms,
            subtitle_text=subtitle_text,
            transcript_entries=entries,
        )

    def _collect_fragment_candidates(self, entries: list[SubtitleEntry]) -> list[tuple[int, int, str]]:
        """Generate candidate fragment windows from transcript entries.

        Args:
            entries: Normalized transcript entries for one asset.

        Returns:
            Candidate windows as ``(start_ms, end_ms, text)`` tuples.
        """
        if self.cfg.fragment_generation_strategy == "multi_scale_windows":
            return self._collect_multi_scale_window_candidates(entries)
        if self.cfg.fragment_generation_strategy == "fixed_windows":
            return self._collect_fixed_window_candidates(entries)
        return self._collect_legacy_fragment_candidates(entries)

    def _collect_fixed_window_candidates(self, entries: list[SubtitleEntry]) -> list[tuple[int, int, str]]:
        """Generate transcript-aligned fixed windows similar to the Kaggle baseline."""
        return self._collect_sliding_window_candidates(entries, (self.cfg.fragment_window_sec,))

    def _collect_multi_scale_window_candidates(self, entries: list[SubtitleEntry]) -> list[tuple[int, int, str]]:
        """Generate transcript-aligned windows across multiple durations."""
        window_sizes = self.cfg.fragment_multi_windows_sec or (self.cfg.fragment_window_sec,)
        return self._collect_sliding_window_candidates(entries, window_sizes)

    def _collect_sliding_window_candidates(
        self,
        entries: list[SubtitleEntry],
        window_sizes_sec: tuple[float, ...] | list[float],
    ) -> list[tuple[int, int, str]]:
        """Generate transcript-aligned windows for one or more target durations."""
        stride_ms = max(int(self.cfg.fragment_stride_sec * 1000), 1)
        total_end_ms = entries[-1].end_ms

        candidates: list[tuple[int, int, str]] = []
        seen: set[tuple[int, int, str]] = set()

        def add_candidate(start_ms: int, end_ms: int, text: str) -> None:
            cleaned_text = text.strip()
            if not cleaned_text or end_ms <= start_ms:
                return
            key = (start_ms, end_ms, cleaned_text)
            if key in seen:
                return
            seen.add(key)
            candidates.append(key)

        for window_size_sec in sorted({float(size) for size in window_sizes_sec if size > 0}):
            target_ms = max(int(window_size_sec * 1000), 1)
            cursor_ms = 0
            while cursor_ms < total_end_ms:
                window_end_ms = min(cursor_ms + target_ms, total_end_ms)
                overlaps = [entry for entry in entries if entry.start_ms < window_end_ms and entry.end_ms > cursor_ms]
                if overlaps:
                    add_candidate(
                        cursor_ms,
                        window_end_ms,
                        " ".join(entry.text for entry in overlaps),
                    )
                if window_end_ms >= total_end_ms:
                    break
                cursor_ms += stride_ms

        return candidates[: self.cfg.max_fragments_per_video]

    def _collect_legacy_fragment_candidates(self, entries: list[SubtitleEntry]) -> list[tuple[int, int, str]]:
        """Generate the original dense set of short adjacent spans."""
        target_ms = int(self.cfg.fragment_window_sec * 1000)
        stride_ms = int(self.cfg.fragment_stride_sec * 1000)
        max_entries = max(1, self.cfg.max_span_entries)

        candidates: list[tuple[int, int, str]] = []
        seen: set[tuple[int, int, str]] = set()

        def add_candidate(start_ms: int, end_ms: int, text: str) -> None:
            cleaned_text = text.strip()
            if not cleaned_text or end_ms <= start_ms:
                return
            key = (start_ms, end_ms, cleaned_text)
            if key in seen:
                return
            seen.add(key)
            candidates.append(key)

        for start_index, entry in enumerate(entries):
            text_parts: list[str] = []
            span_start_ms = entry.start_ms
            for end_index in range(start_index, min(len(entries), start_index + max_entries)):
                current = entries[end_index]
                if end_index > start_index:
                    previous = entries[end_index - 1]
                    if current.start_ms - previous.end_ms > self.cfg.max_transcript_gap_ms:
                        break
                if current.end_ms - span_start_ms > target_ms and end_index > start_index:
                    break
                text_parts.append(current.text)
                add_candidate(span_start_ms, current.end_ms, " ".join(text_parts))

        start_ms = entries[0].start_ms
        final_end_ms = entries[-1].end_ms
        if final_end_ms - start_ms <= target_ms:
            add_candidate(start_ms, final_end_ms, " ".join(entry.text for entry in entries))
        else:
            cursor = start_ms
            while cursor < final_end_ms:
                window_end = cursor + target_ms
                overlaps = [entry for entry in entries if max(entry.start_ms, cursor) < min(entry.end_ms, window_end)]
                if overlaps:
                    add_candidate(
                        overlaps[0].start_ms,
                        overlaps[-1].end_ms,
                        " ".join(entry.text for entry in overlaps),
                    )
                cursor += stride_ms

        return candidates[: self.cfg.max_fragments_per_video]

    def _build_fragments_for_asset(self, asset: VideoAsset, scene: SceneRecord) -> list[FragmentRecord]:
        """Convert candidate windows into stable fragment records for retrieval."""
        candidates = self._collect_fragment_candidates(scene.transcript_entries)
        fragments = [
            FragmentRecord(
                fragment_id=f"{scene.scene_id}_f{index:04d}",
                scene_id=scene.scene_id,
                video_file=asset.video_file,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
            )
            for index, (start_ms, end_ms, text) in enumerate(candidates)
        ]
        if fragments:
            return fragments
        return [
            FragmentRecord(
                fragment_id=f"{scene.scene_id}_f0000",
                scene_id=scene.scene_id,
                video_file=asset.video_file,
                start_ms=scene.start_ms,
                end_ms=scene.end_ms,
                text=scene.scene_text,
            )
        ]
