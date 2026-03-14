"""Shot grouping into scene groups."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from v4_1.types import SceneGroup, ShotUnit
from v4_1.utils import (
    combine_text_parts,
    cosine_similarity,
    estimate_two_cluster_threshold,
    jaccard_overlap,
    mean_normalized,
)

if TYPE_CHECKING:
    from v4_1.config import Config


@dataclass
class BoundaryFeatures:
    """Local continuity signals around one adjacent-shot boundary."""

    left_shot_id: str
    right_shot_id: str
    sim_asr: float | None
    sim_appearance: float | None
    sim_mm: float | None
    lexical_overlap: float | None


def _window_slice(index: int, window: int, n_items: int) -> tuple[slice, slice]:
    left_start = max(0, index - window + 1)
    right_end = min(n_items, index + 1 + window)
    return slice(left_start, index + 1), slice(index + 1, right_end)


def _aggregate_channel(shots: list[ShotUnit], window_slice: slice, attr_name: str) -> np.ndarray | None:
    vectors = [getattr(shot, attr_name) for shot in shots[window_slice]]
    return mean_normalized(vectors)


def _aggregate_text(shots: list[ShotUnit], window_slice: slice) -> str:
    return combine_text_parts(shot.scene_text for shot in shots[window_slice])


def build_boundary_features(shots: list[ShotUnit], window: int) -> list[BoundaryFeatures]:
    """Compute local similarities for every adjacent boundary."""
    if len(shots) < 2:
        return []

    features: list[BoundaryFeatures] = []
    for index in range(len(shots) - 1):
        left_slice, right_slice = _window_slice(index, window, len(shots))
        sim_asr = cosine_similarity(
            _aggregate_channel(shots, left_slice, "text_asr_vec"),
            _aggregate_channel(shots, right_slice, "text_asr_vec"),
        )
        sim_appearance = cosine_similarity(
            _aggregate_channel(shots, left_slice, "appearance_vec"),
            _aggregate_channel(shots, right_slice, "appearance_vec"),
        )
        sim_mm = cosine_similarity(
            _aggregate_channel(shots, left_slice, "mm_pooled_vec"),
            _aggregate_channel(shots, right_slice, "mm_pooled_vec"),
        )
        lexical_overlap = jaccard_overlap(_aggregate_text(shots, left_slice), _aggregate_text(shots, right_slice))
        features.append(
            BoundaryFeatures(
                left_shot_id=shots[index].shot_id,
                right_shot_id=shots[index + 1].shot_id,
                sim_asr=sim_asr,
                sim_appearance=sim_appearance,
                sim_mm=sim_mm,
                lexical_overlap=lexical_overlap,
            )
        )
    return features


def _extract_channel_values(features: list[BoundaryFeatures], attr_name: str) -> list[float]:
    values = [getattr(feature, attr_name) for feature in features]
    return [float(value) for value in values if value is not None]


def calibrate_thresholds(features: list[BoundaryFeatures], cfg: Config) -> dict[str, float]:
    """Resolve channel thresholds from config or adjacent-boundary distributions."""
    defaults = {
        "asr": cfg.scene_threshold_asr,
        "appearance": cfg.scene_threshold_appearance,
        "mm": cfg.scene_threshold_mm,
    }
    calibrated: dict[str, float] = {}
    for key, explicit in defaults.items():
        if explicit is not None:
            calibrated[key] = explicit
            continue
        estimated = estimate_two_cluster_threshold(_extract_channel_values(features, f"sim_{key}"))
        calibrated[key] = estimated if estimated is not None else 0.0
    return calibrated


def _merge_vote(similarity: float | None, threshold: float) -> bool | None:
    if similarity is None:
        return None
    return similarity >= threshold


def _boundary_should_merge(feature: BoundaryFeatures, thresholds: dict[str, float], min_votes: int) -> bool:
    votes = [
        _merge_vote(feature.sim_asr, thresholds["asr"]),
        _merge_vote(feature.sim_appearance, thresholds["appearance"]),
        _merge_vote(feature.sim_mm, thresholds["mm"]),
    ]
    active = sum(vote is not None for vote in votes)
    if active == 0:
        return False
    required = min(min_votes, active)
    return sum(vote is True for vote in votes) >= required


def _scene_ranges_from_boundaries(
    shots: list[ShotUnit],
    merge_flags: list[bool],
    max_duration_sec: float | None,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    for index, raw_should_merge in enumerate(merge_flags):
        current_end = index + 1
        should_merge = raw_should_merge
        if max_duration_sec is not None:
            duration_sec = (shots[current_end].end_ms - shots[start].start_ms) / 1000.0
            if duration_sec > max_duration_sec:
                should_merge = False
        if not should_merge:
            ranges.append((start, current_end))
            start = current_end
    ranges.append((start, len(shots)))
    return ranges


def _range_similarity(shots: list[ShotUnit], left: tuple[int, int], right: tuple[int, int]) -> float | None:
    left_slice = slice(*left)
    right_slice = slice(*right)
    sims = [
        cosine_similarity(
            _aggregate_channel(shots, left_slice, "text_asr_vec"),
            _aggregate_channel(shots, right_slice, "text_asr_vec"),
        ),
        cosine_similarity(
            _aggregate_channel(shots, left_slice, "appearance_vec"),
            _aggregate_channel(shots, right_slice, "appearance_vec"),
        ),
        cosine_similarity(
            _aggregate_channel(shots, left_slice, "mm_pooled_vec"),
            _aggregate_channel(shots, right_slice, "mm_pooled_vec"),
        ),
        jaccard_overlap(_aggregate_text(shots, left_slice), _aggregate_text(shots, right_slice)),
    ]
    valid = [sim for sim in sims if sim is not None]
    if not valid:
        return None
    return float(np.mean(valid))


def _smooth_singletons(shots: list[ShotUnit], ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(ranges) <= 1:
        return ranges

    output = list(ranges)
    index = 0
    while index < len(output):
        start, end = output[index]
        if end - start != 1:
            index += 1
            continue

        left_index = index - 1 if index > 0 else None
        right_index = index + 1 if index + 1 < len(output) else None
        if left_index is None and right_index is None:
            index += 1
            continue

        left_score = _range_similarity(shots, output[left_index], (start, end)) if left_index is not None else None
        right_score = _range_similarity(shots, (start, end), output[right_index]) if right_index is not None else None

        if right_index is None or (left_score is not None and (right_score is None or left_score >= right_score)):
            left_start, _left_end = output[left_index]
            output[left_index] = (left_start, end)
            del output[index]
            index = max(left_index, 0)
            continue

        _right_start, right_end = output[right_index]
        output[index] = (start, right_end)
        del output[right_index]
        index = max(index - 1, 0)

    return output


def _build_scene_group(title_id: str, scene_index: int, shots: list[ShotUnit], start: int, end: int) -> SceneGroup:
    group_shots = shots[start:end]
    shot_ids = [shot.shot_id for shot in group_shots]
    keyframe_paths = [path for shot in group_shots for path in shot.keyframe_paths]
    subtitle_text = combine_text_parts(shot.subtitle_text for shot in group_shots)
    mm_pooled = mean_normalized([shot.mm_pooled_vec for shot in group_shots])
    multivecs = [shot.multivec for shot in group_shots if shot.multivec is not None]
    scene_multivec = np.vstack(multivecs).astype(np.float32) if multivecs else None

    scene = SceneGroup(
        scene_id=f"{title_id}_g{scene_index:04d}",
        title_id=title_id,
        start_ms=group_shots[0].start_ms,
        end_ms=group_shots[-1].end_ms,
        shot_ids=shot_ids,
        keyframe_paths=keyframe_paths,
        subtitle_text=subtitle_text,
        mm_pooled_vec=mm_pooled,
        multivec=scene_multivec,
    )
    for shot in group_shots:
        shot.scene_group_id = scene.scene_id
    return scene


def group_shots_into_scenes(
    shots: list[ShotUnit],
    cfg: Config,
) -> tuple[list[SceneGroup], dict[str, float], list[BoundaryFeatures], list[bool]]:
    """Group contiguous shots into scenes via local continuity votes."""
    if not shots:
        return [], {"asr": 0.0, "appearance": 0.0, "mm": 0.0}, [], []

    features = build_boundary_features(shots, cfg.scene_boundary_window)
    thresholds = calibrate_thresholds(features, cfg)
    merge_flags = [_boundary_should_merge(feature, thresholds, cfg.scene_merge_min_votes) for feature in features]
    ranges = _scene_ranges_from_boundaries(shots, merge_flags, cfg.scene_group_max_duration_sec)
    if cfg.scene_postmerge_singleton_fix:
        ranges = _smooth_singletons(shots, ranges)

    title_id = shots[0].title_id
    scenes = [_build_scene_group(title_id, scene_index, shots, start, end) for scene_index, (start, end) in enumerate(ranges)]
    return scenes, thresholds, features, merge_flags
