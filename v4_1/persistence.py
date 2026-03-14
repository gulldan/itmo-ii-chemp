"""Persistence for v4.1 scene-first indexes."""

from __future__ import annotations

import pickle
from typing import Any


def save_index(data: dict[str, Any], path: str) -> None:
    """Save the full v4.1 artifact bundle."""
    payload = {**data, "version": "v4_1"}
    with open(path, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

    n_scenes = len(payload.get("scenes", []))
    n_shots = len(payload.get("shots", []))
    n_scene_kf = sum(mv.shape[0] for mv in payload.get("scene_multivecs", []))
    n_shot_kf = sum(mv.shape[0] for mv in payload.get("shot_multivecs", []))
    print(f"Saved v4.1 index: {n_scenes} scenes/{n_shots} shots, {n_scene_kf} scene kf, {n_shot_kf} shot kf -> {path}")


def load_index(path: str) -> dict[str, Any]:
    """Load the full v4.1 artifact bundle."""
    with open(path, "rb") as handle:
        data = pickle.load(handle)  # noqa: S301
    version = data.get("version", "v4_1")
    print(f"Loaded {len(data.get('scenes', []))} scenes and {len(data.get('shots', []))} shots from {path} ({version})")
    return data
