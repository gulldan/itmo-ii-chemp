"""V3 embeddings: multivector encoding (all keyframes per scene)."""

from __future__ import annotations

import os

import numpy as np

from v2.embeddings import DEVICE, MultimodalEncoder, TextEncoder

__all__ = ["DEVICE", "MultimodalEncoder", "TextEncoder", "build_scene_multivectors"]


def build_scene_multivectors(
    keyframe_paths: list[list[str]],
    scene_texts: list[str],
    encoder: MultimodalEncoder,
    max_kf: int = 5,
) -> list[np.ndarray]:
    """Build multivector embeddings: one vector per keyframe per scene.

    Args:
        keyframe_paths: Keyframe paths grouped by scene.
        scene_texts: Text for each scene.
        encoder: Multimodal encoder instance.
        max_kf: Max keyframes to encode per scene.

    Returns:
        List of ``(N_kf, dim)`` arrays, one per scene.
    """
    multivecs: list[np.ndarray] = []
    for i, (kf_list, text) in enumerate(zip(keyframe_paths, scene_texts)):
        kfs = [p for p in kf_list if os.path.exists(p)][:max_kf]
        if kfs:
            vecs = [encoder.encode_image_text(kf, text) for kf in kfs]
            multivecs.append(np.stack(vecs))
        else:
            multivecs.append(np.zeros((1, encoder.dim), dtype=np.float32))
        if (i + 1) % 50 == 0:
            print(f"  Multivector: {i + 1}/{len(keyframe_paths)}")

    total_kf = sum(mv.shape[0] for mv in multivecs)
    print(f"Multivectors: {len(multivecs)} scenes, {total_kf} total keyframe vectors")
    return multivecs
