"""Optional OCR on keyframes via PaddleOCR."""

from __future__ import annotations

import importlib
import os
from typing import Sequence

import cv2


def run_ocr_on_keyframes(
    keyframe_paths: Sequence[Sequence[str]],
    crop_bottom_pct: float = 0.15,
) -> list[str]:
    """OCR on the middle keyframe of each scene.

    Args:
        keyframe_paths: Frames grouped by scene.
        crop_bottom_pct: Fraction of height to crop from bottom (subtitle band).

    Returns:
        OCR text for each scene.
    """
    try:
        paddleocr = importlib.import_module("paddleocr")
    except ImportError:
        print("PaddleOCR not installed — skipping.")
        return ["" for _ in keyframe_paths]

    ocr_cls = paddleocr.PaddleOCR
    ocr = ocr_cls(use_angle_cls=True, lang="en", show_log=False)
    results: list[str] = []

    for frames in keyframe_paths:
        target = frames[len(frames) // 2] if frames else None
        if target and os.path.exists(target):
            img = cv2.imread(target)
            if img is None:
                results.append("")
                continue
            if crop_bottom_pct > 0:
                img = img[: int(img.shape[0] * (1 - crop_bottom_pct))]
            det = ocr.ocr(img, cls=True)
            texts = [ln[1][0] for ln in (det[0] or []) if ln[1][1] > 0.5]
            results.append(" ".join(texts))
        else:
            results.append("")

    non_empty = sum(1 for t in results if t.strip())
    print(f"OCR: {non_empty}/{len(results)} scenes with on-screen text")
    return results
