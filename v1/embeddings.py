"""Text (e5-large-instruct) and visual (SigLIP2) embedding encoders."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------
# Text encoder — multilingual-e5-large-instruct
# ------------------------------------------------------------------


class TextEncoder:
    """Wraps sentence-transformers for text embedding.

    Args:
        model_name: HuggingFace model ID.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-large-instruct") -> None:
        print(f"Loading {model_name}...")
        self.model = SentenceTransformer(model_name, device=DEVICE)
        self.dim: int = self.model.get_sentence_embedding_dimension()  # type: ignore[assignment]
        print(f"Text dim: {self.dim}")

    def encode_documents(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode document texts (no instruction prefix).

        Args:
            texts: Scene texts.
            batch_size: Batch size.

        Returns:
            Array ``(N, dim)`` of normalized embeddings.
        """
        return self.model.encode(list(texts), batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a user query (with e5 instruction).

        Args:
            query: Query text.

        Returns:
            Vector ``(dim,)``.
        """
        prompt = f"Instruct: Retrieve the most relevant movie scene.\nQuery: {query}"
        result = self.model.encode(prompt, normalize_embeddings=True)
        return np.asarray(result)


# ------------------------------------------------------------------
# Visual encoder — SigLIP2
# ------------------------------------------------------------------


class VisualEncoder:
    """Wraps SigLIP2 for image and cross-modal text embedding.

    Args:
        model_name: HuggingFace model ID.
    """

    def __init__(self, model_name: str = "google/siglip2-base-patch16-224") -> None:
        print(f"Loading {model_name}...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
        self.dim: int = getattr(self.model.config, "projection_dim", 768)
        print(f"Visual dim: {self.dim}")

    @torch.inference_mode()
    def encode_images(self, image_paths: Sequence[str]) -> np.ndarray:
        """Encode images in a single batch.

        Args:
            image_paths: Paths to JPEG files.

        Returns:
            ``(N, dim)`` L2-normalized embeddings.
        """
        images = [Image.open(p).convert("RGB") for p in image_paths if os.path.exists(p)]
        if not images:
            return np.zeros((1, self.dim), dtype=np.float32)
        inputs = self.processor(images=images, return_tensors="pt").to(DEVICE)
        out = self.model.get_image_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        """Encode text via SigLIP2 text tower (cross-modal search).

        Args:
            text: Query text.

        Returns:
            Vector ``(dim,)``.
        """
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(DEVICE)
        out = self.model.get_text_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy()[0]


def build_scene_visual_vectors(
    keyframe_paths: list[list[str]],
    encoder: VisualEncoder,
    batch_size: int = 64,
) -> np.ndarray:
    """Build mean-pooled visual vectors for each scene.

    Args:
        keyframe_paths: Keyframe paths grouped by scene.
        encoder: Visual encoder instance.
        batch_size: Batch size for encoding.

    Returns:
        ``(N_scenes, dim)`` array.
    """
    flat_paths: list[str] = []
    scene_ranges: list[tuple[int, int]] = []
    for kf_list in keyframe_paths:
        start = len(flat_paths)
        flat_paths.extend(kf_list)
        scene_ranges.append((start, len(flat_paths)))

    parts: list[np.ndarray] = []
    for b in range(0, len(flat_paths), batch_size):
        parts.append(encoder.encode_images(flat_paths[b : b + batch_size]))
        if b + batch_size < len(flat_paths):
            print(f"  Visual: {b + batch_size}/{len(flat_paths)}")

    all_vecs = np.vstack(parts) if parts else np.zeros((0, encoder.dim), dtype=np.float32)

    visual_vectors = np.zeros((len(keyframe_paths), encoder.dim), dtype=np.float32)
    for i, (rs, re) in enumerate(scene_ranges):
        if rs < re:
            v = all_vecs[rs:re].mean(axis=0)
            visual_vectors[i] = v / (np.linalg.norm(v) + 1e-9)

    print(f"Visual vectors: {visual_vectors.shape}")
    return visual_vectors
