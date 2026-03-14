"""V2 embeddings: e5 text + Qwen3-VL-Embedding-2B multimodal encoder."""

from __future__ import annotations

import os
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from qwen_vl_utils import process_vision_info
from transformers import AutoModel, AutoProcessor

from v1.embeddings import DEVICE, TextEncoder

__all__ = ["DEVICE", "MultimodalEncoder", "TextEncoder", "build_scene_multimodal_vectors"]

_DEFAULT_INSTRUCTION = "Represent the user's input."


def _pooling_last(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Last-token pooling as used by Qwen3-VL-Embedding."""
    flipped = attention_mask.flip(dims=[1])
    last_pos = flipped.argmax(dim=1)
    col = attention_mask.shape[1] - last_pos - 1
    row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[row, col]


def _split_vision_info(conversations: list[list[dict]]) -> tuple[Any, Any]:
    """Normalize `process_vision_info` outputs across qwen-vl-utils versions."""
    raw = cast("Any", process_vision_info(conversations))
    if isinstance(raw, tuple):
        images = raw[0] if len(raw) > 0 else None
        video_inputs = raw[1] if len(raw) > 1 else None
        return images, video_inputs
    return raw, None


def _make_conversation(
    text: str | None = None,
    image_path: str | None = None,
    instruction: str = _DEFAULT_INSTRUCTION,
) -> list[dict]:
    """Build chat-template conversation for Qwen3-VL-Embedding."""
    content: list[dict] = []
    if image_path:
        content.append({"type": "image", "image": f"file://{image_path}"})
    if text and text.strip():
        content.append({"type": "text", "text": text[:512]})
    if not content:
        content.append({"type": "text", "text": "[no dialogue]"})
    return [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": content},
    ]


class MultimodalEncoder:
    """Qwen3-VL-Embedding-2B — joint image+text embeddings.

    Uses conversation format with last-token pooling + L2 normalization.

    Args:
        model_name: HuggingFace model ID.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-VL-Embedding-2B") -> None:
        print(f"Loading {model_name}...")
        self.processor = cast("Any", AutoProcessor.from_pretrained(model_name, trust_remote_code=True, padding_side="right"))
        model = cast("Any", AutoModel.from_pretrained(model_name, trust_remote_code=True, dtype=torch.float16))
        self.model = model.to(DEVICE).eval()
        self.dim: int = self.model.config.text_config.hidden_size
        print(f"Multimodal dim: {self.dim}")

    @torch.inference_mode()
    def _encode_batch(self, conversations: list[list[dict]]) -> np.ndarray:
        """Encode a batch of conversations into embeddings.

        Args:
            conversations: List of chat-template conversations.

        Returns:
            ``(N, dim)`` L2-normalized embeddings.
        """
        text_inputs = self.processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)
        images, video_inputs = _split_vision_info(conversations)
        inputs = self.processor(
            text=text_inputs,
            images=images or None,
            videos=video_inputs or None,
            truncation=True,
            max_length=8192,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        emb = _pooling_last(outputs.last_hidden_state, inputs["attention_mask"])
        emb = F.normalize(emb, p=2, dim=-1)
        return emb.float().cpu().numpy()

    def encode_image_text(self, image_path: str, text: str) -> np.ndarray:
        """Encode an image+text pair into a single embedding.

        Args:
            image_path: Path to keyframe JPEG.
            text: Scene subtitle text.

        Returns:
            Normalized vector ``(dim,)``.
        """
        conv = _make_conversation(text=text, image_path=image_path)
        return self._encode_batch([conv])[0]

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode an image-only input into a single embedding.

        Args:
            image_path: Path to keyframe JPEG.

        Returns:
            Normalized vector ``(dim,)``.
        """
        conv = _make_conversation(
            image_path=image_path,
            instruction="Represent the visual appearance for scene similarity matching.",
        )
        return self._encode_batch([conv])[0]

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a text-only query.

        Args:
            query: Query text.

        Returns:
            Normalized vector ``(dim,)``.
        """
        conv = _make_conversation(text=query, instruction="Represent the search query for retrieving relevant scenes.")
        return self._encode_batch([conv])[0]


def build_scene_multimodal_vectors(
    keyframe_paths: list[list[str]],
    scene_texts: list[str],
    encoder: MultimodalEncoder,
) -> np.ndarray:
    """Build multimodal vectors for each scene using middle keyframe + text.

    Args:
        keyframe_paths: Keyframe paths grouped by scene.
        scene_texts: Text for each scene.
        encoder: Multimodal encoder instance.

    Returns:
        ``(N_scenes, dim)`` array.
    """
    vectors = np.zeros((len(keyframe_paths), encoder.dim), dtype=np.float32)
    for i, (kf_list, text) in enumerate(zip(keyframe_paths, scene_texts)):
        mid = kf_list[len(kf_list) // 2] if kf_list else None
        if mid and os.path.exists(mid):
            vectors[i] = encoder.encode_image_text(mid, text)
        if (i + 1) % 50 == 0:
            print(f"  Multimodal: {i + 1}/{len(keyframe_paths)}")

    print(f"Multimodal vectors: {vectors.shape}")
    return vectors
