"""Qwen3-VL-Reranker-2B — cross-encoder reranking of search candidates."""

from __future__ import annotations

import os
from typing import Any, Sequence, cast

import torch
from qwen_vl_utils import process_vision_info
from torch import nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from v1.embeddings import DEVICE

_SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be 'yes' or 'no'."
)

_DEFAULT_INSTRUCTION = "Retrieve images or text relevant to the user's query."


def _split_vision_info(conversations: list[list[dict]]) -> tuple[Any, Any]:
    """Normalize `process_vision_info` outputs across qwen-vl-utils versions."""
    raw = cast("Any", process_vision_info(conversations))
    if isinstance(raw, tuple):
        images = raw[0] if len(raw) > 0 else None
        video_inputs = raw[1] if len(raw) > 1 else None
        return images, video_inputs
    return raw, None


def _make_rerank_conversation(
    query: str,
    doc_text: str | None = None,
    image_path: str | None = None,
    instruction: str = _DEFAULT_INSTRUCTION,
) -> list[dict]:
    """Build chat-template conversation for reranker scoring."""
    # Query content
    query_content: list[dict] = [{"type": "text", "text": query}]

    # Document content
    doc_content: list[dict] = []
    if image_path and os.path.exists(image_path):
        doc_content.append({"type": "image", "image": f"file://{image_path}"})
    if doc_text and doc_text.strip():
        doc_content.append({"type": "text", "text": doc_text[:512]})
    if not doc_content:
        doc_content.append({"type": "text", "text": "[no dialogue]"})

    return [
        {"role": "system", "content": [{"type": "text", "text": _SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Instruct: {instruction}\nQuery: "},
                *query_content,
                {"type": "text", "text": "\nDocument: "},
                *doc_content,
            ],
        },
    ]


class VLReranker:
    """Qwen3-VL-Reranker-2B cross-encoder for scene reranking.

    Uses yes/no token scoring from the LM head weights.

    Args:
        model_name: HuggingFace model ID.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-VL-Reranker-2B") -> None:
        print(f"Loading reranker {model_name}...")
        self.processor = cast("Any", AutoProcessor.from_pretrained(model_name, trust_remote_code=True, padding_side="left"))

        lm = cast("Any", Qwen3VLForConditionalGeneration.from_pretrained(model_name, trust_remote_code=True, dtype=torch.float16))
        lm = lm.to(DEVICE).eval()
        self.model = lm.model  # base transformer without LM head

        # Build scoring head from yes/no token weights
        vocab = self.processor.tokenizer.get_vocab()
        token_true_id = vocab["yes"]
        token_false_id = vocab["no"]
        lm_head_weight = lm.lm_head.weight.data.float()
        weight_diff = (lm_head_weight[token_true_id] - lm_head_weight[token_false_id]).unsqueeze(0)
        self.score_head = nn.Linear(weight_diff.shape[1], 1, bias=False).to(DEVICE)
        self.score_head.weight.data = weight_diff.to(self.score_head.weight.dtype)

        del lm  # free LM head memory
        torch.cuda.empty_cache()
        print("Reranker ready")

    @torch.inference_mode()
    def score_pair(self, query: str, image_path: str | None, doc_text: str) -> float:
        """Score a single (query, document) pair.

        Args:
            query: User query.
            image_path: Path to keyframe (can be None).
            doc_text: Scene text.

        Returns:
            Relevance score in [0, 1] (higher = more relevant).
        """
        conv = _make_rerank_conversation(query, doc_text=doc_text, image_path=image_path)
        text_inputs = self.processor.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)
        images, video_inputs = _split_vision_info([conv])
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
        last_hidden = outputs.last_hidden_state[:, -1, :]
        score = torch.sigmoid(self.score_head(last_hidden.float()))
        return score.item()

    def rerank(
        self,
        query: str,
        hits: Sequence[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """Rerank search hits using the VL cross-encoder.

        Args:
            query: User query.
            hits: Initial search results (each must have keyframe_paths, subtitle_text).
            top_k: Number of results to return after reranking.

        Returns:
            Reranked hits (top_k), each with an added ``rerank_score`` field.
        """
        scored: list[tuple[float, dict]] = []
        for h in hits:
            kf = h.get("keyframe_paths", [])
            mid_kf = kf[len(kf) // 2] if kf else None
            score = self.score_pair(query, mid_kf, h.get("subtitle_text", ""))
            scored.append((score, {**h, "rerank_score": score}))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]
