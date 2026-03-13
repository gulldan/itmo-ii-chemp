"""V2 RAG — actual LLM answer generation from retrieved scenes."""

from __future__ import annotations

from typing import Any, Sequence, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from v1.embeddings import DEVICE
from v1.index import fmt_time
from v1.scene import Scene


def build_rag_context(
    hits: Sequence[dict],
    all_scenes: Sequence[Scene],
    expand: int = 1,
) -> str:
    """Build context from search hits plus neighbor scenes.

    Args:
        hits: Search results.
        all_scenes: All scene objects.
        expand: Neighbor scenes on each side.

    Returns:
        Formatted context string with timecodes.
    """
    idx_map = {s.scene_id: i for i, s in enumerate(all_scenes)}
    seen: set[str] = set()
    parts: list[str] = []
    for h in hits:
        c = idx_map.get(h["scene_id"])
        if c is None:
            continue
        for off in range(-expand, expand + 1):
            ni = c + off
            if 0 <= ni < len(all_scenes) and all_scenes[ni].scene_id not in seen:
                seen.add(all_scenes[ni].scene_id)
                s = all_scenes[ni]
                tag = " << HIT" if ni == c else ""
                parts.append(f"[{fmt_time(s.start_ms)}-{fmt_time(s.end_ms)}]{tag}: {s.scene_text or '[no dialogue]'}")
        parts.append("")
    return "\n".join(parts)


SYSTEM_PROMPT = (
    "You are a movie assistant. Answer the user's question based ONLY on the provided scene context. "
    "Always cite timecodes [H:MM:SS] in your answer. If the context doesn't contain enough information, say so. "
    "Answer in the same language as the question."
)


class RAGGenerator:
    """LLM-based RAG answer generator.

    Args:
        model_name: HuggingFace model ID for text generation.
        max_new_tokens: Maximum tokens to generate.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B-Instruct",
        max_new_tokens: int = 512,
    ) -> None:
        print(f"Loading LLM {model_name}...")
        self.tokenizer = cast("Any", AutoTokenizer.from_pretrained(model_name, trust_remote_code=True))
        model = cast("Any", AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.float16))
        self.model = model.to(DEVICE).eval()
        self.max_new_tokens = max_new_tokens
        print("LLM ready")

    @torch.inference_mode()
    def generate(self, query: str, context: str) -> str:
        """Generate a RAG answer.

        Args:
            query: User question.
            context: Scene context from ``build_rag_context``.

        Returns:
            Generated answer string.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(DEVICE)

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
        )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        return cast("str", self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    def answer(
        self,
        query: str,
        hits: Sequence[dict],
        all_scenes: Sequence[Scene],
    ) -> str:
        """Search hits -> context -> LLM answer.

        Args:
            query: User question.
            hits: Search results.
            all_scenes: All scene objects.

        Returns:
            Generated answer.
        """
        ctx = build_rag_context(hits, all_scenes)
        return self.generate(query, ctx)
