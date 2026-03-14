"""Cross-encoder reranking stage for the V5 baseline."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import cast

import torch
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

from v5.contracts import TextDevice
from v5.text_encoder import resolve_text_device

DEFAULT_QWEN_RERANK_INSTRUCTION = "Given a video search query, retrieve transcript fragments that answer the query."
_QWEN_SYSTEM_PROMPT = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided.\n"
    'Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n"
    "<|im_start|>user\n"
)
_QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n\n\n\n\n"


def format_qwen_reranker_input(query: str, document: str, *, instruction: str | None = None) -> str:
    """Format one query-document pair for Qwen3 reranking.

    Args:
        query: User query in its original form.
        document: Candidate document text.
        instruction: Optional task instruction. If omitted, a retrieval-oriented
            default instruction is used.

    Returns:
        Plain-text user message consumed by the reranker prompt template.
    """
    task_instruction = instruction or DEFAULT_QWEN_RERANK_INSTRUCTION
    return f"Instruct: {task_instruction}\nQuery: {query}\nDocument: {document}"


def _resolve_binary_token_id(tokenizer: PreTrainedTokenizerBase, token: str) -> int:
    """Resolve the token id for a binary yes/no answer token."""
    token_id = tokenizer.convert_tokens_to_ids(token)
    if isinstance(token_id, int) and token_id >= 0:
        return token_id
    encoded = cast("BatchEncoding", tokenizer(token, add_special_tokens=False)).input_ids
    if encoded:
        return int(encoded[0])
    msg = f"Failed to resolve reranker token id for {token!r}."
    raise RuntimeError(msg)


class QwenReranker:
    """Score retrieval candidates with Qwen3-Reranker using yes/no logits.

    This wrapper follows the official Qwen3 reranker prompt and converts the
    final-token logits for ``yes`` and ``no`` into a probability-like score.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        *,
        local_files_only: bool = True,
        trust_remote_code: bool = False,
        batch_size: int = 8,
        max_length: int = 1024,
        instruction: str | None = None,
        text_device: TextDevice = "auto",
    ) -> None:
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        self.device = resolve_text_device(text_device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.instruction = instruction or DEFAULT_QWEN_RERANK_INSTRUCTION

        self.tokenizer = cast(
            "PreTrainedTokenizerBase",
            AutoTokenizer.from_pretrained(
                model_name,
                padding_side="left",
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
            ),
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is None:
                msg = "Qwen reranker tokenizer is missing both pad_token and eos_token."
                raise RuntimeError(msg)
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_dtype = torch.float16 if self.device == "cuda" else None
        self.model = cast(
            "PreTrainedModel",
            AutoModelForCausalLM.from_pretrained(
                model_name,
                local_files_only=local_files_only,
                trust_remote_code=trust_remote_code,
                dtype=model_dtype,
            ),
        )
        self.model = cast("PreTrainedModel", self.model.to(self.device))  # type: ignore[arg-type]  # ty: functools._Wrapped stub limitation
        self.model.eval()

        self.token_false_id = _resolve_binary_token_id(self.tokenizer, "no")
        self.token_true_id = _resolve_binary_token_id(self.tokenizer, "yes")
        self.prefix_tokens = self.tokenizer.encode(_QWEN_SYSTEM_PROMPT, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(_QWEN_SUFFIX, add_special_tokens=False)

        logger.info("QwenReranker initialized: model={}, device={}", model_name, self.device)

    def score_documents(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score candidate documents for one query.

        Args:
            query: Original user query.
            documents: Candidate texts to rerank.

        Returns:
            Probability-like scores aligned with the input document order.
        """
        if not documents:
            return []

        formatted_pairs = [format_qwen_reranker_input(query, document, instruction=self.instruction) for document in documents]
        scores: list[float] = []
        for offset in range(0, len(formatted_pairs), self.batch_size):
            batch_pairs = formatted_pairs[offset : offset + self.batch_size]
            inputs = self._process_inputs(batch_pairs)
            scores.extend(self._compute_logits(inputs))
        return scores

    def _process_inputs(self, pairs: Sequence[str]) -> BatchEncoding:
        """Tokenize, truncate, and pad one reranker batch."""
        available_length = max(self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens), 1)
        inputs = cast(
            "BatchEncoding",
            self.tokenizer(
                list(pairs),
                padding=False,
                truncation=True,
                return_attention_mask=False,
                max_length=available_length,
            ),
        )
        input_ids: list[list[int]] = inputs["input_ids"]  # type: ignore[assignment]
        for index, tokens in enumerate(input_ids):
            input_ids[index] = self.prefix_tokens + tokens + self.suffix_tokens
        inputs["input_ids"] = input_ids
        padded_inputs = cast(
            "BatchEncoding",
            self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length),
        )
        for key, value in padded_inputs.items():
            padded_inputs[key] = value.to(self.model.device)
        return padded_inputs

    @torch.inference_mode()
    def _compute_logits(self, inputs: BatchEncoding) -> list[float]:
        """Convert yes/no logits into reranker probabilities."""
        batch_logits = self.model(**inputs).logits[:, -1, :]
        true_vector = batch_logits[:, self.token_true_id]
        false_vector = batch_logits[:, self.token_false_id]
        binary_logits = torch.stack([false_vector, true_vector], dim=1)
        binary_log_probs = torch.nn.functional.log_softmax(binary_logits, dim=1)
        return [float(score) for score in binary_log_probs[:, 1].exp().tolist()]
