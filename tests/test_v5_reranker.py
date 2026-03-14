"""Tests for the Qwen cross-encoder reranker wrapper."""

# ruff: noqa: S101

from types import SimpleNamespace

import pytest
import torch

from v5.reranker import QwenReranker, format_qwen_reranker_input


def test_format_qwen_reranker_input_uses_default_instruction() -> None:
    rendered = format_qwen_reranker_input("where is the ship", "a man spreads his arms on deck")

    assert "Instruct:" in rendered
    assert "Query: where is the ship" in rendered
    assert "Document: a man spreads his arms on deck" in rendered


class _FakeTokenizer:
    def __init__(self) -> None:
        self.pad_token = None
        self.eos_token = "<eos>"  # noqa: S105
        self.padding_side = "left"

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == "no":  # noqa: S105
            return 0
        if token == "yes":  # noqa: S105
            return 1
        return -1

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [max(len(text) % 7, 1)]

    def __call__(
        self,
        texts: str | list[str],
        *,
        add_special_tokens: bool = False,
        padding: bool = False,
        truncation: bool = False,
        return_attention_mask: bool = False,
        max_length: int | None = None,
    ) -> SimpleNamespace | dict[str, list[list[int]]]:
        del add_special_tokens, padding, truncation, return_attention_mask, max_length
        if isinstance(texts, str):
            return SimpleNamespace(input_ids=[2])
        return {"input_ids": [[2 + index, 3 + index] for index, _ in enumerate(texts)]}

    def pad(
        self,
        inputs: dict[str, list[list[int]]],
        *,
        padding: bool,
        return_tensors: str,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        del padding, return_tensors, max_length
        max_width = max(len(row) for row in inputs["input_ids"])
        padded_rows: list[list[int]] = []
        attention_rows: list[list[int]] = []
        for row in inputs["input_ids"]:
            pad_width = max_width - len(row)
            padded_rows.append(([0] * pad_width) + row)
            attention_rows.append(([0] * pad_width) + ([1] * len(row)))
        return {
            "input_ids": torch.tensor(padded_rows, dtype=torch.long),
            "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        }


class _FakeModel:
    def __init__(self) -> None:
        self.device = torch.device("cpu")

    def to(self, device: str) -> "_FakeModel":
        self.device = torch.device(device)
        return self

    def eval(self) -> "_FakeModel":
        return self

    def __call__(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        del attention_mask
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros((batch_size, seq_len, 2), dtype=torch.float32, device=input_ids.device)
        logits[:, -1, 0] = 0.0
        logits[:, -1, 1] = input_ids.sum(dim=1).float()
        return SimpleNamespace(logits=logits)


def test_qwen_reranker_scores_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_tokenizer_from_pretrained(*_args: object, **_kwargs: object) -> _FakeTokenizer:
        return _FakeTokenizer()

    def fake_model_from_pretrained(*_args: object, **_kwargs: object) -> _FakeModel:
        return _FakeModel()

    monkeypatch.setattr("v5.reranker.AutoTokenizer.from_pretrained", fake_tokenizer_from_pretrained)
    monkeypatch.setattr("v5.reranker.AutoModelForCausalLM.from_pretrained", fake_model_from_pretrained)

    reranker = QwenReranker("fake-qwen-reranker", local_files_only=True, batch_size=2, max_length=32, text_device="cpu")
    scores = reranker.score_documents("alpha", ["first doc", "second document"])

    assert len(scores) == 2
    assert scores[1] > scores[0]
