"""Tests for V5 text-encoder prompt handling."""

# ruff: noqa: S101

import json
from pathlib import Path

from v5.text_encoder import prepare_query_inputs, resolve_query_prompt_name, resolve_query_prompt_text


def test_resolve_query_prompt_name_defaults_to_qwen_query() -> None:
    assert resolve_query_prompt_name("Qwen/Qwen3-Embedding-0.6B") == "query"


def test_resolve_query_prompt_name_keeps_e5_without_prompt_name() -> None:
    assert resolve_query_prompt_name("intfloat/multilingual-e5-base") is None


def test_prepare_query_inputs_uses_prompt_name_when_present() -> None:
    inputs = prepare_query_inputs(["alpha", "beta"], query_prompt_name="query")

    assert inputs == ["alpha", "beta"]


def test_prepare_query_inputs_falls_back_to_e5_instruction_prefix() -> None:
    inputs = prepare_query_inputs(["alpha"], query_prompt_name=None)

    assert inputs == ["Instruct: Retrieve the most relevant video fragment.\nQuery: alpha"]


def test_prepare_query_inputs_uses_prompt_text_when_provided() -> None:
    inputs = prepare_query_inputs(["alpha"], query_prompt_name="query", query_prompt_text="Prompt:")

    assert inputs == ["Prompt:alpha"]


def test_resolve_query_prompt_text_reads_local_sentence_transformer_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config_sentence_transformers.json"
    config_path.write_text(json.dumps({"prompts": {"query": "LocalPrompt:"}}), encoding="utf-8")

    assert resolve_query_prompt_text(str(tmp_path), "query") == "LocalPrompt:"


def test_resolve_query_prompt_text_falls_back_to_default_qwen_prompt() -> None:
    prompt = resolve_query_prompt_text("Qwen/Qwen3-Embedding-0.6B")

    assert prompt == "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
