"""Tests for V5 text-encoder prompt handling."""

# ruff: noqa: S101

from v5.text_encoder import prepare_query_inputs, resolve_query_prompt_name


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
