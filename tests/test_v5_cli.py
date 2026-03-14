"""Tests for the V5 CLI defaults and flag handling."""

# ruff: noqa: S101

from pathlib import Path

import pytest

from v5.cli import _build_or_load_pipeline, build_parser
from v5.config import Config
from v5.runtime import Pipeline


def _capture_cfg(monkeypatch: pytest.MonkeyPatch) -> dict[str, Config | Path]:
    captured: dict[str, Config | Path] = {}

    def fake_from_index(path: str, cfg: Config) -> object:
        captured["path"] = Path(path)
        captured["cfg"] = cfg
        return object()

    monkeypatch.setattr(Pipeline, "from_index", fake_from_index)
    return captured


def test_cli_defaults_follow_dense60_mainline_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_path = tmp_path / "index.pkl"
    index_path.write_bytes(b"stub")
    captured = _capture_cfg(monkeypatch)

    args = build_parser().parse_args(["search", "--index", str(index_path), "--query", "alpha"])
    _build_or_load_pipeline(args)

    cfg = captured["cfg"]
    assert isinstance(cfg, Config)
    assert cfg.fragment_generation_strategy == "fixed_windows"
    assert cfg.fragment_window_sec == 60.0
    assert cfg.fragment_stride_sec == 20.0
    assert cfg.dense_search_strategy == "fragment_only"
    assert cfg.prepared_transcripts_path is None
    assert cfg.fragment_lexical_hybrid_enabled is False
    assert cfg.scene_lexical_hybrid_enabled is False
    assert cfg.secondary_rerank_enabled is False
    assert cfg.local_refinement_enabled is False
    assert cfg.text_model_trust_remote_code is False
    assert cfg.text_query_prompt_name is None
    assert cfg.text_batch_size == 64
    assert cfg.text_max_seq_length is None


def test_cli_boolean_overrides_do_not_flip_defaults_implicitly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index_path = tmp_path / "index.pkl"
    index_path.write_bytes(b"stub")
    captured = _capture_cfg(monkeypatch)

    args = build_parser().parse_args(
        [
            "search",
            "--index",
            str(index_path),
            "--query",
            "alpha",
            "--no-fragment-lexical-hybrid",
            "--scene-lexical-hybrid",
            "--no-secondary-rerank",
            "--local-refinement",
            "--prepared-transcripts",
            "dataset/audio_text_segments.parquet",
            "--trust-remote-code",
            "--text-query-prompt-name",
            "query",
            "--text-batch-size",
            "8",
            "--text-max-seq-length",
            "512",
        ]
    )
    _build_or_load_pipeline(args)

    cfg = captured["cfg"]
    assert isinstance(cfg, Config)
    assert cfg.fragment_lexical_hybrid_enabled is False
    assert cfg.scene_lexical_hybrid_enabled is True
    assert cfg.secondary_rerank_enabled is False
    assert cfg.local_refinement_enabled is True
    assert cfg.prepared_transcripts_path == "dataset/audio_text_segments.parquet"
    assert cfg.text_model_trust_remote_code is True
    assert cfg.text_query_prompt_name == "query"
    assert cfg.text_batch_size == 8
    assert cfg.text_max_seq_length == 512
