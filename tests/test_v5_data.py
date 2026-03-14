"""Tests for V5 corpus loading."""

# ruff: noqa: S101

from pathlib import Path

from v5.contracts import load_corpus


def test_load_corpus_allows_transcript_only_manifest(tmp_path: Path) -> None:
    transcript = tmp_path / "clip_001.srt"
    transcript.write_text("", encoding="utf-8")

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_file,transcript_path\n"
        "clip_001.mp4,clip_001.srt\n",
        encoding="utf-8",
    )

    assets = load_corpus(str(manifest))

    assert len(assets) == 1
    assert assets[0].video_file == "clip_001.mp4"
    assert assets[0].video_path is None
    assert assets[0].transcript_path == str(transcript.resolve())


def test_load_corpus_reads_language_and_backend_hints(tmp_path: Path) -> None:
    transcript = tmp_path / "clip_en.srt"
    transcript.write_text("", encoding="utf-8")

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_file,transcript_path,language,asr_backend\n"
        "clip_en.mp4,clip_en.srt,en,parakeet\n",
        encoding="utf-8",
    )

    assets = load_corpus(str(manifest))

    assert len(assets) == 1
    assert assets[0].language_hint == "en"
    assert assets[0].asr_backend_hint == "parakeet_tdt_0_6b_v2"
