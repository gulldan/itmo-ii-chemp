"""Tests for V5 corpus loading."""

# ruff: noqa: S101

import pickle
from pathlib import Path

import polars as pl

from v5.contracts import load_corpus, load_ground_truth, load_queries, load_train_qa_examples


def test_load_corpus_allows_transcript_only_manifest(tmp_path: Path) -> None:
    transcript = tmp_path / "clip_001.srt"
    transcript.write_text("", encoding="utf-8")

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_file,transcript_path\nclip_001.mp4,clip_001.srt\n",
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
        "video_file,transcript_path,language,asr_backend\nclip_en.mp4,clip_en.srt,en,parakeet\n",
        encoding="utf-8",
    )

    assets = load_corpus(str(manifest))

    assert len(assets) == 1
    assert assets[0].language_hint == "en"
    assert assets[0].asr_backend_hint == "parakeet_tdt_0_6b_v2"


def test_load_corpus_reads_kaggle_transcript_bundle(tmp_path: Path) -> None:
    dataset_root = tmp_path / "video-rag"
    videos_dir = dataset_root / "videos"
    videos_dir.mkdir(parents=True)
    (videos_dir / "video_abcd1234.webm").write_text("", encoding="utf-8")

    (dataset_root / "video_files.csv").write_text(
        "video_path\nvideos/video_abcd1234.webm\n",
        encoding="utf-8",
    )
    with (dataset_root / "transcripts.pkl").open("wb") as handle:
        pickle.dump(
            {
                "videos/video_abcd1234.opus": [
                    {"start": 0.0, "end": 1.25, "text": "Hello there"},
                    {"start": 1.25, "end": 3.0, "text": "General Kenobi"},
                ]
            },
            handle,
        )

    assets = load_corpus(str(dataset_root))

    assert len(assets) == 1
    assert assets[0].video_file == "videos/video_abcd1234.webm"
    assert assets[0].video_path == str((videos_dir / "video_abcd1234.webm").resolve())
    assert assets[0].transcript_entries is not None
    assert len(assets[0].transcript_entries) == 2
    assert assets[0].transcript_entries[0].start_ms == 0
    assert assets[0].transcript_entries[1].end_ms == 3000


def test_load_corpus_reads_external_parquet_transcript_bundle(tmp_path: Path) -> None:
    dataset_root = tmp_path / "video-rag"
    videos_dir = dataset_root / "videos"
    videos_dir.mkdir(parents=True)
    (videos_dir / "video_abcd1234.webm").write_text("", encoding="utf-8")

    (dataset_root / "video_files.csv").write_text(
        "video_path\nvideos/video_abcd1234.webm\n",
        encoding="utf-8",
    )

    parquet_path = tmp_path / "audio_text_segments.parquet"
    pl.DataFrame(
        {
            "video_file": ["video_abcd1234", "video_abcd1234"],
            "start": [0.0, 1.25],
            "end": [1.25, 3.0],
            "text": ["Hello there", "General Kenobi"],
        }
    ).write_parquet(parquet_path)

    assets = load_corpus(str(dataset_root), prepared_transcripts_path=str(parquet_path))

    assert len(assets) == 1
    assert assets[0].video_file == "videos/video_abcd1234.webm"
    assert assets[0].video_path == str((videos_dir / "video_abcd1234.webm").resolve())
    assert assets[0].transcript_entries is not None
    assert len(assets[0].transcript_entries) == 2
    assert assets[0].transcript_entries[0].start_ms == 0
    assert assets[0].transcript_entries[1].end_ms == 3000


def test_load_corpus_external_bundle_does_not_expand_explicit_video_index(tmp_path: Path) -> None:
    dataset_root = tmp_path / "video-rag"
    videos_dir = dataset_root / "videos"
    videos_dir.mkdir(parents=True)
    (videos_dir / "video_abcd1234.webm").write_text("", encoding="utf-8")

    (dataset_root / "video_files.csv").write_text(
        "video_path\nvideos/video_abcd1234.webm\n",
        encoding="utf-8",
    )

    parquet_path = tmp_path / "audio_text_segments.parquet"
    pl.DataFrame(
        {
            "video_file": ["video_abcd1234", "video_extra9999"],
            "start": [0.0, 0.0],
            "end": [1.25, 1.0],
            "text": ["Hello there", "Should be ignored"],
        }
    ).write_parquet(parquet_path)

    assets = load_corpus(str(dataset_root), prepared_transcripts_path=str(parquet_path))

    assert len(assets) == 1
    assert assets[0].video_file == "videos/video_abcd1234.webm"


def test_load_corpus_expands_full_video_parquet_transcript_row(tmp_path: Path) -> None:
    dataset_root = tmp_path / "video-rag"
    videos_dir = dataset_root / "videos"
    videos_dir.mkdir(parents=True)
    (videos_dir / "video_abcd1234.webm").write_text("", encoding="utf-8")

    (dataset_root / "video_files.csv").write_text(
        "video_path\nvideos/video_abcd1234.webm\n",
        encoding="utf-8",
    )

    parquet_path = tmp_path / "audio_text_full_async_split4.parquet"
    pl.DataFrame(
        {
            "audio_path": ["audio/audio_abcd1234.opus"],
            "video_file": ["video_abcd1234"],
            "start": [0.0],
            "end": [12.0],
            "duration_sec": [12.0],
            "text": [
                "Hello there. General Kenobi. "
                "This is a much longer sentence that keeps talking about cabinets mirrors and tools so that "
                "the loader has enough material for one pseudo segment. "
                "Here is another sentence about bathroom repairs lighting shelves and paint choices which "
                "should push the transcript over the chunk target. "
                "Finally we add one more sentence about screws anchors drills and measurements so the test "
                "cannot collapse back into a single full-video entry."
            ],
            "text_len": [468],
            "asr_mode": ["split4_concat_async"],
        }
    ).write_parquet(parquet_path)

    assets = load_corpus(str(dataset_root), prepared_transcripts_path=str(parquet_path))

    assert len(assets) == 1
    assert assets[0].transcript_entries is not None
    assert len(assets[0].transcript_entries) >= 2
    assert assets[0].transcript_entries[0].start_ms == 0
    assert assets[0].transcript_entries[-1].end_ms == 12_000
    assert all(entry.end_ms > entry.start_ms for entry in assets[0].transcript_entries)


def test_load_corpus_falls_back_to_default_bundle_for_missing_prepared_rows(tmp_path: Path) -> None:
    dataset_root = tmp_path / "video-rag"
    videos_dir = dataset_root / "videos"
    videos_dir.mkdir(parents=True)
    (videos_dir / "video_abcd1234.webm").write_text("", encoding="utf-8")
    (videos_dir / "video_ffff0000.mp4").write_text("", encoding="utf-8")

    (dataset_root / "video_files.csv").write_text(
        "video_path\nvideos/video_abcd1234.webm\nvideos/video_ffff0000.mp4\n",
        encoding="utf-8",
    )
    with (dataset_root / "transcripts.pkl").open("wb") as handle:
        pickle.dump(
            {
                "videos/video_abcd1234.opus": [{"start": 0.0, "end": 2.0, "text": "bundle one"}],
                "videos/video_ffff0000.opus": [{"start": 0.0, "end": 3.0, "text": "fallback two"}],
            },
            handle,
        )

    parquet_path = tmp_path / "audio_text_full_async_split4.parquet"
    pl.DataFrame(
        {
            "audio_path": ["audio/audio_abcd1234.opus"],
            "video_file": ["video_abcd1234"],
            "start": [0.0],
            "end": [5.0],
            "duration_sec": [5.0],
            "text": ["primary transcript. with enough words to keep it valid."],
            "text_len": [54],
            "asr_mode": ["split4_concat_async"],
        }
    ).write_parquet(parquet_path)

    assets = load_corpus(str(dataset_root), prepared_transcripts_path=str(parquet_path))

    assert [asset.video_file for asset in assets] == ["videos/video_abcd1234.webm", "videos/video_ffff0000.mp4"]
    assert assets[0].transcript_entries is not None
    assert assets[0].transcript_entries[0].end_ms == 5000
    assert assets[1].transcript_entries is not None
    assert assets[1].transcript_entries[0].text == "fallback two"


def test_load_queries_supports_query_id_column(tmp_path: Path) -> None:
    queries_csv = tmp_path / "test.csv"
    queries_csv.write_text(
        "query_id,question\n1102,Where is the bridge scene?\n",
        encoding="utf-8",
    )

    queries = load_queries(str(queries_csv))

    assert len(queries) == 1
    assert queries[0].entry_id == "1102"
    assert queries[0].id_column == "query_id"
    assert queries[0].query == "Where is the bridge scene?"


def test_load_ground_truth_supports_question_id_and_multilingual_columns(tmp_path: Path) -> None:
    ground_truth_csv = tmp_path / "train_qa.csv"
    ground_truth_csv.write_text(
        "fragment_id,question_id,question_en,question_ru,video_file,start,end\n"
        "frag_1,7,How to board?,Как сесть?,videos/video_abcd1234.webm,12.5,20.0\n"
        "frag_2,7,How to board?,Как сесть?,videos/video_ffff0000.mp4,30.0,45.0\n",
        encoding="utf-8",
    )

    judgements = load_ground_truth(str(ground_truth_csv))

    assert len(judgements) == 1
    assert judgements[0].entry_id == "7"
    assert judgements[0].query == "Как сесть?"
    assert [fragment.video_file for fragment in judgements[0].relevant_fragments] == [
        "videos/video_abcd1234.webm",
        "videos/video_ffff0000.mp4",
    ]
    assert judgements[0].relevant_fragments[0].start_ms == 12500


def test_load_train_qa_examples_preserves_topic_multilingual_fields_and_answer(tmp_path: Path) -> None:
    train_csv = tmp_path / "train_qa.csv"
    train_csv.write_text(
        "question_id,topic,question_en,question_ru,answer_en,video_file,start,end\n"
        "7,learn-urdu,How to greet?,Как поздороваться?,Say assalamu alaikum,videos/video_abcd1234.webm,12.5,20.0\n",
        encoding="utf-8",
    )

    examples = load_train_qa_examples(str(train_csv))

    assert len(examples) == 1
    assert examples[0].question_id == "7"
    assert examples[0].topic == "learn-urdu"
    assert examples[0].question_en == "How to greet?"
    assert examples[0].question_ru == "Как поздороваться?"
    assert examples[0].answer_en == "Say assalamu alaikum"
    assert examples[0].video_file == "videos/video_abcd1234.webm"
    assert examples[0].start_ms == 12500
    assert examples[0].end_ms == 20000
