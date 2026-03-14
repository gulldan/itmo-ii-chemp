"""Tests for lightweight V5 ASR interfaces."""

# ruff: noqa: S101

from v5.asr import resolve_asr_plan
from v5.config import Config
from v5.contracts import VideoAsset


def test_resolve_asr_plan_routes_russian_to_gigaam() -> None:
    asset = VideoAsset(video_file="clip_ru.mp4", language_hint="ru")

    plan = resolve_asr_plan(Config(), asset)

    assert plan.backend == "gigaam_v3"
    assert plan.language == "ru"


def test_resolve_asr_plan_routes_english_to_parakeet() -> None:
    asset = VideoAsset(video_file="clip_en.mp4", language_hint="en")

    plan = resolve_asr_plan(Config(), asset)

    assert plan.backend == "parakeet_tdt_0_6b_v2"
    assert plan.language == "en"


def test_resolve_asr_plan_prefers_explicit_backend_hint() -> None:
    asset = VideoAsset(
        video_file="clip.mp4",
        language_hint="ru",
        asr_backend_hint="parakeet_tdt_0_6b_v2",
    )

    plan = resolve_asr_plan(Config(), asset)

    assert plan.backend == "parakeet_tdt_0_6b_v2"
    assert plan.reason == "asset.asr_backend_hint"
