"""Lightweight ASR contracts and backend selection for V5."""

from __future__ import annotations

from dataclasses import dataclass

from v5.config import Config
from v5.contracts import AsrBackend, AsrLanguage, VideoAsset


@dataclass(frozen=True)
class AsrModelSpec:
    """Static model definition for one sherpa-onnx ASR backend.

    Attributes:
        backend: Stable backend identifier.
        language: Primary language covered by the backend.
        model_name: Human-readable model name.
        repo_id: Hugging Face repository used to download the checkpoint.
        model_dir: Local directory used to store the checkpoint.
        encoder_filename: Encoder ONNX filename.
        decoder_filename: Decoder ONNX filename.
        joiner_filename: Joiner ONNX filename.
        tokens_filename: Tokens file name.
        model_type: sherpa-onnx recognizer type.
        decoding_method: Decoding method passed to sherpa-onnx.
        feature_dim: Acoustic feature dimension.
        num_threads: CPU threads used by the recognizer.
    """

    backend: AsrBackend
    language: AsrLanguage
    model_name: str
    repo_id: str
    model_dir: str
    encoder_filename: str = "encoder.int8.onnx"
    decoder_filename: str = "decoder.onnx"
    joiner_filename: str = "joiner.onnx"
    tokens_filename: str = "tokens.txt"
    model_type: str = "nemo_transducer"
    decoding_method: str = "greedy_search"
    feature_dim: int = 80
    num_threads: int = 4


@dataclass(frozen=True)
class AsrPlan:
    """Resolved ASR execution plan for one video asset.

    Attributes:
        backend: Selected ASR backend identifier.
        language: Resolved language used to choose the backend.
        model: Static model specification for the selected backend.
        cache_namespace: Stable namespace used for transcript cache keys.
        reason: Short explanation of why the backend was selected.
    """

    backend: AsrBackend
    language: AsrLanguage
    model: AsrModelSpec
    cache_namespace: str
    reason: str


def build_model_specs(cfg: Config) -> dict[AsrBackend, AsrModelSpec]:
    """Build ASR model definitions from the runtime config.

    Args:
        cfg: Runtime configuration.

    Returns:
        Mapping from backend identifier to static model spec.
    """
    return {
        "gigaam_v3": AsrModelSpec(
            backend="gigaam_v3",
            language="ru",
            model_name="GigaAM v3",
            repo_id=cfg.gigaam_repo_id,
            model_dir=cfg.gigaam_model_dir,
            num_threads=cfg.asr_num_threads,
        ),
        "parakeet_tdt_0_6b_v2": AsrModelSpec(
            backend="parakeet_tdt_0_6b_v2",
            language="en",
            model_name="Parakeet TDT 0.6B v2",
            repo_id=cfg.parakeet_repo_id,
            model_dir=cfg.parakeet_model_dir,
            num_threads=cfg.asr_num_threads,
        ),
    }


def normalize_language_hint(value: AsrLanguage | str | None) -> AsrLanguage:
    """Normalize a free-form language hint into a supported ASR language.

    Args:
        value: Raw language hint from config or manifest.

    Returns:
        Normalized supported language identifier.
    """
    if value is None:
        return "unknown"
    normalized = str(value).strip().lower()
    aliases: dict[str, AsrLanguage] = {
        "ru": "ru",
        "rus": "ru",
        "russian": "ru",
        "en": "en",
        "eng": "en",
        "english": "en",
        "unknown": "unknown",
        "auto": "unknown",
        "": "unknown",
    }
    return aliases.get(normalized, "unknown")


def resolve_asr_backend(cfg: Config, asset: VideoAsset) -> tuple[AsrBackend, AsrLanguage, str]:
    """Resolve which ASR backend should be used for one asset.

    Args:
        cfg: Runtime configuration.
        asset: Video asset with optional language or backend hints.

    Returns:
        Backend identifier, normalized language, and human-readable reason.
    """
    if asset.asr_backend_hint is not None:
        language = normalize_language_hint(asset.language_hint)
        return asset.asr_backend_hint, language, "asset.asr_backend_hint"

    language = normalize_language_hint(asset.language_hint)
    if cfg.asr_selection_strategy == "by_language_hint":
        if language == "en":
            return "parakeet_tdt_0_6b_v2", language, "language_hint=en"
        if language == "ru":
            return "gigaam_v3", language, "language_hint=ru"

    return cfg.default_asr_backend, "unknown", f"default_asr_backend={cfg.default_asr_backend}"


def resolve_asr_plan(cfg: Config, asset: VideoAsset) -> AsrPlan:
    """Resolve a complete ASR plan for one video asset.

    Args:
        cfg: Runtime configuration.
        asset: Video asset with optional ASR hints.

    Returns:
        Fully resolved ASR plan for preprocessing.
    """
    backend, language, reason = resolve_asr_backend(cfg, asset)
    model = build_model_specs(cfg)[backend]
    resolved_language = model.language if language == "unknown" else language
    return AsrPlan(
        backend=backend,
        language=resolved_language,
        model=model,
        cache_namespace=f"{backend}_{resolved_language}",
        reason=reason,
    )
