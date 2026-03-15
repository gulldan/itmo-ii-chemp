"""Query normalization helpers for multilingual, typo-tolerant retrieval."""

from __future__ import annotations

import re
import unicodedata

_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[\w]+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁ]")

_EN_TO_RU = str.maketrans(
    {
        "q": "й",
        "w": "ц",
        "e": "у",
        "r": "к",
        "t": "е",
        "y": "н",
        "u": "г",
        "i": "ш",
        "o": "щ",
        "p": "з",
        "[": "х",
        "]": "ъ",
        "a": "ф",
        "s": "ы",
        "d": "в",
        "f": "а",
        "g": "п",
        "h": "р",
        "j": "о",
        "k": "л",
        "l": "д",
        ";": "ж",
        "'": "э",
        "z": "я",
        "x": "ч",
        "c": "с",
        "v": "м",
        "b": "и",
        "n": "т",
        "m": "ь",
        ",": "б",
        ".": "ю",
        "/": ".",
    }
)
_RU_TO_EN = str.maketrans({value: key for key, value in _EN_TO_RU.items()})


def normalize_text(text: str) -> str:
    """Lowercase and normalize whitespace/punctuation for retrieval."""
    normalized = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    normalized = normalized.replace("’", "'").replace("`", "'").replace("–", "-")
    normalized = _SPACE_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_words(text: str) -> list[str]:
    """Tokenize normalized text into word-like pieces."""
    return [token for token in _WORD_RE.findall(normalize_text(text)) if len(token) > 1]


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """Return character n-grams for typo-tolerant sparse matching."""
    collapsed = normalize_text(text).replace(" ", "")
    if len(collapsed) < n:
        return [collapsed] if collapsed else []
    return [collapsed[i : i + n] for i in range(len(collapsed) - n + 1)]


def swap_keyboard_layout(text: str) -> str:
    """Swap between EN and RU keyboard layouts for mistyped queries."""
    lowered = normalize_text(text)
    ru_swapped = lowered.translate(_EN_TO_RU)
    if ru_swapped != lowered:
        return ru_swapped
    return lowered.translate(_RU_TO_EN)


def generate_query_variants(query: str) -> list[str]:
    """Generate a small set of normalized query variants."""
    variants: list[str] = []
    for candidate in (query, normalize_text(query), swap_keyboard_layout(query)):
        normalized = normalize_text(candidate)
        if normalized and normalized not in variants:
            variants.append(normalized)
    return variants


def contains_cyrillic(text: str) -> bool:
    """Return whether the text contains at least one Cyrillic character."""
    return bool(_CYRILLIC_RE.search(text))
