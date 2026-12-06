"""Small deterministic text helpers shared by the state machine and rules."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_NEGATION = re.compile(
    r"\b(?:not|never|cannot|unable|unfortunately|failed|without)\b|n't", re.IGNORECASE
)


def norm(text: str) -> str:
    """Lowercase, straighten curly apostrophes and collapse whitespace."""
    straightened = text.replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(straightened.lower().split())


@lru_cache(maxsize=4096)
def phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(norm(phrase))}(?!\w)")


def find_phrases(text: str, phrases: Iterable[str]) -> list[str]:
    """Phrases (as configured) that occur in `text`, whole-word, case-insensitive."""
    haystack = norm(text)
    return [p for p in phrases if phrase_pattern(p).search(haystack)]


def contains_any(text: str, phrases: Iterable[str]) -> bool:
    return bool(find_phrases(text, phrases))


def sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_SPLIT.split(text) if part.strip()]


def is_negated(sentence: str) -> bool:
    return bool(_NEGATION.search(norm(sentence)))
