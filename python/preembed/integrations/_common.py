"""Shared helpers for framework adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..text import (
    _validate_threshold,
    chunk_text,
    clean_text,
    dedupe_chunks,
    score_chunks,
)
from ..types import Tokenizer

SCORE_KEY = "preembed_score"
WARNINGS_KEY = "preembed_warnings"


@dataclass(slots=True)
class Selection:
    """Index of a kept input item plus its optional quality score and warnings."""

    index: int
    score: float | None = None
    warnings: list[str] = field(default_factory=list)


def missing_dependency(framework: str, extra: str) -> ImportError:
    """Build an ImportError telling the user how to install a framework extra."""
    return ImportError(
        f"preembed.integrations.{extra} requires {framework}. "
        f'Install it with: pip install "preembed[{extra}]"'
    )


def validate_split_config(
    chunk_size: int, chunk_overlap: int, mode: str, tokenizer: Tokenizer | None
) -> None:
    """Validate splitter settings eagerly so errors surface at construction time."""
    validate_integer("chunk_size", chunk_size)
    validate_integer("chunk_overlap", chunk_overlap)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    if mode not in {"word", "token"}:
        raise ValueError("mode must be 'word' or 'token'.")
    if mode == "token" and (tokenizer is None or not callable(tokenizer)):
        raise TypeError("token mode requires a callable tokenizer.")


def validate_integer(name: str, value: object) -> None:
    """Reject non-integers, including bools (an int subclass)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")


def validate_filter_config(
    dedupe: bool, score: bool, min_score: float | None, threshold: float
) -> None:
    """Validate dedupe/score filter settings."""
    for name, value in {"dedupe": dedupe, "score": score}.items():
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    if min_score is not None:
        if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
            raise TypeError("min_score must be a number or None.")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1.")
        if not score:
            raise ValueError("min_score requires score=True.")
    _validate_threshold(threshold)


def validate_threshold(threshold: object) -> None:
    """Validate near_duplicate_threshold: a number in (0, 1], not a bool."""
    _validate_threshold(threshold)


def split(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    clean: bool,
    preserve_headings: bool,
    mode: str,
    tokenizer: Tokenizer | None,
) -> list[str]:
    """Optionally clean text, then chunk it with preembed."""
    if clean:
        text = clean_text(text, preserve_structure=True)
    if not text.strip():
        return []
    return chunk_text(
        text,
        chunk_size,
        chunk_overlap,
        preserve_headings,
        mode=mode,
        tokenizer=tokenizer,
    )


def select(
    texts: Sequence[str],
    *,
    dedupe: bool,
    score: bool,
    min_score: float | None,
    near_duplicate_threshold: float,
) -> list[Selection]:
    """Dedupe (keeping first occurrences) and score texts, returning kept indices."""
    indices = list(range(len(texts)))
    if dedupe and texts:
        result = dedupe_chunks(
            list(texts),
            return_stats=True,
            near_duplicate_threshold=near_duplicate_threshold,
        )
        removed = {item["index"] for item in result.duplicate_metadata}
        indices = [index for index in indices if index not in removed]

    selections = [Selection(index) for index in indices]
    if not score or not selections:
        return selections

    for selection, chunk in zip(
        selections, score_chunks([texts[i] for i in indices]), strict=True
    ):
        selection.score = chunk.score
        selection.warnings = list(chunk.warnings)

    if min_score is None:
        return selections
    return [s for s in selections if s.score is not None and s.score >= min_score]
