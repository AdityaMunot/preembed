"""Shared public types for preembed."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    """Callable that accepts a string and returns an iterable of tokens."""

    def __call__(self, text: str, /) -> Iterable[object]: ...


@runtime_checkable
class OffsetTokenizer(Protocol):
    """Tokenizer that can also report each token's ``(start, end)`` character span.

    Token mode tokenizes each document once with ``token_spans`` and counts tokens per
    candidate chunk from those spans, instead of re-tokenizing candidates. Spans must be
    in order and cover the text the way ``__call__`` tokenizes it.
    """

    def __call__(self, text: str, /) -> Iterable[object]: ...

    def token_spans(self, text: str, /) -> Sequence[tuple[int, int]]: ...


@runtime_checkable
class Scorer(Protocol):
    """Callable that accepts a chunk string and returns a score in [0.0, 1.0]."""

    def __call__(self, text: str, /) -> float: ...


@dataclass(slots=True)
class Chunk:
    text: str
    tokens: int | None = None
    score: float | None = None
    warnings: list[str] = field(default_factory=list)
    source_document: str | None = None
    chunk_index: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    # Language of the fenced code block this chunk starts inside: the first word of the
    # fence's info string ("" if there is none), or None outside code. Chunks are exact
    # source slices, so a piece from the middle of a split code block carries its
    # language here instead of in its text.
    code_language: str | None = None


@dataclass(slots=True)
class ChunkMetadata:
    source_document: str
    chunk_index: int
    start_offset: int
    end_offset: int
    code_language: str | None = None


@dataclass(slots=True)
class DocumentInfo:
    """What a custom ``keep`` policy sees about each document."""

    name: str
    # None for raw-text input.
    path: str | None = None
    # File modification time (POSIX seconds); None for raw-text input.
    modified: float | None = None


@dataclass(slots=True)
class DuplicateInfo:
    """A chunk removed by dedupe and the chunk kept in its place."""

    # "exact", "normalized" (formatting only), or "near_duplicate" (content differs)
    kind: str
    similarity: float
    removed: ChunkMetadata
    kept: ChunkMetadata


@dataclass(slots=True)
class DocumentError:
    """A document skipped because reading or processing it failed."""

    name: str
    # Exception class name, e.g. "PermissionError".
    error_type: str
    message: str


@dataclass(slots=True)
class PipelineStats:
    total_documents: int = 0
    total_chunks: int = 0
    average_chunk_size: float = 0.0
    duplicate_ratio: float = 0.0
    low_quality_chunk_count: int = 0


@dataclass(slots=True)
class DedupeResult:
    retained_chunks: list[str]
    removed_chunks: list[str]
    duplicate_count: int
    duplicate_ratio: float
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    duplicate_metadata: list[dict[str, Any]] = field(default_factory=list)
    # Input positions of retained_chunks, in order.
    retained_indices: list[int] = field(default_factory=list)


@dataclass(slots=True)
class PipelineResult:
    chunks: list[str]
    scored_chunks: list[Chunk]
    stats: PipelineStats
    chunk_metadata: list[ChunkMetadata] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duplicates: list[DuplicateInfo] = field(default_factory=list)
    # Superseded document name -> name of the version kept (Pipeline.group).
    superseded: dict[str, str] = field(default_factory=dict)
    # Documents skipped under Pipeline(on_error="collect"); empty otherwise.
    errors: list[DocumentError] = field(default_factory=list)

    def save_report(self, path: str) -> None:
        from pathlib import Path

        from .report import save_report

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_report(self, path)
