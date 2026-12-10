"""Shared public types for preembed."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from dataclasses import dataclass, field, replace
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


_DEFAULT_BOILERPLATE_TERMS = (
    "home",
    "login",
    "sign in",
    "privacy policy",
    "terms of service",
    "contact",
    "copyright",
)

_CODE_BOILERPLATE_TERMS = (
    "copyright",
    "all rights reserved",
    "licensed under",
    "spdx-license-identifier",
    "without warranties",
    "permission is hereby granted",
    "auto-generated",
    "do not edit",
)

_DISCLAIMER_TERMS = (
    "all rights reserved",
    "provided as is",
    'provided "as is"',
    "without warranty",
    "for informational purposes only",
)

_LEGAL_BOILERPLATE_TERMS = (
    *_DISCLAIMER_TERMS,
    "not legal advice",
    "does not constitute legal advice",
    "attorney advertising",
    "no attorney-client relationship",
    "consult a lawyer",
    "consult an attorney",
    "confidentiality notice",
    "intended recipient",
    "sign in",
    "login",
)

_MEDICAL_BOILERPLATE_TERMS = (
    *_DISCLAIMER_TERMS,
    "not medical advice",
    "not a substitute for professional medical advice",
    "consult your doctor",
    "consult your physician",
    "consult your healthcare provider",
    "consult a healthcare professional",
    "privacy policy",
    "terms of service",
    "sign in",
    "login",
)


@dataclass(frozen=True, slots=True)
class ScoreConfig:
    """Tunable parameters of the built-in chunk scorer; defaults reproduce its current scores.

    The score is ``length_weight * length + density_weight * density + duplicate_weight *
    duplicate + structure_weight * structure - warning penalties``, clamped to [0, 1].
    Weights are used as given (not normalized), so weights summing above 1 saturate.
    Length thresholds count whitespace words, the same unit the built-in scorer uses
    even when a tokenizer sets ``Chunk.tokens``.
    """

    length_weight: float = 0.30
    density_weight: float = 0.30
    duplicate_weight: float = 0.20
    structure_weight: float = 0.20
    # Duplicate component for a chunk whose normalized text appears more than once.
    duplicate_score: float = 0.35
    # "too_short" below this many words, "too_long" above that many.
    too_short_below: int = 20
    too_long_above: int = 900
    # Chunks within [ideal_min, ideal_max] words get the full length component.
    ideal_min: int = 80
    ideal_max: int = 700
    # "low_information_density" below this density component.
    low_density_threshold: float = 0.45
    # Case-insensitive whole words or phrases; "boilerplate" needs
    # boilerplate_min_matches distinct hits.
    boilerplate_terms: tuple[str, ...] = _DEFAULT_BOILERPLATE_TERMS
    boilerplate_min_matches: int = 4
    boilerplate_penalty: float = 0.25
    duplicate_penalty: float = 0.15
    low_density_penalty: float = 0.15
    # Shared by "too_short" and "too_long".
    length_penalty: float = 0.05

    def __post_init__(self) -> None:
        if isinstance(self.boilerplate_terms, str):
            raise TypeError(
                "boilerplate_terms must be an iterable of strings, not a string."
            )
        object.__setattr__(self, "boilerplate_terms", tuple(self.boilerplate_terms))
        weights = (
            self.length_weight,
            self.density_weight,
            self.duplicate_weight,
            self.structure_weight,
        )
        for name in (
            "length_weight",
            "density_weight",
            "duplicate_weight",
            "structure_weight",
            "boilerplate_penalty",
            "duplicate_penalty",
            "low_density_penalty",
            "length_penalty",
        ):
            _require_float(name, getattr(self, name), low=0.0)
        if not any(weights):
            raise ValueError("at least one score weight must be greater than 0.")
        _require_float("duplicate_score", self.duplicate_score, low=0.0, high=1.0)
        _require_float(
            "low_density_threshold", self.low_density_threshold, low=0.0, high=1.0
        )
        for name in (
            "too_short_below",
            "too_long_above",
            "ideal_min",
            "ideal_max",
            "boilerplate_min_matches",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not (
            self.too_short_below
            <= self.ideal_min
            <= self.ideal_max
            <= self.too_long_above
        ):
            raise ValueError(
                "thresholds must satisfy too_short_below <= ideal_min <= ideal_max "
                "<= too_long_above."
            )
        if any(
            not isinstance(term, str) or not term.strip()
            for term in self.boilerplate_terms
        ):
            raise ValueError("boilerplate_terms must be non-empty strings.")

    @classmethod
    def default(cls) -> ScoreConfig:
        """Return the built-in configuration."""
        return cls()

    @classmethod
    def code(cls) -> ScoreConfig:
        """Preset for source code and code-heavy docs.

        Code repeats keywords and short symbols, and a complete function can be a few
        lines, so density counts less and short chunks are not penalized as much.
        License headers count as boilerplate instead of site navigation words, which
        are ordinary identifiers in code (``login``, ``home``, ``contact``).
        """
        return cls(
            density_weight=0.15,
            duplicate_weight=0.25,
            structure_weight=0.30,
            too_short_below=5,
            ideal_min=25,
            low_density_threshold=0.25,
            low_density_penalty=0.05,
            boilerplate_terms=_CODE_BOILERPLATE_TERMS,
            boilerplate_min_matches=2,
        )

    @classmethod
    def legal(cls) -> ScoreConfig:
        """Preset for contracts, policies, and other legal text.

        Flags chunks with two or more disclaimer phrases ("all rights reserved",
        "not legal advice", ...). Words such as "copyright", "privacy policy", or
        "terms of service" are left out because legal text discusses them.
        """
        return cls(
            boilerplate_terms=_LEGAL_BOILERPLATE_TERMS, boilerplate_min_matches=2
        )

    @classmethod
    def medical(cls) -> ScoreConfig:
        """Preset for clinical and health content.

        Flags chunks with two or more disclaimer phrases ("not medical advice",
        "consult your doctor", ...). "home" and "contact" are left out because they
        occur in clinical text (home care, contact dermatitis).
        """
        return cls(
            boilerplate_terms=_MEDICAL_BOILERPLATE_TERMS, boilerplate_min_matches=2
        )

    def with_extra_boilerplate(self, terms: Iterable[str]) -> ScoreConfig:
        """Return a copy that also counts ``terms`` as boilerplate indicators."""
        if isinstance(terms, str):
            raise TypeError(
                "terms must be an iterable of strings, not a single string."
            )
        return replace(self, boilerplate_terms=(*self.boilerplate_terms, *terms))


def _require_float(
    name: str, value: object, *, low: float, high: float | None = None
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < low
        or (high is not None and value > high)
    ):
        bound = (
            f"between {low:g} and {high:g}" if high is not None else f"at least {low:g}"
        )
        raise ValueError(f"{name} must be a finite number {bound}.")


@dataclass(slots=True)
class Chunk:
    text: str
    tokens: int | None = None
    score: float | None = None
    warnings: list[str] = field(default_factory=list)
    source_document: str | None = None
    chunk_index: int | None = None
    # Offsets into the cleaned text (the text passed to the chunker), not the raw file.
    start_offset: int | None = None
    end_offset: int | None = None
    # Language of the fenced code block this chunk starts inside: the first word of the
    # fence's info string ("" if there is none), or None outside code. Chunks are exact
    # slices of the cleaned text, so a piece from the middle of a split code block carries its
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
    # Leading YAML/TOML frontmatter: scalars as strings, lists as lists of strings,
    # anything more complex as its raw text. Empty if there is none.
    frontmatter: dict[str, Any] = field(default_factory=dict)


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
class PipelineMetrics:
    """Where a run spent its time, and the shape of its output.

    Stage times are wall-clock seconds. For ``Pipeline.stream`` each result covers its
    own batch only. Load, clean, and chunk times are summed per document, so with
    ``Pipeline(max_workers=N)`` they can exceed elapsed time; ``wall_seconds`` is the
    elapsed time end to end, including work outside the timed stages.
    """

    # Reading files (and frontmatter for keep/group), cleaning (including frontmatter
    # stripping), chunking, dedupe, and scoring.
    load_seconds: float = 0.0
    clean_seconds: float = 0.0
    chunk_seconds: float = 0.0
    dedupe_seconds: float = 0.0
    score_seconds: float = 0.0
    # Documents found in the source, including superseded and failed ones.
    input_documents: int = 0
    output_chunks: int = 0
    # Share of produced chunks that dedupe removed.
    dedupe_removal_rate: float = 0.0
    # Output chunk sizes in characters; all 0 when there are no chunks.
    chunk_chars_min: int = 0
    chunk_chars_max: int = 0
    chunk_chars_mean: float = 0.0
    chunk_chars_p50: int = 0
    chunk_chars_p95: int = 0
    # Elapsed time of the run, or of the batch for Pipeline.stream (excluding time the
    # caller spends between batches).
    wall_seconds: float = 0.0

    @property
    def total_seconds(self) -> float:
        """Sum of the stage times; see ``wall_seconds`` for elapsed time."""
        return (
            self.load_seconds
            + self.clean_seconds
            + self.chunk_seconds
            + self.dedupe_seconds
            + self.score_seconds
        )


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
    metrics: PipelineMetrics = field(default_factory=PipelineMetrics)

    def save_report(self, path: str) -> None:
        from pathlib import Path

        from .report import save_report

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_report(self, path)
