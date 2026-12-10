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

    def token_spans(self, text: str, /) -> Sequence[tuple[int, int]]:
        """Return the ``(start, end)`` character span of each token in ``text``."""
        ...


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
    """Weight of the length component."""
    density_weight: float = 0.30
    """Weight of the information density component."""
    duplicate_weight: float = 0.20
    """Weight of the duplicate component."""
    structure_weight: float = 0.20
    """Weight of the structure component (headings and code fences)."""
    duplicate_score: float = 0.35
    """Duplicate component for a chunk whose normalized text appears more than once."""
    too_short_below: int = 20
    """Chunks with fewer words get the ``too_short`` warning."""
    too_long_above: int = 900
    """Chunks with more words get the ``too_long`` warning."""
    ideal_min: int = 80
    """Lower bound in words of the range that gets the full length component."""
    ideal_max: int = 700
    """Upper bound in words of the range that gets the full length component."""
    low_density_threshold: float = 0.45
    """Density component below which a chunk gets ``low_information_density``."""
    boilerplate_terms: tuple[str, ...] = _DEFAULT_BOILERPLATE_TERMS
    """Case-insensitive terms that indicate boilerplate. A term matches only as whole
    words: ``home`` matches "Home page" but not "homework"."""
    boilerplate_min_matches: int = 4
    """Distinct ``boilerplate_terms`` a chunk must contain to get ``boilerplate``."""
    boilerplate_penalty: float = 0.25
    """Score subtracted for the ``boilerplate`` warning."""
    duplicate_penalty: float = 0.15
    """Score subtracted for the ``duplicate_likelihood`` warning."""
    low_density_penalty: float = 0.15
    """Score subtracted for the ``low_information_density`` warning."""
    length_penalty: float = 0.05
    """Score subtracted for ``too_short`` or ``too_long``."""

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
    """A scored chunk of text with its position in the source document."""

    text: str
    """Chunk text, an exact slice of the cleaned document text."""
    tokens: int | None = None
    """Length in tokens with a tokenizer, otherwise in whitespace-separated words."""
    score: float | None = None
    """Quality score from 0 to 1; ``None`` if the chunk was not scored."""
    warnings: list[str] = field(default_factory=list)
    """Quality warning labels such as ``too_short`` or ``boilerplate``."""
    source_document: str | None = None
    """Name of the document the chunk came from; ``None`` outside a pipeline."""
    chunk_index: int | None = None
    """Position of the chunk within its document."""
    start_offset: int | None = None
    """Start offset into the cleaned text (the text passed to the chunker), not the raw
    file."""
    end_offset: int | None = None
    """End offset (exclusive) into the cleaned text."""
    code_language: str | None = None
    """Language of the fenced code block the chunk starts inside: the first word of the
    fence's info string (``""`` if there is none), or ``None`` outside code. A piece
    from the middle of a split code block carries its language here instead of in its
    text."""


@dataclass(slots=True)
class ChunkMetadata:
    """Where a chunk came from; one entry per chunk in ``PipelineResult.chunks``."""

    source_document: str
    """Name of the document the chunk came from."""
    chunk_index: int
    """Position of the chunk within its document."""
    start_offset: int
    """Start offset into the cleaned text."""
    end_offset: int
    """End offset (exclusive) into the cleaned text."""
    code_language: str | None = None
    """Language of the fenced code block the chunk starts inside; see
    ``Chunk.code_language``."""


@dataclass(slots=True)
class DocumentInfo:
    """What a custom ``keep`` policy sees about each document."""

    name: str
    """Document name, as used in ``Chunk.source_document``."""
    path: str | None = None
    """File path; ``None`` for raw-text input."""
    modified: float | None = None
    """File modification time (POSIX seconds); ``None`` for raw-text input."""
    frontmatter: dict[str, Any] = field(default_factory=dict)
    """Leading YAML/TOML frontmatter: scalars as strings, lists as lists of strings,
    anything more complex as its raw text. Empty if there is none."""


@dataclass(slots=True)
class DuplicateInfo:
    """A chunk removed by dedupe and the chunk kept in its place."""

    kind: str
    """``"exact"``, ``"normalized"`` (formatting only), or ``"near_duplicate"``
    (content differs)."""
    similarity: float
    """Shingle similarity to the kept chunk; 1.0 for exact and normalized
    duplicates."""
    removed: ChunkMetadata
    """The chunk that was removed."""
    kept: ChunkMetadata
    """The chunk kept in its place."""


@dataclass(slots=True)
class DocumentError:
    """A document skipped because reading or processing it failed."""

    name: str
    """Document name."""
    error_type: str
    """Exception class name, e.g. ``"PermissionError"``."""
    message: str
    """Exception message."""


@dataclass(slots=True)
class PipelineStats:
    """Summary counts for a run, or for one batch of ``Pipeline.stream``."""

    total_documents: int = 0
    """Documents processed, excluding failed ones."""
    total_chunks: int = 0
    """Chunks kept after dedupe."""
    average_chunk_size: float = 0.0
    """Mean kept chunk size in whitespace-separated words."""
    duplicate_ratio: float = 0.0
    """Share of produced chunks that dedupe removed."""
    low_quality_chunk_count: int = 0
    """Kept chunks with a score below 0.5."""


@dataclass(slots=True)
class PipelineMetrics:
    """Where a run spent its time, and the shape of its output.

    Stage times are wall-clock seconds. For ``Pipeline.stream`` each result covers its
    own batch only. Load, clean, and chunk times are summed per document, so with
    ``Pipeline(max_workers=N)`` they can exceed elapsed time; ``wall_seconds`` is the
    elapsed time end to end, including work outside the timed stages.
    """

    load_seconds: float = 0.0
    """Time reading files (and frontmatter for ``keep`` and ``group``)."""
    clean_seconds: float = 0.0
    """Time cleaning, including frontmatter stripping."""
    chunk_seconds: float = 0.0
    """Time chunking."""
    dedupe_seconds: float = 0.0
    """Time removing duplicates."""
    score_seconds: float = 0.0
    """Time scoring."""
    input_documents: int = 0
    """Documents found in the source, including superseded and failed ones."""
    output_chunks: int = 0
    """Chunks in the result."""
    dedupe_removal_rate: float = 0.0
    """Share of produced chunks that dedupe removed."""
    chunk_chars_min: int = 0
    """Smallest output chunk in characters; 0 when there are no chunks."""
    chunk_chars_max: int = 0
    """Largest output chunk in characters; 0 when there are no chunks."""
    chunk_chars_mean: float = 0.0
    """Mean output chunk size in characters; 0 when there are no chunks."""
    chunk_chars_p50: int = 0
    """Median output chunk size in characters; 0 when there are no chunks."""
    chunk_chars_p95: int = 0
    """95th percentile output chunk size in characters; 0 when there are no chunks."""
    wall_seconds: float = 0.0
    """Elapsed time of the run, or of the batch for ``Pipeline.stream`` (excluding
    time the caller spends between batches)."""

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
    """Detailed output of ``dedupe_chunks(..., return_stats=True)``."""

    retained_chunks: list[str]
    """Chunks kept, in input order."""
    removed_chunks: list[str]
    """Chunks removed as duplicates, in input order."""
    duplicate_count: int
    """Number of removed chunks."""
    duplicate_ratio: float
    """Share of input chunks that were removed."""
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    """One dict per kept chunk that has duplicates: ``retained_index``,
    ``retained_chunk``, and ``duplicates`` (entries as in ``duplicate_metadata``)."""
    duplicate_metadata: list[dict[str, Any]] = field(default_factory=list)
    """One dict per removed chunk, in input order: ``index``, ``chunk``,
    ``retained_index``, ``retained_chunk``, ``kind``, and ``similarity``."""
    retained_indices: list[int] = field(default_factory=list)
    """Input positions of ``retained_chunks``, in order."""


@dataclass(slots=True)
class PipelineResult:
    """Output of ``Pipeline.run``, or of one batch of ``Pipeline.stream``."""

    chunks: list[str]
    """Kept chunk texts. ``run()`` keeps input order; ``stream()`` with a ``keep``
    policy processes preferred documents first, so batches follow that order."""
    scored_chunks: list[Chunk]
    """Kept chunks with scores and metadata; empty with ``Pipeline(score=False)``."""
    stats: PipelineStats
    """Summary counts."""
    chunk_metadata: list[ChunkMetadata] = field(default_factory=list)
    """Source and offsets for each entry in ``chunks``."""
    warnings: list[str] = field(default_factory=list)
    """Run-level warnings such as ``skipped_unsupported_files``."""
    duplicates: list[DuplicateInfo] = field(default_factory=list)
    """Each chunk removed by dedupe and the chunk kept in its place."""
    superseded: dict[str, str] = field(default_factory=dict)
    """Superseded document name -> name of the version kept (``Pipeline.group``)."""
    errors: list[DocumentError] = field(default_factory=list)
    """Documents skipped under ``Pipeline(on_error="collect")``; empty otherwise."""
    metrics: PipelineMetrics = field(default_factory=PipelineMetrics)
    """Stage timings and output chunk sizes."""

    def save_report(self, path: str) -> None:
        """Write a report of this result to ``path``, creating parent folders.

        The format follows the suffix: ``.json`` (or no suffix), ``.md`` or
        ``.markdown``, ``.html`` or ``.htm``. Other suffixes raise ``ValueError``.
        """
        from pathlib import Path

        from .report import save_report

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_report(self, path)
