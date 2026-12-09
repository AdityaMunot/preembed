"""Python API for preembed."""

__all__ = [
    "Chunk",
    "ChunkMetadata",
    "DedupeResult",
    "DocumentError",
    "DocumentInfo",
    "DuplicateInfo",
    "OffsetTokenizer",
    "Pipeline",
    "PipelineMetrics",
    "PipelineResult",
    "PipelineStats",
    "PreembedError",
    "ScoreConfig",
    "Scorer",
    "Tokenizer",
    "chunk_spans",
    "chunk_text",
    "clean_text",
    "clear_cleaners",
    "clear_score_rules",
    "clear_scorers",
    "dedupe_chunks",
    "register_cleaner",
    "register_score_rule",
    "register_scorer",
    "score_chunks",
]

from .pipeline import Pipeline
from .text import (
    PreembedError,
    chunk_spans,
    chunk_text,
    clean_text,
    clear_cleaners,
    clear_score_rules,
    clear_scorers,
    dedupe_chunks,
    register_cleaner,
    register_score_rule,
    register_scorer,
    score_chunks,
)
from .types import (
    Chunk,
    ChunkMetadata,
    DedupeResult,
    DocumentError,
    DocumentInfo,
    DuplicateInfo,
    OffsetTokenizer,
    PipelineMetrics,
    PipelineResult,
    PipelineStats,
    ScoreConfig,
    Scorer,
    Tokenizer,
)

try:
    from importlib.metadata import version as _get_version

    __version__ = _get_version("preembed")
except Exception:
    __version__ = "0.0.0"
