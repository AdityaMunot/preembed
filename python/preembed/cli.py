"""Command-line interface for validating and exporting corpora with preembed."""

from __future__ import annotations

import argparse
import contextlib
import heapq
import json
import logging
import math
import os
import re
import stat
import sys
import tempfile
from array import array
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from collections.abc import Callable, Iterator, Mapping
from typing import Any, TextIO

from . import __version__, report
from . import preembed_core as _core
from ._config import load_function, read_config
from .compare import compare as compare_retrieval
from .compare import load_queries
from .text import PreembedError, _token_count, score_chunks
from .web import require_html_extractor
from .pipeline import (
    KEEP_POLICIES,
    KeepPolicy,
    Pipeline,
    _add_metrics,
    _failed_warning,
    _list_documents,
)
from .types import (
    Chunk,
    DocumentError,
    DuplicateInfo,
    PipelineMetrics,
    PipelineResult,
    PipelineStats,
    ScoreConfig,
    Tokenizer,
)

EXIT_OK = 0
EXIT_THRESHOLD = 1
EXIT_USAGE = 2

_WORST_CHUNK_COUNT = 5
_PREVIEW_CHARS = 80
_TOP_WARNING_COUNT = 5
_NEAR_DUPLICATE_COUNT = 5
# Documents per pipeline.stream() batch in `check` without a JSON or Markdown report.
_CHECK_BATCH_SIZE = 100
# Letters, digits and "_" survive normalization for dedupe; chunks with none may repeat.
_WORD_CHARACTER = re.compile(r"\w")
# Python's str.split() also splits on U+001C..U+001F; Rust's split_whitespace() does not.
_NOT_RUST_WHITESPACE = dict.fromkeys(range(0x1C, 0x20), "x")
_SCORE_PRESETS: dict[str, Callable[[], ScoreConfig]] = {
    "default": ScoreConfig.default,
    "code": ScoreConfig.code,
    "legal": ScoreConfig.legal,
    "medical": ScoreConfig.medical,
}


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}")
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {number}")
    return number


def _threshold(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}")
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {value}")
    return number


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}")
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {number}")
    return number


def _unit_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}")
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {number}")
    return number


def _add_pipeline_args(parser: argparse.ArgumentParser, source: bool = True) -> None:
    # Pipeline flags default to None so --config values apply unless a flag is given.
    if source:
        parser.add_argument(
            "source", metavar="SOURCE", help="path to a file or folder to process"
        )
    parser.add_argument(
        "--config",
        metavar="FILE",
        default=None,
        help=(
            "load pipeline settings from a .json, .yaml (needs PyYAML), or .toml "
            "(Python 3.11+) file saved by `preembed config dump` or "
            "Pipeline.save_config(); flags given here override it. FILE.py "
            "functions in it are found relative to the config file"
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=_positive_int,
        metavar="N",
        default=None,
        help="maximum words per chunk (default: 512)",
    )
    parser.add_argument(
        "--overlap",
        type=_non_negative_int,
        metavar="N",
        default=None,
        help="words of overlap between chunks; must be < chunk size (default: 64)",
    )
    parser.add_argument(
        "--chunk-mode",
        choices=("word", "semantic"),
        default=None,
        help=(
            "word packs words up to the chunk size; semantic splits paragraphs, then "
            "sentences, then words only as needed (default: word)"
        ),
    )
    parser.add_argument("--no-clean", action="store_true", help="skip text cleaning")
    parser.add_argument(
        "--no-dedupe", action="store_true", help="skip duplicate removal"
    )
    parser.add_argument(
        "--near-threshold",
        type=_threshold,
        metavar="FLOAT",
        default=None,
        help=(
            "word-shingle similarity in (0, 1] at which a chunk counts as a "
            "near-duplicate (default: 0.9)"
        ),
    )
    parser.add_argument(
        "--no-near-dupes",
        action="store_const",
        const=True,
        default=None,
        help=(
            "remove only exact and normalized duplicates; uses much less dedupe memory"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        metavar="SPEC",
        default=None,
        help=(
            "measure chunk size and token counts with a real tokenizer, e.g. "
            'tiktoken:cl100k_base (requires `pip install "preembed[tiktoken]"`); default: words'
        ),
    )
    parser.add_argument(
        "--keep",
        metavar="POLICY",
        default=None,
        help=(
            "which copy dedupe keeps: first (input order), newest or oldest "
            "(frontmatter date: updated, lastmod, last_modified, or date; otherwise "
            "file modification time), or a custom function as FILE.py:FUNCTION or "
            "MODULE:FUNCTION that takes a preembed.DocumentInfo and returns a "
            "sort key, highest kept; FILE.py is executed (default: first)"
        ),
    )
    parser.add_argument(
        "--frontmatter",
        choices=("text", "strip", "keep"),
        default=None,
        help=(
            "leading YAML/TOML frontmatter: keep only its title, description, and "
            "summary as text, strip it, or keep it as is (default: text)"
        ),
    )
    parser.add_argument(
        "--html-extractor",
        choices=("trafilatura", "resiliparse"),
        default=None,
        help=(
            "keep only the main content of .html/.htm/.xhtml files before cleaning "
            '(experimental; requires `pip install "preembed[trafilatura]"` or '
            '"preembed[resiliparse]"); default: clean the whole page'
        ),
    )
    parser.add_argument(
        "--group",
        metavar="FUNCTION",
        default=None,
        help=(
            "FILE.py:FUNCTION or MODULE:FUNCTION mapping a preembed.DocumentInfo "
            "to a key; files sharing a key are versions of one document and only "
            "the one --keep prefers is processed. FILE.py is executed: only pass "
            "code you trust"
        ),
    )
    parser.add_argument(
        "--score-preset",
        choices=tuple(_SCORE_PRESETS),
        default=None,
        help="scoring tuned for a content type (default: default)",
    )
    parser.add_argument(
        "--on-error",
        choices=("raise", "skip"),
        default=None,
        help=(
            "what to do when a document cannot be read or processed: stop "
            "(raise) or skip it with a warning (default: raise)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        metavar="N",
        default=None,
        help="read, clean, and chunk N documents in parallel threads (default: 1)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="count",
        default=0,
        help=(
            "log skipped and superseded documents to stderr; repeat (-vv) to also "
            "log each removed duplicate"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for the preembed CLI."""
    parser = argparse.ArgumentParser(
        prog="preembed",
        description="Clean, chunk, dedupe, and score documents before embedding.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    check = subparsers.add_parser(
        "check",
        help="validate corpus quality against thresholds",
        description=(
            "Run the pipeline on SOURCE and report corpus quality. Exits 0 when "
            "all thresholds pass, 1 when any fails, 2 on usage or input errors."
        ),
    )
    _add_pipeline_args(check)
    check.add_argument(
        "--min-score",
        type=_unit_float,
        metavar="F",
        default=0.5,
        help="chunks scoring below this are low quality (default: 0.5)",
    )
    check.add_argument(
        "--max-low-quality-ratio",
        type=_unit_float,
        metavar="F",
        default=0.25,
        help="fail if the low-quality chunk ratio exceeds this (default: 0.25)",
    )
    check.add_argument(
        "--max-duplicate-ratio",
        type=_unit_float,
        metavar="F",
        default=None,
        help="fail if the duplicate ratio exceeds this (default: unset)",
    )
    check.add_argument(
        "--report",
        metavar="PATH",
        default=None,
        help=(
            "also write a full report (.json, .md, or .html); not inside SOURCE, "
            "where later runs would read it"
        ),
    )
    check.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="summary output format (default: text)",
    )

    export = subparsers.add_parser(
        "export",
        help="write processed chunks to JSONL",
        description="Stream SOURCE through the pipeline and write chunks as JSONL.",
    )
    _add_pipeline_args(export)
    export.add_argument(
        "--output",
        "-o",
        metavar="PATH",
        required=True,
        help="destination .jsonl file, or - for stdout",
    )
    export.add_argument(
        "--min-score",
        type=_unit_float,
        metavar="F",
        default=None,
        help=(
            "drop chunks scoring below this; turns scoring on even if --config "
            "sets score: false (default: keep all)"
        ),
    )

    compare = subparsers.add_parser(
        "compare",
        help="compare BM25 retrieval on naive chunks vs preembed chunks",
        description=(
            "Retrieve the top-k chunks for each query with BM25, once over naive "
            "fixed-size chunks of the raw files (no cleaning or dedupe) and once "
            "over the configured pipeline's chunks, and report both side by side."
        ),
    )
    _add_pipeline_args(compare)
    compare.add_argument(
        "--queries",
        metavar="PATH",
        required=True,
        help=(
            'JSONL file, one {"query": "...", "relevant": ["..."]} per line; a '
            "result is relevant when an entry is its source path (or ends it, e.g. "
            "agents.md for v2/agents.md) or occurs in its text (case-insensitive). "
            "Omit relevant for redundancy-only queries"
        ),
    )
    compare.add_argument(
        "--top-k",
        type=_positive_int,
        metavar="K",
        default=5,
        help="results retrieved per query (default: 5)",
    )
    compare.add_argument("--json", action="store_true", help="print JSON")

    config = subparsers.add_parser(
        "config",
        help="save pipeline settings to a config file",
        description="Work with pipeline config files.",
    )
    config_commands = config.add_subparsers(dest="config_command", metavar="ACTION")
    config_commands.required = True
    dump = config_commands.add_parser(
        "dump",
        help="write the pipeline settings these flags select",
        description=(
            "Write the pipeline settings selected by the flags (and --config) to a "
            "file for --config or Pipeline.from_config(). Custom keep/group "
            "functions and tokenizers cannot be saved."
        ),
    )
    _add_pipeline_args(dump, source=False)
    dump.add_argument(
        "--output",
        "-o",
        metavar="PATH",
        default=None,
        help="destination .json or .yaml file (default: print JSON to stdout)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the preembed CLI and return a process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    settings: dict[str, Any] = {}
    if args.config:
        try:
            settings = read_config(Path(args.config))
        except (OSError, ValueError, ImportError) as exc:
            return _usage_error(f"--config {args.config}: {exc}")
    # Flags replace config values before anything is validated or imported, so a
    # setting a flag supersedes cannot fail the run.
    try:
        overrides = _flag_settings(args)
    except ValueError as exc:
        return _usage_error(str(exc))
    settings.update(overrides)
    defaults = Pipeline()
    chunk_size = settings.get("chunk_size", defaults.chunk_size)
    overlap = settings.get("overlap", defaults.overlap)
    if (
        type(chunk_size) is int
        and type(overlap) is int
        and 0 <= overlap
        and 0 < chunk_size <= overlap
    ):
        return _usage_error(
            f"--overlap ({overlap}) must be smaller than --chunk-size ({chunk_size})"
        )
    try:
        pipeline = Pipeline.from_config(settings)
    except (ValueError, TypeError) as exc:
        prefix = f"--config {args.config}: " if args.config and not overrides else ""
        return _usage_error(f"{prefix}{exc}")

    if args.command != "config":
        source = Path(args.source)
        if not args.source or not source.exists():
            return _usage_error(
                f"source path does not exist: {args.source} "
                "(preembed CLI accepts a file or folder path, not raw text)"
            )
        if not (source.is_file() or source.is_dir()):
            return _usage_error(f"source must be a file or folder: {args.source}")

    if args.command == "config":
        return _run_config_dump(args, pipeline)
    if pipeline.html_extractor is not None:
        try:
            require_html_extractor(pipeline.html_extractor)
        except ImportError as exc:
            return _usage_error(str(exc))
    # check always scores (its low-quality threshold needs scores); export follows
    # the config unless --min-score needs scores; compare ranks unscored chunks.
    if args.command == "check" or (
        args.command == "export" and args.min_score is not None
    ):
        pipeline = replace(pipeline, score=True)
    elif args.command == "compare":
        pipeline = replace(pipeline, score=False)
    if pipeline.on_error == "skip":
        # Collect only so the summary can report skipped documents; config stays "skip".
        pipeline = replace(pipeline, on_error="collect")
    logger = logging.getLogger("preembed")
    handler: logging.Handler | None = None
    previous_level = logger.level
    if args.verbose:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("preembed: %(levelname)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO if args.verbose == 1 else logging.DEBUG)
    try:
        if args.command == "check":
            return _run_check(args, pipeline)
        if args.command == "compare":
            return _run_compare(args, pipeline)
        return _run_export(args, pipeline)
    except (OSError, ValueError, PreembedError) as exc:
        return _usage_error(str(exc))
    finally:
        if handler is not None:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)


def _flag_settings(args: argparse.Namespace) -> dict[str, Any]:
    """The pipeline settings of every explicitly given pipeline flag."""
    overrides: dict[str, Any] = {}
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    if args.overlap is not None:
        overrides["overlap"] = args.overlap
    if args.chunk_mode is not None:
        overrides["chunk_mode"] = args.chunk_mode
    if args.no_clean:
        overrides["clean"] = False
    if args.no_dedupe:
        overrides["dedupe"] = False
    if args.near_threshold is not None:
        overrides["near_duplicate_threshold"] = args.near_threshold
    if args.no_near_dupes:
        overrides["near_duplicates"] = False
    if args.tokenizer is not None:
        overrides["tokenizer"] = _load_tokenizer(args.tokenizer)
    if args.keep is not None:
        overrides["keep"] = _load_keep(args.keep)
    if args.group is not None:
        overrides["group"] = load_function(args.group, "--group")
    if args.frontmatter is not None:
        overrides["frontmatter"] = args.frontmatter
    if args.html_extractor is not None:
        overrides["html_extractor"] = args.html_extractor
    if args.score_preset is not None:
        overrides["score_config"] = _SCORE_PRESETS[args.score_preset]()
    if args.workers is not None:
        overrides["max_workers"] = args.workers
    if args.on_error is not None:
        overrides["on_error"] = args.on_error
    return overrides


def _run_config_dump(args: argparse.Namespace, pipeline: Pipeline) -> int:
    try:
        if args.output is None:
            print(json.dumps(pipeline.to_config(), indent=2))
        else:
            pipeline.save_config(args.output)
    except (OSError, ValueError, ImportError) as exc:
        return _usage_error(str(exc))
    return EXIT_OK


def _load_tokenizer(spec: str | None) -> Tokenizer | None:
    if spec is None:
        return None
    backend, _, name = spec.partition(":")
    if backend != "tiktoken" or not name:
        raise ValueError(
            f"unsupported --tokenizer {spec!r}; expected tiktoken:<encoding>"
        )
    try:
        import tiktoken
    except ImportError as exc:
        raise ValueError(
            '--tokenizer tiktoken:... requires `pip install "preembed[tiktoken]"`'
        ) from exc
    try:
        encoding = tiktoken.get_encoding(name)
    except Exception as exc:
        raise ValueError(f"cannot load tiktoken encoding {name!r}: {exc}") from exc
    # encode_ordinary treats special-token text such as "<|endoftext|>" as plain text.
    encode: Tokenizer = encoding.encode_ordinary
    return encode


def _load_keep(spec: str) -> KeepPolicy:
    if spec in KEEP_POLICIES:
        return spec
    return load_function(spec, "--keep", f"{', '.join(KEEP_POLICIES)}, ")


def _usage_error(message: str) -> int:
    print(f"preembed: error: {message}", file=sys.stderr)
    return EXIT_USAGE


def _run_check(args: argparse.Namespace, pipeline: Pipeline) -> int:
    if args.report:
        conflict = _output_conflict(
            "--report", Path(args.report), Path(args.source), pipeline, args.config
        )
        if conflict:
            return _usage_error(conflict)
        # Fail before processing, not after, if the report cannot be written there.
        folder = Path(args.report).parent
        folder.mkdir(parents=True, exist_ok=True)
        if not os.access(folder, os.W_OK):
            return _usage_error(f"--report {args.report}: cannot write to {folder}")
    html = bool(args.report) and _is_html_report(args.report)
    result: PipelineResult | None = None
    if args.report and not html:
        # JSON and Markdown reports list every chunk, so the whole result is needed.
        result = pipeline.run(str(args.source))
        summary = _summarize(result, min_score=args.min_score)
    else:
        summary = _stream_summary(
            pipeline,
            str(args.source),
            min_score=args.min_score,
            html_report=args.report if html else None,
        )
    summary["source"] = str(args.source)
    summary["keep"] = (
        pipeline.keep if isinstance(pipeline.keep, str) else (args.keep or "custom")
    )
    failures = _threshold_failures(
        summary,
        max_low_quality_ratio=args.max_low_quality_ratio,
        max_duplicate_ratio=args.max_duplicate_ratio,
    )
    summary["thresholds"] = {
        "min_score": args.min_score,
        "max_low_quality_ratio": args.max_low_quality_ratio,
        "max_duplicate_ratio": args.max_duplicate_ratio,
    }
    summary["passed"] = not failures
    summary["failures"] = failures

    if args.report:
        if result is not None:
            result.save_report(args.report)
        summary["report"] = args.report

    if args.format == "json":
        print(json.dumps(summary, indent=2))
    else:
        _print_text_summary(summary)
    return EXIT_THRESHOLD if failures else EXIT_OK


def _is_html_report(path: str) -> bool:
    return report._FORMAT_HANDLERS.get(Path(path).suffix.lower()) is report._save_html


def _summarize(result: PipelineResult, *, min_score: float) -> dict[str, Any]:
    stats = result.stats
    chunks = result.scored_chunks
    low_quality = sum(
        1 for chunk in chunks if chunk.score is not None and chunk.score < min_score
    )
    low_quality_ratio = low_quality / len(chunks) if chunks else 0.0
    warning_counts = Counter(w for chunk in chunks for w in chunk.warnings)
    worst = sorted(chunks, key=_worst_key)[:_WORST_CHUNK_COUNT]
    return {
        "source": None,
        "documents": stats.total_documents,
        "chunks": stats.total_chunks,
        "average_chunk_size": stats.average_chunk_size,
        "duplicate_ratio": stats.duplicate_ratio,
        "low_quality_count": low_quality,
        "low_quality_ratio": low_quality_ratio,
        "warning_counts": dict(warning_counts.most_common(_TOP_WARNING_COUNT)),
        "pipeline_warnings": list(result.warnings),
        "superseded_documents": len(result.superseded),
        "superseded_examples": [
            {"skipped": old, "kept": new}
            for old, new in sorted(result.superseded.items())[:_NEAR_DUPLICATE_COUNT]
        ],
        "duplicates": dict(Counter(d.kind for d in result.duplicates)),
        # Most different first: these copies disagree and are worth a look.
        "near_duplicates": [
            _duplicate_summary(d)
            for d in sorted(
                (d for d in result.duplicates if d.kind == "near_duplicate"),
                key=lambda d: (d.similarity, d.removed.source_document),
            )[:_NEAR_DUPLICATE_COUNT]
        ],
        "worst_chunks": [_chunk_summary(chunk) for chunk in worst],
        "metrics": asdict(result.metrics),
    }


def _stream_summary(
    pipeline: Pipeline,
    source: str,
    *,
    min_score: float,
    html_report: str | None = None,
) -> dict[str, Any]:
    """_summarize(pipeline.run(source)), from batches with bounded memory.

    Totals add up across batches; the listed examples are kept in small heaps; and
    whatever depends on document order (warning ties, failures) follows input
    order, which with a keep policy is not the order stream() processes documents.
    A batch flags duplicate_likelihood only on chunks that repeat an earlier one, so
    an earlier chunk that a later batch repeats is rescored as run() scores it.
    With ``html_report``, also writes the HTML report of run() there.
    """
    metrics = PipelineMetrics()
    warnings: list[str] = []
    failures: list[DocumentError] = []
    superseded: dict[str, str] = {}
    kinds: Counter[str] = Counter()
    duplicate_count = 0
    near: list[DuplicateInfo] = []
    worst: list[Chunk] = []
    chunk_count = words = low_quality = 0
    sizes: Counter[int] = Counter()
    warning_counts: Counter[str] = Counter()
    # Where each chunk warning first occurs in input order (document, chunk, position
    # in the chunk's warnings): equal counts rank by it, as Counter order does in run().
    first_seen: dict[str, tuple[list[str], int, int]] = {}
    html = _HtmlTally() if html_report is not None else None
    # Deduped chunks repeat only when they normalize to empty text (dedupe skips
    # those). Without dedupe any chunk can: this index (no near duplicates) gives each
    # chunk's first copy an id and matches later copies to it.
    repeats = None if pipeline.dedupe else _core.DedupeIndex(1.0, False, True, False)
    ids = 0
    # Index id of an unflagged first copy -> (it, as run() scores it once repeated).
    pending: dict[int, tuple[Chunk, Chunk]] = {}
    # The first chunk that normalizes to empty text while it is unflagged, and whether
    # such chunks are settled: none can be unflagged any more.
    wordless: Chunk | None = None
    wordless_settled = False
    shared_warnings: dict[tuple[str, ...], list[str]] = {}

    def count(chunk: Chunk, sign: int) -> None:
        nonlocal low_quality
        if chunk.score is not None and chunk.score < min_score:
            low_quality += sign
        if html is not None:
            html.count(chunk, sign)
        for index, warning in enumerate(chunk.warnings):
            warning_counts[warning] += sign
            position = (
                _input_order(chunk.source_document),
                chunk.chunk_index or 0,
                index,
            )
            if warning not in first_seen or position < first_seen[warning]:
                first_seen[warning] = position

    def rescore(old: Chunk, new: Chunk) -> None:
        nonlocal worst
        count(old, -1)
        # Rescoring can insert a warning before others, so the chunk's warnings take
        # their new positions instead of keeping the old ones.
        here = (_input_order(old.source_document), old.chunk_index or 0)
        for warning in new.warnings:
            seen = first_seen.get(warning)
            if seen is not None and seen[:2] == here:
                del first_seen[warning]
        count(new, 1)
        if html is not None:
            html.rescore(new)
        worst = heapq.nsmallest(
            _WORST_CHUNK_COUNT,
            [c for c in worst if not _same_chunk(c, old)] + [new],
            key=_worst_key,
        )

    def light(chunk: Chunk, scored: Chunk, preview: str) -> Chunk:
        # The preview stands in for the text, which the summary no longer needs.
        warnings = tuple(scored.warnings)
        return Chunk(
            preview,
            tokens=chunk.tokens,
            score=scored.score,
            warnings=shared_warnings.setdefault(warnings, list(warnings)),
            source_document=chunk.source_document,
            chunk_index=chunk.chunk_index,
        )

    # Whole-stream totals, for a stream that yields nothing (no documents, or only
    # documents without chunks).
    totals = PipelineMetrics()
    streamed = False
    for batch in pipeline._totaled_stream(source, _CHECK_BATCH_SIZE, None, totals):
        streamed = True
        _add_metrics(metrics, batch.metrics)
        warnings.extend(
            w
            for w in batch.warnings
            if w != "all_chunks_duplicate"
            and not w.startswith("skipped_failed_documents:")
        )
        failures.extend(batch.errors)
        superseded.update(batch.superseded)
        kinds.update(d.kind for d in batch.duplicates)
        duplicate_count += len(batch.duplicates)
        near = heapq.nsmallest(
            _NEAR_DUPLICATE_COUNT,
            near + [d for d in batch.duplicates if d.kind == "near_duplicate"],
            key=lambda d: (d.similarity, d.removed.source_document),
        )
        chunks = batch.scored_chunks
        worst = heapq.nsmallest(_WORST_CHUNK_COUNT, worst + chunks, key=_worst_key)
        # The scorer's str.split() word counts, which the batch averages exactly.
        words += round(batch.stats.average_chunk_size * batch.stats.total_chunks)
        if html is not None:
            html.remove(batch.duplicates)
        matches = None if repeats is None else repeats.add([c.text for c in chunks])
        first_copies: list[tuple[int, Chunk]] = []
        for position, chunk in enumerate(chunks):
            chunk_count += 1
            sizes[len(chunk.text)] += 1
            if html is not None:
                html.add(chunk)
            count(chunk, 1)
            flagged = "duplicate_likelihood" in chunk.warnings
            match = None if matches is None else matches[position]
            if match is not None:
                earlier = pending.pop(match[0], None)
                if earlier is not None:
                    rescore(*earlier)
                continue
            empty = (
                not wordless_settled
                and not _WORD_CHARACTER.search(chunk.text)
                and (
                    (flagged and repeats is None)
                    or _normalizes_to_empty(pipeline, chunk.text)
                )
            )
            if empty:
                if wordless is not None:
                    # A later batch repeats it: score it as run() does.
                    fixed = score_chunks(
                        [wordless.text, wordless.text],
                        tokenizer=pipeline.tokenizer,
                        config=pipeline.score_config,
                    )[0]
                    rescore(wordless, light(wordless, fixed, wordless.text))
                    wordless, wordless_settled = None, True
                elif flagged:
                    wordless_settled = True
                else:
                    wordless = chunk
            elif matches is not None and not flagged:
                first_copies.append((ids, chunk))
            if matches is not None:
                ids += 1
        if first_copies:
            # How run() scores each first copy if a later batch repeats it.
            texts = [chunk.text for _, chunk in first_copies]
            repeated = score_chunks(
                texts + texts,
                tokenizer=pipeline.tokenizer,
                config=pipeline.score_config,
            )
            for (chunk_id, chunk), fixed in zip(first_copies, repeated):
                preview = _preview(chunk.text)
                pending[chunk_id] = (
                    light(chunk, chunk, preview),
                    light(chunk, fixed, preview),
                )
    if not streamed:
        metrics = totals
    failures.sort(key=lambda failure: _input_order(failure.name))
    if failures:
        warnings.append(_failed_warning(failures))
    if not chunk_count:
        warnings.append("no_chunks_created")

    produced = chunk_count + duplicate_count
    metrics.output_chunks = chunk_count
    metrics.dedupe_removal_rate = duplicate_count / produced if produced else 0.0
    if chunk_count:
        metrics.chunk_chars_min = min(sizes)
        metrics.chunk_chars_max = max(sizes)
        metrics.chunk_chars_mean = (
            sum(size * count for size, count in sizes.items()) / chunk_count
        )
        metrics.chunk_chars_p50 = _nearest_rank(sizes, 0.50, chunk_count)
        metrics.chunk_chars_p95 = _nearest_rank(sizes, 0.95, chunk_count)
    top_warnings = sorted(
        (w for w in warning_counts if warning_counts[w] > 0),
        key=lambda w: (-warning_counts[w], first_seen[w]),
    )[:_TOP_WARNING_COUNT]
    documents = metrics.input_documents - len(superseded) - len(failures)
    average_chunk_size = words / chunk_count if chunk_count else 0.0
    duplicate_ratio = duplicate_count / produced if produced else 0.0
    if html is not None and html_report is not None:
        html.write(
            html_report,
            stats=PipelineStats(
                total_documents=documents,
                total_chunks=chunk_count,
                average_chunk_size=average_chunk_size,
                duplicate_ratio=duplicate_ratio,
                low_quality_chunk_count=html.low_quality,
            ),
            metrics=metrics,
            warnings=warnings,
            chunk_warnings={w for w in warning_counts if warning_counts[w] > 0},
            duplicates=kinds,
            superseded=len(superseded),
        )
    return {
        "source": None,
        "documents": documents,
        "chunks": chunk_count,
        "average_chunk_size": average_chunk_size,
        "duplicate_ratio": duplicate_ratio,
        "low_quality_count": low_quality,
        "low_quality_ratio": low_quality / chunk_count if chunk_count else 0.0,
        "warning_counts": {w: warning_counts[w] for w in top_warnings},
        "pipeline_warnings": warnings,
        "superseded_documents": len(superseded),
        "superseded_examples": [
            {"skipped": old, "kept": new}
            for old, new in sorted(superseded.items())[:_NEAR_DUPLICATE_COUNT]
        ],
        "duplicates": dict(kinds),
        "near_duplicates": [_duplicate_summary(d) for d in near],
        "worst_chunks": [_chunk_summary(chunk) for chunk in worst],
        "metrics": asdict(metrics),
    }


@dataclass(slots=True)
class _DocumentScores:
    kept: int = 0
    warnings: int = 0
    # Scores in chunk order, by chunk index, so a rescored chunk keeps its place.
    indexes: array[int] = field(default_factory=lambda: array("q"))
    scores: array[float] = field(default_factory=lambda: array("d"))


class _HtmlTally:
    """What the HTML report of run() shows, gathered from streamed batches."""

    def __init__(self) -> None:
        self.score_bins = [0] * report._SCORE_BINS
        self.sizes: Counter[int] = Counter()
        self.low_quality = 0
        self.documents: dict[str, _DocumentScores] = {}
        self.removed: Counter[str] = Counter()
        # The first chunks in run() order, by (document, chunk index), and the order
        # key past which no chunk is shown, once enough earlier ones are kept.
        self.details: dict[tuple[str | None, int | None], tuple[Any, Chunk]] = {}
        self.cutoff: tuple[list[str], int] | None = None

    def _row(self, name: str | None) -> _DocumentScores:
        key = name or "(unknown)"
        row = self.documents.get(key)
        if row is None:
            row = self.documents[key] = _DocumentScores()
        return row

    def count(self, chunk: Chunk, sign: int) -> None:
        if chunk.score is not None:
            self.score_bins[report._score_bin(chunk.score)] += sign
            if chunk.score < report._LOW_QUALITY_THRESHOLD:
                self.low_quality += sign
        size = chunk.tokens if chunk.tokens is not None else len(chunk.text.split())
        self.sizes[size] += sign
        self._row(chunk.source_document).warnings += sign * len(chunk.warnings)

    def add(self, chunk: Chunk) -> None:
        row = self._row(chunk.source_document)
        row.kept += 1
        if chunk.score is not None:
            row.indexes.append(chunk.chunk_index or 0)
            row.scores.append(chunk.score)
        key = (_input_order(chunk.source_document), chunk.chunk_index or 0)
        if self.cutoff is not None and key > self.cutoff:
            return
        self.details[(chunk.source_document, chunk.chunk_index)] = (key, chunk)
        limit = report._MAX_DETAIL_CHUNKS
        if len(self.details) >= 2 * limit > 0:
            kept = sorted(self.details.items(), key=lambda item: item[1][0])[:limit]
            self.details = dict(kept)
            self.cutoff = kept[-1][1][0]

    def remove(self, duplicates: list[DuplicateInfo]) -> None:
        self.removed.update(
            d.removed.source_document or "(unknown)" for d in duplicates
        )

    def rescore(self, chunk: Chunk) -> None:
        row = self._row(chunk.source_document)
        if chunk.score is not None:
            row.scores[bisect_left(row.indexes, chunk.chunk_index or 0)] = chunk.score
        detail = self.details.get((chunk.source_document, chunk.chunk_index))
        if detail is not None:
            key, shown = detail
            self.details[(chunk.source_document, chunk.chunk_index)] = (
                key,
                replace(shown, score=chunk.score, warnings=list(chunk.warnings)),
            )

    def write(
        self,
        path: str,
        *,
        stats: PipelineStats,
        metrics: PipelineMetrics,
        warnings: list[str],
        chunk_warnings: set[str],
        duplicates: Counter[str],
        superseded: int,
    ) -> None:
        rows = {
            name: report._DocumentRow(kept=row.kept, warnings=row.warnings)
            for name, row in self.documents.items()
        }
        for name, row in self.documents.items():
            for score in row.scores:
                rows[name].add_score(score)
        for name, removed in self.removed.items():
            rows.setdefault(name, report._DocumentRow()).removed = removed
        shown = sorted(self.details.values(), key=lambda item: item[0])
        html = report._html_report(
            stats=stats,
            metrics=metrics,
            warnings=warnings,
            recommendations=report._recommendations_for(stats, chunk_warnings),
            score_bins=self.score_bins,
            sizes=+self.sizes,
            duplicates=duplicates,
            superseded=superseded,
            documents=rows,
            details=(asdict(chunk) for _, chunk in shown[: report._MAX_DETAIL_CHUNKS]),
            total=stats.total_chunks,
        )
        Path(path).write_text(html, encoding="utf-8")


def _normalizes_to_empty(pipeline: Pipeline, text: str) -> bool:
    # "---" normalizes to empty text, so the two count as repeats only if text does.
    scored = score_chunks(
        [text, "---"], tokenizer=pipeline.tokenizer, config=pipeline.score_config
    )
    return "duplicate_likelihood" in scored[0].warnings


def _same_chunk(a: Chunk, b: Chunk) -> bool:
    return (a.source_document, a.chunk_index) == (b.source_document, b.chunk_index)


def _worst_key(chunk: Chunk) -> tuple[float, str, int]:
    return (
        chunk.score if chunk.score is not None else 1.0,
        chunk.source_document or "",
        chunk.chunk_index if chunk.chunk_index is not None else 0,
    )


def _input_order(name: str | None) -> list[str]:
    # Folder documents are listed in path order, compared component by component.
    return os.path.normcase(name or "").split(os.sep)


def _nearest_rank(sizes: Counter[int], fraction: float, total: int) -> int:
    rank = math.ceil(fraction * total)
    seen = 0
    for size in sorted(sizes):
        seen += sizes[size]
        if seen >= rank:
            return size
    raise AssertionError("rank beyond total")


def _duplicate_summary(duplicate: DuplicateInfo) -> dict[str, Any]:
    return {
        "similarity": round(duplicate.similarity, 4),
        "kept": f"{duplicate.kept.source_document}#{duplicate.kept.chunk_index}",
        "removed": (
            f"{duplicate.removed.source_document}#{duplicate.removed.chunk_index}"
        ),
    }


def _chunk_summary(chunk: Chunk) -> dict[str, Any]:
    return {
        "source_document": chunk.source_document,
        "chunk_index": chunk.chunk_index,
        "score": None if chunk.score is None else round(chunk.score, 4),
        "warnings": list(chunk.warnings),
        "preview": _preview(chunk.text),
    }


def _preview(text: str) -> str:
    # Flattening a prefix of the text gives a prefix of the flattened text, so only
    # enough of the start to fill the preview is flattened.
    head = text[: 4 * _PREVIEW_CHARS]
    flat = " ".join(head.split())
    while len(flat) <= _PREVIEW_CHARS and len(head) < len(text):
        head = text[: 2 * len(head)]
        flat = " ".join(head.split())
    if len(flat) <= _PREVIEW_CHARS:
        return flat
    return flat[: _PREVIEW_CHARS - 3].rstrip() + "..."


def _threshold_failures(
    summary: dict[str, Any],
    *,
    max_low_quality_ratio: float,
    max_duplicate_ratio: float | None,
) -> list[str]:
    if summary["chunks"] == 0:
        return ["no chunks produced"]
    failures: list[str] = []
    if summary["low_quality_ratio"] > max_low_quality_ratio:
        failures.append(
            f"low-quality ratio {summary['low_quality_ratio']:.2%} exceeds "
            f"--max-low-quality-ratio {max_low_quality_ratio:.2%}"
        )
    if (
        max_duplicate_ratio is not None
        and summary["duplicate_ratio"] > max_duplicate_ratio
    ):
        failures.append(
            f"duplicate ratio {summary['duplicate_ratio']:.2%} exceeds "
            f"--max-duplicate-ratio {max_duplicate_ratio:.2%}"
        )
    return failures


def _print_text_summary(summary: dict[str, Any]) -> None:
    lines = [
        f"documents:          {summary['documents']}",
        f"chunks:             {summary['chunks']}",
        f"avg chunk size:     {summary['average_chunk_size']:.1f} words",
        f"duplicate ratio:    {summary['duplicate_ratio']:.2%}",
        (
            f"low quality:        {summary['low_quality_count']} "
            f"({summary['low_quality_ratio']:.2%}, score < "
            f"{summary['thresholds']['min_score']})"
        ),
    ]
    if summary["warning_counts"]:
        top = ", ".join(f"{k}={v}" for k, v in summary["warning_counts"].items())
        lines.append(f"top warnings:       {top}")
    if summary["superseded_documents"]:
        lines.append(
            f"superseded docs:    {summary['superseded_documents']} other versions "
            "skipped (--group)"
        )
    if summary["duplicates"]:
        kinds = summary["duplicates"]
        lines.append(
            f"duplicates removed: {kinds.get('exact', 0)} exact, "
            f"{kinds.get('normalized', 0)} formatting-only, "
            f"{kinds.get('near_duplicate', 0)} near (content differs)"
        )
    metrics = summary["metrics"]
    if metrics["output_chunks"]:
        lines.append(
            f"chunk chars:        min {metrics['chunk_chars_min']}, "
            f"p50 {metrics['chunk_chars_p50']}, p95 {metrics['chunk_chars_p95']}, "
            f"max {metrics['chunk_chars_max']}"
        )
    stages = ("load", "clean", "chunk", "dedupe", "score")
    lines.append(
        f"time:               {metrics['wall_seconds']:.2f}s elapsed (stages: "
        + ", ".join(f"{s} {metrics[f'{s}_seconds']:.2f}s" for s in stages)
        + ")"
    )
    for warning in summary["pipeline_warnings"]:
        lines.append(f"pipeline warning:   {warning}")
    if summary["near_duplicates"]:
        lines.append("")
        lines.append(
            f"near duplicates, most different first (--keep {summary['keep']}):"
        )
        for pair in summary["near_duplicates"]:
            lines.append(
                f"  {pair['similarity']:.2f}  kept {pair['kept']}"
                f"  removed {pair['removed']}"
            )
    if summary["worst_chunks"]:
        lines.append("")
        lines.append("worst chunks:")
        for chunk in summary["worst_chunks"]:
            score = "n/a" if chunk["score"] is None else f"{chunk['score']:.2f}"
            warnings = ",".join(chunk["warnings"]) or "-"
            lines.append(
                f"  {score}  {chunk['source_document']}#{chunk['chunk_index']}"
                f"  [{warnings}]"
            )
            lines.append(f"        {chunk['preview']}")
    if summary.get("report"):
        lines.append("")
        lines.append(f"report written to {summary['report']}")
    lines.append("")
    if summary["failures"]:
        lines.append("FAIL")
        lines.extend(f"  - {failure}" for failure in summary["failures"])
    else:
        lines.append("PASS")
    print("\n".join(lines))


def _run_compare(args: argparse.Namespace, pipeline: Pipeline) -> int:
    queries = load_queries(args.queries)
    result = compare_retrieval(str(args.source), queries, pipeline, args.top_k)
    labeled = sum(1 for query in queries if query.relevant)
    errors = [
        {"side": side, **asdict(error)}
        for side, side_errors in (
            ("baseline", result.baseline_errors),
            ("preembed", result.preembed_errors),
        )
        for error in side_errors
    ]
    if args.json:
        summary = {
            "source": str(args.source),
            "top_k": args.top_k,
            "queries": len(queries),
            "labeled_queries": labeled,
            "baseline": asdict(result.baseline),
            "preembed": asdict(result.preembed),
            "warnings": result.warnings,
            "errors": errors,
        }
        print(json.dumps(summary, indent=2))
        return EXIT_OK

    for warning in result.warnings:
        print(f"preembed: warning: {warning}", file=sys.stderr)
    for error in errors:
        print(
            f"preembed: warning: {error['side']} skipped {error['name']}: "
            f"{error['error_type']}: {error['message']}",
            file=sys.stderr,
        )
    k = args.top_k
    base, ours = result.baseline, result.preembed

    def ratio(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    rows = [
        ("chunks", f"{base.chunks:,}", f"{ours.chunks:,}"),
        (f"hit@{k}", ratio(base.hit_at_k), ratio(ours.hit_at_k)),
        (f"MRR@{k}", number(base.mrr), number(ours.mrr)),
        (
            f"redundant in top-{k}",
            number(base.redundant_per_query),
            number(ours.redundant_per_query),
        ),
        (
            f"unique sources in top-{k}",
            number(base.unique_sources_per_query),
            number(ours.unique_sources_per_query),
        ),
    ]
    print(
        f"{len(queries)} queries ({labeled} labeled), BM25 top-{k}; baseline = "
        f"fixed --chunk-size windows of raw text, no clean or dedupe\n"
    )
    print(f"{'':<26}{'baseline':>10}{'preembed':>10}")
    for label, before, after in rows:
        print(f"{label:<26}{before:>10}{after:>10}")
    if not labeled:
        print("\nno query lists relevant results: hit@k and MRR are n/a")
    return EXIT_OK


def _run_export(args: argparse.Namespace, pipeline: Pipeline) -> int:
    if args.output == "-":
        written, superseded = _write_chunks(args, pipeline, sys.stdout)
        # A closed pipe may only fail on flush: report it before claiming success.
        sys.stdout.flush()
        destination = "stdout"
    else:
        output = Path(args.output)
        conflict = _output_conflict(
            "--output", output, Path(args.source), pipeline, args.config
        )
        if conflict:
            return _usage_error(conflict)
        output.parent.mkdir(parents=True, exist_ok=True)
        with _replace_when_done(output) as handle:
            written, superseded = _write_chunks(args, pipeline, handle)
        destination = str(output)
    if superseded:
        print(f"skipped {superseded} superseded documents (--group)", file=sys.stderr)
    print(f"wrote {written} chunks to {destination}", file=sys.stderr)
    return EXIT_OK


def _write_chunks(
    args: argparse.Namespace, pipeline: Pipeline, handle: TextIO
) -> tuple[int, int]:
    """Write the chunks as JSONL; return how many, and the superseded documents."""
    written = 0
    superseded = 0
    for batch in pipeline.stream(str(args.source), batch_size=50):
        for warning in batch.warnings:
            print(f"preembed: warning: {warning}", file=sys.stderr)
        for error in batch.errors:
            print(
                f"preembed: warning: skipped {error.name}: "
                f"{error.error_type}: {error.message}",
                file=sys.stderr,
            )
        superseded += len(batch.superseded)
        chunks = batch.scored_chunks if pipeline.score else _unscored(batch, pipeline)
        for chunk in chunks:
            if (
                args.min_score is not None
                and chunk.score is not None
                and chunk.score < args.min_score
            ):
                _log_below_threshold(chunk, args.min_score)
                continue
            handle.write(json.dumps(_chunk_record(chunk), ensure_ascii=False))
            handle.write("\n")
            written += 1
    return written, superseded


def _unscored(batch: PipelineResult, pipeline: Pipeline) -> list[Chunk]:
    """The batch's chunks with their metadata and sizes, but no score or warnings."""
    tokenizer = pipeline.tokenizer
    return [
        Chunk(
            text,
            tokens=_scorer_words(text)
            if tokenizer is None
            else _token_count(text, tokenizer),
            source_document=meta.source_document,
            chunk_index=meta.chunk_index,
            start_offset=meta.start_offset,
            end_offset=meta.end_offset,
            code_language=meta.code_language,
        )
        for text, meta in zip(batch.chunks, batch.chunk_metadata, strict=True)
    ]


def _scorer_words(text: str) -> int:
    """Words as the native scorer counts them: U+001C..U+001F do not separate."""
    return len(text.translate(_NOT_RUST_WHITESPACE).split())


@contextlib.contextmanager
def _replace_when_done(path: Path) -> Iterator[TextIO]:
    """Write to a hidden temporary file beside path, moved over it only on success.

    A failed run leaves an existing file as it was. A symlink keeps pointing at
    its target, which is the file replaced.
    """
    target = Path(os.path.realpath(path))
    try:
        status = os.stat(target)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    else:
        # Replacing a pipe or device would swap it for a regular file.
        if not stat.S_ISREG(status.st_mode):
            raise ValueError(f"--output {path} is not a regular file")
        mode = stat.S_IMODE(status.st_mode)
    # A short fixed prefix, so any valid destination name stays writable.
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=".preembed-", suffix=".tmp")
    try:
        with open(fd, "w", encoding="utf-8") as handle:
            yield handle
        os.chmod(temp, mode)
        os.replace(temp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def _log_below_threshold(chunk: Chunk, min_score: float) -> None:
    logging.getLogger("preembed").debug(
        "dropped %s#%s: score %.3f below --min-score %s",
        chunk.source_document,
        chunk.chunk_index,
        chunk.score,
        min_score,
        extra={
            "event": "chunk_below_threshold",
            "document": chunk.source_document,
            "chunk_index": chunk.chunk_index,
            "score": chunk.score,
            "min_score": min_score,
        },
    )


def _output_conflict(
    option: str,
    output: Path,
    source: Path,
    pipeline: Pipeline,
    config: str | None = None,
) -> str | None:
    """Why writing ``output`` would overwrite an input or be read on later runs."""
    target = output.resolve()
    if config and (target == Path(config).resolve() or _same_file(target, config)):
        return f"{option} {output} is the --config file; write it elsewhere"
    if source.is_file():
        if target == source.resolve() or _same_file(target, source):
            return f"{option} {output} is the input document; write it elsewhere"
        return None
    readers = pipeline._readers()
    root = source.resolve()
    for folder in target.parents:
        if folder == root or _same_file(folder, source):
            inside = target.relative_to(folder).parts
            # Folder runs skip hidden files and folders.
            hidden = any(part.startswith(".") for part in inside)
            if not hidden and target.suffix.lower() in readers:
                return (
                    f"{option} {output} is inside SOURCE and has a suffix preembed "
                    f"reads ({target.suffix or 'none'}), so it would overwrite or "
                    "become an input document; write it outside SOURCE or use a "
                    "suffix such as .jsonl"
                )
            alias = _symlink_to(target, source, readers)
            if alias is not None:
                return (
                    f"{option} {output} is the target of input document {alias}; "
                    "write it elsewhere"
                )
            break
    # An existing output anywhere can be another name (a hardlink) for an input.
    try:
        written = os.stat(target)
    except OSError:
        return None
    for file, name in _list_documents(source, readers)[0]:
        try:
            if os.path.samestat(written, os.stat(file)):
                return f"{option} {output} is the input document {name}; write it elsewhere"
        except OSError:
            continue
    return None


def _symlink_to(target: Path, root: Path, readers: Mapping[str, Any]) -> str | None:
    """A symlink in root that folder runs would read and that points at target.

    Such a link may dangle until the output is written, so the listing, which
    skips dangling links, does not show it.
    """
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            path = os.path.join(folder, name)
            if (
                not name.startswith(".")
                and os.path.islink(path)
                and Path(name).suffix.lower() in readers
                and Path(os.path.realpath(path)) == target
            ):
                return Path(os.path.relpath(path, root)).as_posix()
    return None


def _same_file(a: Path | str, b: Path | str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _chunk_record(chunk: Chunk) -> dict[str, Any]:
    return {
        "text": chunk.text,
        "score": chunk.score,
        "tokens": chunk.tokens,
        "warnings": list(chunk.warnings),
        "source_document": chunk.source_document,
        "chunk_index": chunk.chunk_index,
        "start_offset": chunk.start_offset,
        "end_offset": chunk.end_offset,
        "code_language": chunk.code_language,
    }
