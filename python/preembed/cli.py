"""Command-line interface for validating and exporting corpora with preembed."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from collections.abc import Callable
from typing import Any

from . import __version__
from ._config import load_function
from .compare import compare as compare_retrieval
from .compare import load_queries
from .pipeline import KEEP_POLICIES, KeepPolicy, Pipeline, _is_supported_text_file
from .types import Chunk, DuplicateInfo, PipelineResult, ScoreConfig, Tokenizer

EXIT_OK = 0
EXIT_THRESHOLD = 1
EXIT_USAGE = 2

_WORST_CHUNK_COUNT = 5
_PREVIEW_CHARS = 80
_TOP_WARNING_COUNT = 5
_NEAR_DUPLICATE_COUNT = 5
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
            "Pipeline.save_config(); flags given here override it"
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
        "--tokenizer",
        metavar="SPEC",
        default=None,
        help=(
            "measure chunk size and token counts with a real tokenizer, e.g. "
            "tiktoken:cl100k_base (requires `pip install tiktoken`); default: words"
        ),
    )
    parser.add_argument(
        "--keep",
        metavar="POLICY",
        default=None,
        help=(
            "which copy dedupe keeps: first (input order), newest or oldest (file "
            "modification time), or a custom function as FILE.py:FUNCTION or "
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
        help="also write a full report (.json, .md, or .html)",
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
        help="destination .jsonl file",
    )
    export.add_argument(
        "--min-score",
        type=_unit_float,
        metavar="F",
        default=None,
        help="drop chunks scoring below this (default: keep all)",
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

    try:
        base = Pipeline.from_config(args.config) if args.config else Pipeline()
    except (OSError, ValueError, TypeError, ImportError) as exc:
        return _usage_error(f"--config {args.config}: {exc}")
    chunk_size = base.chunk_size if args.chunk_size is None else args.chunk_size
    overlap = base.overlap if args.overlap is None else args.overlap
    if overlap >= chunk_size:
        return _usage_error(
            f"--overlap ({overlap}) must be smaller than --chunk-size ({chunk_size})"
        )

    if args.command != "config":
        source = Path(args.source)
        if not args.source or not source.exists():
            return _usage_error(
                f"source path does not exist: {args.source} "
                "(preembed CLI accepts a file or folder path, not raw text)"
            )
        if not (source.is_file() or source.is_dir()):
            return _usage_error(f"source must be a file or folder: {args.source}")

    try:
        pipeline = _apply_flags(base, args)
    except ValueError as exc:
        return _usage_error(str(exc))
    if args.command == "config":
        return _run_config_dump(args, pipeline)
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
    except (OSError, ValueError) as exc:
        return _usage_error(str(exc))
    finally:
        if handler is not None:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)


def _apply_flags(base: Pipeline, args: argparse.Namespace) -> Pipeline:
    """Return base with every explicitly given pipeline flag applied."""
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
    if args.tokenizer is not None:
        overrides["tokenizer"] = _load_tokenizer(args.tokenizer)
    if args.keep is not None:
        overrides["keep"] = _load_keep(args.keep)
    if args.group is not None:
        overrides["group"] = load_function(args.group, "--group")
    if args.frontmatter is not None:
        overrides["frontmatter"] = args.frontmatter
    if args.score_preset is not None:
        overrides["score_config"] = _SCORE_PRESETS[args.score_preset]()
    if args.workers is not None:
        overrides["max_workers"] = args.workers
    if args.on_error is not None:
        overrides["on_error"] = args.on_error
    # check and export report scores; compare ranks unscored chunks.
    if args.command in ("check", "export"):
        overrides["score"] = True
    elif args.command == "compare":
        overrides["score"] = False
    return replace(base, **overrides)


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
            "--tokenizer tiktoken:... requires `pip install tiktoken`"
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
    result = pipeline.run(str(args.source))
    summary = _summarize(result, min_score=args.min_score)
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
        result.save_report(args.report)
        summary["report"] = args.report

    if args.format == "json":
        print(json.dumps(summary, indent=2))
    else:
        _print_text_summary(summary)
    return EXIT_THRESHOLD if failures else EXIT_OK


def _summarize(result: PipelineResult, *, min_score: float) -> dict[str, Any]:
    stats = result.stats
    chunks = result.scored_chunks
    low_quality = sum(
        1 for chunk in chunks if chunk.score is not None and chunk.score < min_score
    )
    low_quality_ratio = low_quality / len(chunks) if chunks else 0.0
    warning_counts = Counter(w for chunk in chunks for w in chunk.warnings)
    worst = sorted(
        chunks,
        key=lambda c: (
            c.score if c.score is not None else 1.0,
            c.source_document or "",
            c.chunk_index if c.chunk_index is not None else 0,
        ),
    )[:_WORST_CHUNK_COUNT]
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
    flat = " ".join(text.split())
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
    output = Path(args.output)
    if _aliases_input(output, Path(args.source)):
        return _usage_error(
            f"--output {output} would overwrite an input document; "
            "write it outside SOURCE or use a non-document suffix such as .jsonl"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    superseded = 0
    with output.open("w", encoding="utf-8") as handle:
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
            for chunk in batch.scored_chunks:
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
    if superseded:
        print(f"skipped {superseded} superseded documents (--group)", file=sys.stderr)
    print(f"wrote {written} chunks to {output}", file=sys.stderr)
    return EXIT_OK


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


def _aliases_input(output: Path, source: Path) -> bool:
    resolved_output = output.resolve()
    resolved_source = source.resolve()
    if resolved_source.is_file():
        return resolved_output == resolved_source
    return resolved_output.is_relative_to(resolved_source) and _is_supported_text_file(
        resolved_output
    )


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
