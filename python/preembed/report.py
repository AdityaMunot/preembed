"""Report generation helpers for preembed."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from html import escape
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

_FORMAT_HANDLERS: dict[str, Callable[[Any, str], None]] = {}


def _register(suffixes: set[str]):
    def decorator(fn):
        for s in suffixes:
            _FORMAT_HANDLERS[s] = fn
        return fn

    return decorator


def save_report(result, path: str) -> None:
    suffix = Path(path).suffix.lower() or ".json"
    handler = _FORMAT_HANDLERS.get(suffix)
    if handler is None:
        raise ValueError(
            f"unsupported report format '{suffix}': use .json, .md, or .html"
        )
    handler(result, path)


# --- Shared helpers ---


def _report_header(result) -> dict:
    """Every report field except the chunks, which are streamed."""
    return {
        "stats": asdict(result.stats),
        "metrics": asdict(result.metrics),
        "warnings": result.warnings,
        "recommendations": _recommendations(result),
    }


def _recommendations(result) -> list[str]:
    return _recommendations_for(
        result.stats, {w for c in result.scored_chunks for w in c.warnings}
    )


def _recommendations_for(stats, chunk_warnings: Collection[str]) -> list[str]:
    recs: list[str] = []

    if stats.duplicate_ratio > 0.1:
        recs.append("Review duplicate-heavy sources before embedding.")
    if stats.low_quality_chunk_count:
        recs.append(
            "Inspect low-scoring chunks and tune cleaning or chunk size settings."
        )
    if stats.average_chunk_size < 80 and stats.total_chunks:
        recs.append("Consider increasing chunk_size to reduce very small chunks.")

    if "boilerplate" in chunk_warnings:
        recs.append("Add source-specific boilerplate removal rules.")
    if "too_long" in chunk_warnings:
        recs.append(
            "Reduce chunk_size or improve structural splitting for long chunks."
        )

    return recs


def _chunk_count(result) -> int:
    return len(result.scored_chunks) if result.scored_chunks else len(result.chunks)


def _serialized_chunks(result) -> Iterator[dict]:
    """Each chunk as a report dict, built one at a time."""
    if result.scored_chunks:
        return (asdict(chunk) for chunk in result.scored_chunks)

    metadata_list = list(result.chunk_metadata)
    if metadata_list and len(metadata_list) != len(result.chunks):
        raise RuntimeError(
            f"chunk metadata count ({len(metadata_list)}) does not match chunk count ({len(result.chunks)})"
        )
    return (
        {
            "text": chunk,
            "tokens": len(chunk.split()),
            "score": None,
            "warnings": [],
            "source_document": metadata_list[i].source_document
            if i < len(metadata_list)
            else None,
            "chunk_index": metadata_list[i].chunk_index
            if i < len(metadata_list)
            else None,
            "start_offset": metadata_list[i].start_offset
            if i < len(metadata_list)
            else None,
            "end_offset": metadata_list[i].end_offset
            if i < len(metadata_list)
            else None,
            "code_language": metadata_list[i].code_language
            if i < len(metadata_list)
            else None,
        }
        for i, chunk in enumerate(result.chunks)
    )


def _chunk_fields(
    result,
) -> Iterator[tuple[float | None, int, str | None, Sequence[str]]]:
    """``(score, size, source document, warnings)`` per chunk, for the charts."""
    if result.scored_chunks:
        for chunk in result.scored_chunks:
            size = chunk.tokens if chunk.tokens is not None else len(chunk.text.split())
            yield chunk.score, size, chunk.source_document, chunk.warnings
        return
    metadata = list(result.chunk_metadata)
    if metadata and len(metadata) != len(result.chunks):
        raise RuntimeError(
            f"chunk metadata count ({len(metadata)}) does not match chunk count ({len(result.chunks)})"
        )
    for i, chunk in enumerate(result.chunks):
        source = metadata[i].source_document if i < len(metadata) else None
        yield None, len(chunk.split()), source, ()


def _chunk_summary(chunk: dict) -> str:
    warnings = ", ".join(chunk["warnings"]) if chunk["warnings"] else "none"
    return (
        f"Score: {chunk['score']}  Tokens: {chunk['tokens']}  Warnings: {warnings}  "
        f"Source: {chunk['source_document']}  Index: {chunk['chunk_index']}  "
        f"Offsets: {chunk['start_offset']}..{chunk['end_offset']}"
    )


# --- HTML dashboard helpers ---

_SCORE_BINS = 10
_LOW_QUALITY_THRESHOLD = 0.5
_MAX_DOCUMENT_ROWS = 100
_MAX_DETAIL_CHUNKS = 200
_DUPLICATE_KINDS = ("exact", "normalized", "near_duplicate")


def _bar_chart(
    chart_id: str,
    title: str,
    labels: Sequence[str],
    counts: Sequence[int],
    marker: float | None = None,
) -> str:
    """Render a bar chart as inline SVG; ``marker`` is an x position in bar units."""
    width, height, left, bottom, top = 480, 220, 10, 40, 20
    plot_h = height - bottom - top
    slot = (width - 2 * left) / max(len(counts), 1)
    peak = max(counts, default=0) or 1
    # Screen readers announce the SVG as one image, so its description carries the data.
    description = "; ".join(f"{label}: {count}" for label, count in zip(labels, counts))
    if marker is not None:
        description += f"; low-quality threshold {_LOW_QUALITY_THRESHOLD}"
    parts = [
        f'<svg role="img" aria-labelledby="{chart_id}" aria-describedby="{chart_id}-desc" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<title id="{chart_id}">{escape(title)}</title>',
        f'<desc id="{chart_id}-desc">{escape(description)}</desc>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - left}" y2="{top + plot_h}" stroke="#888"/>',
    ]
    for i, (label, count) in enumerate(zip(labels, counts, strict=True)):
        bar_h = plot_h * count / peak
        x = left + i * slot
        parts.append(
            f'<rect x="{x + 2:.1f}" y="{top + plot_h - bar_h:.1f}" '
            f'width="{max(slot - 4, 1):.1f}" height="{bar_h:.1f}" fill="#4c78a8">'
            f"<title>{escape(label)}: {count}</title></rect>"
            f'<text x="{x + slot / 2:.1f}" y="{top + plot_h - bar_h - 4:.1f}" '
            f'font-size="11" text-anchor="middle">{count}</text>'
            f'<text x="{x + slot / 2:.1f}" y="{height - bottom + 14}" '
            f'font-size="10" text-anchor="middle">{escape(label)}</text>'
        )
    if marker is not None:
        mx = left + marker * slot
        parts.append(
            f'<line x1="{mx:.1f}" y1="{top - 6}" x2="{mx:.1f}" y2="{top + plot_h}" '
            f'stroke="#e45756" stroke-dasharray="4 3"/>'
            f'<text x="{mx:.1f}" y="{top - 8}" font-size="10" fill="#e45756" '
            f'text-anchor="middle">threshold {_LOW_QUALITY_THRESHOLD}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _score_bin(score: float) -> int:
    return min(max(int(score * _SCORE_BINS), 0), _SCORE_BINS - 1)


def _score_section(counts: Sequence[int]) -> str:
    """The score chart, from chunks per ``_score_bin``."""
    if not any(counts):
        return "<p>No scores: run the pipeline with score=True to see this chart.</p>"
    labels = [
        f"{i / _SCORE_BINS:.1f}-{(i + 1) / _SCORE_BINS:.1f}" for i in range(_SCORE_BINS)
    ]
    marker = _LOW_QUALITY_THRESHOLD * _SCORE_BINS
    return _bar_chart(
        "score-chart",
        "Score distribution (chunks per score range)",
        labels,
        list(counts),
        marker,
    )


def _size_section(sizes: Iterable[int] | Counter[int]) -> str:
    """The size chart, from chunk sizes or a count of chunks per size."""
    counted = sizes if isinstance(sizes, Counter) else Counter(sizes)
    if not counted:
        return "<p>No chunks.</p>"
    low, high = min(counted), max(counted)
    # Integer-width bins so every label is a real, non-overlapping size range.
    step = -(-(high - low + 1) // 10)
    bins = -(-(high - low + 1) // step)
    counts = [0] * bins
    for size, count in counted.items():
        counts[(size - low) // step] += count
    labels = [
        f"{low + i * step}"
        if step == 1
        else f"{low + i * step}-{low + (i + 1) * step - 1}"
        for i in range(bins)
    ]
    return _bar_chart(
        "size-chart", "Chunk size distribution (chunks per size range)", labels, counts
    )


def _duplicate_section(kinds: Counter[str], superseded: int) -> str:
    labels = [k for k in _DUPLICATE_KINDS if kinds[k]] + sorted(
        k for k in kinds if k not in _DUPLICATE_KINDS and kinds[k]
    )
    counts = [kinds[k] for k in labels]
    if superseded:
        labels.append("superseded documents")
        counts.append(superseded)
    if not labels:
        return "<p>No duplicates or superseded documents.</p>"
    return _bar_chart("duplicate-chart", "Removed by kind", labels, counts)


@dataclass(slots=True)
class _DocumentRow:
    """One row of the documents table; ``score_total`` sums scores in chunk order."""

    kept: int = 0
    score_total: float = 0.0
    scored: int = 0
    removed: int = 0
    warnings: int = 0

    def add_score(self, score: float) -> None:
        # One float at a time, in chunk order: sum() rounds differently on 3.12+.
        self.score_total += score
        self.scored += 1

    def mean(self) -> float | None:
        return self.score_total / self.scored if self.scored else None


def _document_section(rows: dict[str, _DocumentRow]) -> str:
    if not rows:
        return "<p>No documents.</p>"
    means = {name: row.mean() for name, row in rows.items()}
    # Unscored documents sort last: there is no score to rank them by.
    ordered = sorted(
        rows.items(),
        key=lambda kv: (means[kv[0]] is None, means[kv[0]] or 0.0, kv[0]),
    )

    def mean_cell(name: str) -> str:
        mean = means[name]
        return "n/a" if mean is None else f"{mean:.3f}"

    body = "".join(
        f"<tr><td>{escape(name)}</td><td>{r.kept}</td>"
        f"<td>{mean_cell(name)}</td>"
        f"<td>{r.removed}</td><td>{r.warnings}</td></tr>"
        for name, r in ordered[:_MAX_DOCUMENT_ROWS]
    )
    note = ""
    if len(ordered) > _MAX_DOCUMENT_ROWS:
        note = f"<p>Showing the {_MAX_DOCUMENT_ROWS} lowest-scoring of {len(ordered)} documents.</p>"
    return (
        "<table><tr><th>Document</th><th>Chunks kept</th><th>Mean score</th>"
        f"<th>Removed as duplicates</th><th>Warnings</th></tr>{body}</table>{note}"
    )


def _document_row(rows: dict[str, _DocumentRow], name: str | None) -> _DocumentRow:
    key = name or "(unknown)"
    row = rows.get(key)
    if row is None:
        row = rows[key] = _DocumentRow()
    return row


# --- Format handlers ---


# What json.dumps(value, indent=2) uses, made once.
_JSON_ENCODER = json.JSONEncoder(indent=2)
# Chunks encoded per call: fewer calls are faster, more hold more text at once.
_JSON_CHUNK_BATCH = 256


@_register({"", ".json"})
def _save_json(result, path: str) -> None:
    # Same bytes as json.dumps(report, indent=2), written a batch of chunks at a time:
    # nested values are re-indented, which is exact because JSON strings hold no raw
    # newline.
    header = _report_header(result)
    chunks = _serialized_chunks(result)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{")
        for key, value in header.items():
            handle.write(f"\n  {json.dumps(key)}: ")
            handle.write(_JSON_ENCODER.encode(value).replace("\n", "\n  ") + ",")
        handle.write('\n  "chunks": [')
        separator = "\n    "
        while batch := list(islice(chunks, _JSON_CHUNK_BATCH)):
            # "[\n  {...},\n  {...}\n]" without its brackets, one level deeper.
            items = _JSON_ENCODER.encode(batch)[4:-2].replace("\n", "\n  ")
            handle.write(separator + items)
            separator = ",\n    "
        handle.write("]\n}" if separator == "\n    " else "\n  ]\n}")


@_register({".md", ".markdown"})
def _save_markdown(result, path: str) -> None:
    header = _report_header(result)
    chunks = _serialized_chunks(result)
    lines = _markdown_lines(result, header, chunks)
    with open(path, "w", encoding="utf-8") as handle:
        # Lines are joined by newlines with none at the end, as before streaming.
        separator = ""
        while block := list(islice(lines, 4096)):
            handle.write(separator + "\n".join(block))
            separator = "\n"


def _markdown_lines(result, header: dict, chunks: Iterator[dict]) -> Iterator[str]:
    s = header["stats"]
    m = header["metrics"]
    yield from [
        "# preembed Diagnostics Report",
        "",
        "## Stats",
        "",
        f"- Total documents: {s['total_documents']}",
        f"- Total chunks: {s['total_chunks']}",
        f"- Average chunk size: {s['average_chunk_size']:.2f}",
        f"- Duplicate ratio: {s['duplicate_ratio']:.2%}",
        f"- Low-quality chunks: {s['low_quality_chunk_count']}",
        "",
        "## Metrics",
        "",
        f"- Processing time: {_timing(result.metrics)}",
        f"- Input documents: {m['input_documents']}",
        f"- Output chunks: {m['output_chunks']}",
        f"- Dedupe removal rate: {m['dedupe_removal_rate']:.2%}",
        f"- Chunk size (chars): {_char_sizes(m)}",
        "",
        "## Warnings",
        "",
    ]
    yield from [f"- {w}" for w in header["warnings"]] or ["- None"]
    yield from ["", "## Recommendations", ""]
    yield from [f"- {r}" for r in header["recommendations"]] or [
        "- No immediate fixes recommended."
    ]
    yield from ["", "## Chunks", ""]

    for i, chunk in enumerate(chunks, start=1):
        fence = _markdown_fence(chunk["text"])
        yield from [
            f"### Chunk {i}",
            "",
            f"- {_chunk_summary(chunk)}",
            "",
            f"{fence}text",
            chunk["text"],
            fence,
            "",
        ]


def _char_sizes(m: dict) -> str:
    return (
        f"min {m['chunk_chars_min']}, p50 {m['chunk_chars_p50']}, "
        f"p95 {m['chunk_chars_p95']}, max {m['chunk_chars_max']}, "
        f"mean {m['chunk_chars_mean']:.1f}"
    )


def _timing(metrics) -> str:
    stages = ("load", "clean", "chunk", "dedupe", "score")
    parts = ", ".join(f"{s} {getattr(metrics, f'{s}_seconds'):.2f}s" for s in stages)
    return f"{metrics.wall_seconds:.2f}s elapsed ({parts})"


def _markdown_fence(text: str) -> str:
    """A backtick fence longer than any backtick run in ``text``, so it cannot close early."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


@_register({".html", ".htm"})
def _save_html(result, path: str) -> None:
    # One pass over the chunks: the charts and tables need a few numbers per chunk,
    # and only the shown chunks become full dicts.
    score_bins = [0] * _SCORE_BINS
    sizes: Counter[int] = Counter()
    rows: dict[str, _DocumentRow] = {}
    chunk_warnings: set[str] = set()
    for score, size, source_document, warnings in _chunk_fields(result):
        sizes[size] += 1
        row = _document_row(rows, source_document)
        row.kept += 1
        row.warnings += len(warnings)
        chunk_warnings.update(warnings)
        if score is not None:
            score_bins[_score_bin(score)] += 1
            row.add_score(score)
    for d in result.duplicates:
        _document_row(rows, d.removed.source_document).removed += 1
    html = _html_report(
        stats=result.stats,
        metrics=result.metrics,
        warnings=result.warnings,
        recommendations=_recommendations_for(result.stats, chunk_warnings),
        score_bins=score_bins,
        sizes=sizes,
        duplicates=Counter(d.kind for d in result.duplicates),
        superseded=len(result.superseded),
        documents=rows,
        details=islice(_serialized_chunks(result), _MAX_DETAIL_CHUNKS),
        total=_chunk_count(result),
    )
    Path(path).write_text(html, encoding="utf-8")


def _html_report(
    *,
    stats,
    metrics,
    warnings: Sequence[str],
    recommendations: Sequence[str],
    score_bins: Sequence[int],
    sizes: Counter[int],
    duplicates: Counter[str],
    superseded: int,
    documents: dict[str, _DocumentRow],
    details: Iterable[dict],
    total: int,
) -> str:
    """The HTML report, from per-chunk totals and the first chunks in report order."""
    s = asdict(stats)
    m = asdict(metrics)
    warning_items = (
        "".join(f"<li>{escape(w)}</li>" for w in warnings) or "<li>None</li>"
    )
    rec_items = (
        "".join(f"<li>{escape(r)}</li>" for r in recommendations)
        or "<li>No immediate fixes recommended.</li>"
    )
    chunk_items = "\n".join(
        f"<section><h3>Chunk {i}</h3><p>{escape(_chunk_summary(c))}</p><pre>{escape(c['text'])}</pre></section>"
        for i, c in enumerate(details, start=1)
    )
    if total > _MAX_DETAIL_CHUNKS:
        chunk_items += (
            f"\n<p>Showing the first {_MAX_DETAIL_CHUNKS} of {total} "
            "chunks. Use a .json report for all of them.</p>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>preembed Diagnostics Report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; line-height: 1.5; margin: 2rem; max-width: 960px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 0.5rem; text-align: left; }}
    svg {{ max-width: 100%; height: auto; }}
    pre {{ background: #f6f8fa; padding: 1rem; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>preembed Diagnostics Report</h1>
  <h2>Stats</h2>
  <table>
    <tr><th>Total documents</th><td>{s["total_documents"]}</td></tr>
    <tr><th>Total chunks</th><td>{s["total_chunks"]}</td></tr>
    <tr><th>Average chunk size</th><td>{s["average_chunk_size"]:.2f}</td></tr>
    <tr><th>Duplicate ratio</th><td>{s["duplicate_ratio"]:.2%}</td></tr>
    <tr><th>Low-quality chunks</th><td>{s["low_quality_chunk_count"]}</td></tr>
    <tr><th>Processing time</th><td>{_timing(metrics)}</td></tr>
    <tr><th>Input documents</th><td>{m["input_documents"]}</td></tr>
    <tr><th>Dedupe removal rate</th><td>{m["dedupe_removal_rate"]:.2%}</td></tr>
    <tr><th>Chunk size (chars)</th><td>{_char_sizes(m)}</td></tr>
  </table>
  <h2>Score distribution</h2>
  {_score_section(score_bins)}
  <h2>Chunk size distribution</h2>
  {_size_section(sizes)}
  <h2>Duplicate removal</h2>
  {_duplicate_section(duplicates, superseded)}
  <h2>Documents</h2>
  {_document_section(documents)}
  <h2>Warnings</h2>
  <ul>{warning_items}</ul>
  <h2>Recommendations</h2>
  <ul>{rec_items}</ul>
  <h2>Chunks</h2>
  {chunk_items}
</body>
</html>
"""
