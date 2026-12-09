"""Report generation helpers for preembed."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from html import escape
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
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
        raise ValueError(f"Unsupported report format: {suffix}")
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
    recs: list[str] = []

    if result.stats.duplicate_ratio > 0.1:
        recs.append("Review duplicate-heavy sources before embedding.")
    if result.stats.low_quality_chunk_count:
        recs.append(
            "Inspect low-scoring chunks and tune cleaning or chunk size settings."
        )
    if result.stats.average_chunk_size < 80 and result.stats.total_chunks:
        recs.append("Consider increasing chunk_size to reduce very small chunks.")

    chunk_warnings = {w for c in result.scored_chunks for w in c.warnings}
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


def _chunk_fields(result) -> Iterator[tuple[float | None, int, str | None, int]]:
    """``(score, size, source document, warning count)`` per chunk, for the charts."""
    if result.scored_chunks:
        for chunk in result.scored_chunks:
            size = chunk.tokens if chunk.tokens is not None else len(chunk.text.split())
            yield chunk.score, size, chunk.source_document, len(chunk.warnings)
        return
    metadata = list(result.chunk_metadata)
    if metadata and len(metadata) != len(result.chunks):
        raise RuntimeError(
            f"chunk metadata count ({len(metadata)}) does not match chunk count ({len(result.chunks)})"
        )
    for i, chunk in enumerate(result.chunks):
        source = metadata[i].source_document if i < len(metadata) else None
        yield None, len(chunk.split()), source, 0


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


def _score_section(scores: list[float]) -> str:
    if not scores:
        return "<p>No scores: run the pipeline with score=True to see this chart.</p>"
    counts = [0] * _SCORE_BINS
    for score in scores:
        counts[min(max(int(score * _SCORE_BINS), 0), _SCORE_BINS - 1)] += 1
    labels = [
        f"{i / _SCORE_BINS:.1f}-{(i + 1) / _SCORE_BINS:.1f}" for i in range(_SCORE_BINS)
    ]
    marker = _LOW_QUALITY_THRESHOLD * _SCORE_BINS
    return _bar_chart(
        "score-chart",
        "Score distribution (chunks per score range)",
        labels,
        counts,
        marker,
    )


def _size_section(sizes: list[int]) -> str:
    if not sizes:
        return "<p>No chunks.</p>"
    low, high = min(sizes), max(sizes)
    # Integer-width bins so every label is a real, non-overlapping size range.
    step = -(-(high - low + 1) // 10)
    bins = -(-(high - low + 1) // step)
    counts = [0] * bins
    for size in sizes:
        counts[(size - low) // step] += 1
    labels = [
        f"{low + i * step}"
        if step == 1
        else f"{low + i * step}-{low + (i + 1) * step - 1}"
        for i in range(bins)
    ]
    return _bar_chart(
        "size-chart", "Chunk size distribution (chunks per size range)", labels, counts
    )


def _duplicate_section(result) -> str:
    kinds = Counter(d.kind for d in result.duplicates)
    labels = [k for k in _DUPLICATE_KINDS if kinds[k]] + sorted(
        k for k in kinds if k not in _DUPLICATE_KINDS
    )
    counts = [kinds[k] for k in labels]
    if result.superseded:
        labels.append("superseded documents")
        counts.append(len(result.superseded))
    if not labels:
        return "<p>No duplicates or superseded documents.</p>"
    return _bar_chart("duplicate-chart", "Removed by kind", labels, counts)


def _document_section(
    result, chunks: list[tuple[float | None, int, str | None, int]]
) -> str:
    rows: dict[str, dict] = {}

    def row(name: str | None) -> dict:
        return rows.setdefault(
            name or "(unknown)", {"kept": 0, "scores": [], "removed": 0, "warnings": 0}
        )

    for score, _, source_document, warning_count in chunks:
        r = row(source_document)
        r["kept"] += 1
        r["warnings"] += warning_count
        if score is not None:
            r["scores"].append(score)
    for d in result.duplicates:
        row(d.removed.source_document)["removed"] += 1
    if not rows:
        return "<p>No documents.</p>"

    def mean(r: dict) -> float | None:
        return sum(r["scores"]) / len(r["scores"]) if r["scores"] else None

    # Unscored documents sort last: there is no score to rank them by.
    ordered = sorted(
        rows.items(),
        key=lambda kv: (mean(kv[1]) is None, mean(kv[1]) or 0.0, kv[0]),
    )
    body = "".join(
        f"<tr><td>{escape(name)}</td><td>{r['kept']}</td>"
        f"<td>{'n/a' if mean(r) is None else f'{mean(r):.3f}'}</td>"
        f"<td>{r['removed']}</td><td>{r['warnings']}</td></tr>"
        for name, r in ordered[:_MAX_DOCUMENT_ROWS]
    )
    note = ""
    if len(ordered) > _MAX_DOCUMENT_ROWS:
        note = f"<p>Showing the {_MAX_DOCUMENT_ROWS} lowest-scoring of {len(ordered)} documents.</p>"
    return (
        "<table><tr><th>Document</th><th>Chunks kept</th><th>Mean score</th>"
        f"<th>Removed as duplicates</th><th>Warnings</th></tr>{body}</table>{note}"
    )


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
    data = _report_header(result)
    s = data["stats"]
    m = data["metrics"]
    # Charts need a few numbers per chunk; only the shown chunks become full dicts.
    fields = list(_chunk_fields(result))
    total = _chunk_count(result)
    warning_items = (
        "".join(f"<li>{escape(w)}</li>" for w in data["warnings"]) or "<li>None</li>"
    )
    rec_items = (
        "".join(f"<li>{escape(r)}</li>" for r in data["recommendations"])
        or "<li>No immediate fixes recommended.</li>"
    )
    chunk_items = "\n".join(
        f"<section><h3>Chunk {i}</h3><p>{escape(_chunk_summary(c))}</p><pre>{escape(c['text'])}</pre></section>"
        for i, c in enumerate(
            islice(_serialized_chunks(result), _MAX_DETAIL_CHUNKS), start=1
        )
    )
    if total > _MAX_DETAIL_CHUNKS:
        chunk_items += (
            f"\n<p>Showing the first {_MAX_DETAIL_CHUNKS} of {total} "
            "chunks. Use a .json report for all of them.</p>"
        )

    document = f"""<!doctype html>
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
    <tr><th>Processing time</th><td>{_timing(result.metrics)}</td></tr>
    <tr><th>Input documents</th><td>{m["input_documents"]}</td></tr>
    <tr><th>Dedupe removal rate</th><td>{m["dedupe_removal_rate"]:.2%}</td></tr>
    <tr><th>Chunk size (chars)</th><td>{_char_sizes(m)}</td></tr>
  </table>
  <h2>Score distribution</h2>
  {_score_section([score for score, _, _, _ in fields if score is not None])}
  <h2>Chunk size distribution</h2>
  {_size_section([size for _, size, _, _ in fields])}
  <h2>Duplicate removal</h2>
  {_duplicate_section(result)}
  <h2>Documents</h2>
  {_document_section(result, fields)}
  <h2>Warnings</h2>
  <ul>{warning_items}</ul>
  <h2>Recommendations</h2>
  <ul>{rec_items}</ul>
  <h2>Chunks</h2>
  {chunk_items}
</body>
</html>
"""

    Path(path).write_text(document, encoding="utf-8")
