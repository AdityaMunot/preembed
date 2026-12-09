"""File readers: turn a file into the text the pipeline cleans and chunks."""

from __future__ import annotations

import csv
import io
import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

# A reader takes a file path and returns the document text.
Reader = Callable[[Path], str]


def read_text(path: Path) -> str:
    # Fall back to lossy UTF-8 decoding so a single non-UTF-8 file does not fail a folder run.
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")


def read_csv(path: Path) -> str:
    """One paragraph per row of ``column: value`` lines, so rows chunk whole."""
    return _read_delimited(path, ",")


def read_tsv(path: Path) -> str:
    return _read_delimited(path, "\t")


def read_json(path: Path) -> str:
    """One paragraph per top-level array item (or the whole document) of ``key.path: value`` lines."""
    try:
        data = json.loads(_read_structured(path))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    records = data if isinstance(data, list) else [data]
    return _paragraphs(_flatten(record, "") for record in records)


# The csv module's default 128 KiB cell limit would reject valid long cells; these
# are chunked like any oversized record instead. 2**31 - 1 fits a C long everywhere.
_FIELD_SIZE_LIMIT = 2**31 - 1
# csv.field_size_limit is process-wide: it is raised only while preembed parses and then
# restored. The lock keeps concurrent reads (max_workers) from restoring it mid-parse;
# other code calling the csv module meanwhile sees the raised limit.
_FIELD_SIZE_LOCK = threading.Lock()


def _read_delimited(path: Path, delimiter: str) -> str:
    text = _read_structured(path)
    with _FIELD_SIZE_LOCK:
        previous = csv.field_size_limit(_FIELD_SIZE_LIMIT)
        try:
            rows = csv.reader(
                io.StringIO(text, newline=""), delimiter=delimiter, strict=True
            )
            header = [_inline(name) for name in next(rows, [])]
            records = [
                [
                    (_column(header, index), _inline(value))
                    for index, value in enumerate(row)
                    if value.strip()
                ]
                for row in rows
            ]
        except csv.Error as exc:
            raise ValueError(
                f"invalid {path.suffix or 'delimited'} file: {exc}"
            ) from exc
        finally:
            csv.field_size_limit(previous)
    return _paragraphs(iter(records))


def _column(header: list[str], index: int) -> str:
    name = header[index] if index < len(header) else ""
    return name or f"column_{index + 1}"


def _flatten(value: Any, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            name = _inline(str(key))
            yield from _flatten(item, f"{path}.{name}" if path else name)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _flatten(item, f"{path}[{index}]")
    elif value is not None:
        text = json.dumps(value) if isinstance(value, bool) else _inline(str(value))
        if text:
            yield path, text


def _paragraphs(records: Iterator[Any]) -> str:
    blocks = []
    for record in records:
        lines = [
            _escape_fence(f"{key}: {value}" if key else value) for key, value in record
        ]
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _escape_fence(line: str) -> str:
    # A record line starting with ``` or ~~~ would open a Markdown code fence for the
    # chunker; a leading backslash keeps it data.
    return "\\" + line if line[:1] in ("`", "~") else line


def _read_structured(path: Path) -> str:
    return read_text(path).removeprefix("\ufeff")


def _inline(value: str) -> str:
    # Values stay on one line so a blank line inside a cell cannot split its record.
    return " ".join(value.split())


# Readers whose output is one record per paragraph; overlap keeps their records whole.
RECORD_READERS: frozenset[Reader] = frozenset({read_csv, read_tsv, read_json})
DEFAULT_READERS: dict[str, Reader] = {
    suffix: read_text
    for suffix in (
        "",
        ".txt",
        ".text",
        ".md",
        ".markdown",
        ".mdx",
        ".rst",
        ".adoc",
        ".asciidoc",
        ".org",
        ".tex",
        ".html",
        ".htm",
        ".xhtml",
        ".log",
    )
}
DEFAULT_READERS.update({".csv": read_csv, ".tsv": read_tsv, ".json": read_json})
