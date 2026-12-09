"""File readers: turn a file into the text the pipeline cleans and chunks."""

from __future__ import annotations

import csv
import json
import re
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
    text = _read_structured(path)
    try:
        # Flatten array items as they parse so the whole DOM is never held at once.
        return _paragraphs(_flatten(record, "") for record in _json_records(text))
    except json.JSONDecodeError:
        pass
    # Malformed input: json.loads reports the same error it always did.
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    records = data if isinstance(data, list) else [data]
    return _paragraphs(_flatten(record, "") for record in records)


def _json_records(text: str) -> Iterator[Any]:
    """Top-level array items (or the whole document), parsed one at a time."""
    position = _skip_space(text, 0)
    if not text.startswith("[", position):
        yield json.loads(text)
        return
    position = _skip_space(text, position + 1)
    if text.startswith("]", position):
        position += 1
    else:
        while True:
            item, position = _JSON_DECODER.raw_decode(text, position)
            yield item
            position = _skip_space(text, position)
            if text.startswith(",", position):
                position = _skip_space(text, position + 1)
            elif text.startswith("]", position):
                position += 1
                break
            else:
                raise json.JSONDecodeError("Expecting ',' delimiter", text, position)
    if _skip_space(text, position) != len(text):
        raise json.JSONDecodeError("Extra data", text, position)


_JSON_DECODER = json.JSONDecoder()
# The whitespace json.loads skips between tokens.
_JSON_SPACE = re.compile(r"[ \t\n\r]*")


def _skip_space(text: str, position: int) -> int:
    match = _JSON_SPACE.match(text, position)
    return match.end() if match else position


# The csv module's default 128 KiB cell limit would reject valid long cells; these
# are chunked like any oversized record instead. 2**31 - 1 fits a C long everywhere.
_FIELD_SIZE_LIMIT = 2**31 - 1
# csv.field_size_limit is process-wide: it is raised only while preembed parses and then
# restored. The lock keeps concurrent reads (max_workers) from restoring it mid-parse;
# other code calling the csv module meanwhile sees the raised limit.
_FIELD_SIZE_LOCK = threading.Lock()


def _read_delimited(path: Path, delimiter: str) -> str:
    with _FIELD_SIZE_LOCK:
        previous = csv.field_size_limit(_FIELD_SIZE_LIMIT)
        try:
            # Rows stream from the file; like read_text, invalid UTF-8 restarts the
            # read with lossy decoding.
            try:
                return _parse_delimited(path, delimiter, "strict")
            except UnicodeDecodeError:
                return _parse_delimited(path, delimiter, "replace")
        finally:
            csv.field_size_limit(previous)


def _parse_delimited(path: Path, delimiter: str, errors: str) -> str:
    with path.open(encoding="utf-8-sig", errors=errors, newline="") as handle:
        rows = csv.reader(handle, delimiter=delimiter, strict=True)
        try:
            header = [_inline(name) for name in next(rows, [])]
            return _paragraphs(
                [
                    (_column(header, index), _inline(value))
                    for index, value in enumerate(row)
                    if value.strip()
                ]
                for row in rows
            )
        except csv.Error as exc:
            raise ValueError(
                f"invalid {path.suffix or 'delimited'} file: {exc}"
            ) from exc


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
