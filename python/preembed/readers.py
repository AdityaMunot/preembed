"""File readers: turn a file into the text the pipeline cleans and chunks."""

from __future__ import annotations

import csv
import json
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TextIO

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
    # Like read_text, invalid UTF-8 restarts the read with lossy decoding.
    try:
        return _read_json(path, "strict")
    except UnicodeDecodeError:
        return _read_json(path, "replace")


def _read_json(path: Path, errors: str) -> str:
    with path.open(encoding="utf-8", errors=errors) as handle:
        try:
            # Array items parse from the file as it is read and are flattened one at a
            # time, so neither the whole file nor the whole DOM is held at once.
            items = _json_records(_JsonStream(handle))
            return _paragraphs(_flatten(item, "") for item in items)
        except json.JSONDecodeError:
            pass
    # Malformed input: json.loads reports the same error it always did.
    try:
        data = json.loads(_read_structured(path))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    records = data if isinstance(data, list) else [data]
    return _paragraphs(_flatten(record, "") for record in records)


_JSON_DECODER = json.JSONDecoder()
# The whitespace json.loads skips between tokens.
_JSON_SPACE = re.compile(r"[ \t\n\r]*")
_JSON_READ_CHARS = 1 << 20
_NUMBER_TAIL = re.compile(r"[0-9.eE+-]*")


class _JsonStream:
    """A text file read in pieces, holding only the unparsed rest of what was read."""

    __slots__ = ("eof", "handle", "position", "text")

    def __init__(self, handle: TextIO) -> None:
        self.handle = handle
        piece = handle.read(_JSON_READ_CHARS)
        self.text = piece.removeprefix("\ufeff")
        self.position = 0
        self.eof = not piece

    def read_more(self) -> bool:
        """Append the next piece (at least as large as the unparsed rest, so one long
        value is re-parsed only a few times); False at the end of the file."""
        if self.eof:
            return False
        pending = len(self.text) - self.position
        piece = self.handle.read(max(_JSON_READ_CHARS, pending))
        if not piece:
            self.eof = True
            return False
        self.text = self.text[self.position :] + piece
        self.position = 0
        return True

    def skip_space(self) -> str:
        """Skip whitespace; the next character, or "" at the end of the file."""
        while True:
            match = _JSON_SPACE.match(self.text, self.position)
            self.position = match.end() if match else self.position
            if self.position < len(self.text) or not self.read_more():
                return self.text[self.position : self.position + 1]

    def decode(self) -> Any:
        while True:
            try:
                item, end = _JSON_DECODER.raw_decode(self.text, self.position)
            except json.JSONDecodeError:
                # The value may only be cut off by the end of what was read so far.
                if self.read_more():
                    continue
                raise
            # A number cut by the end of what was read ("1." or "1e" decodes as 1) may
            # go on: refill while only number characters follow it.
            if _NUMBER_TAIL.fullmatch(self.text, end) and self.read_more():
                continue
            self.position = end
            return item

    def rest(self) -> str:
        return self.text[self.position :] + self.handle.read()

    def error(self, message: str) -> json.JSONDecodeError:
        return json.JSONDecodeError(message, self.text, self.position)


def _json_records(stream: _JsonStream) -> Iterator[Any]:
    """Top-level array items (or the whole document), parsed one at a time."""
    if stream.skip_space() != "[":
        yield json.loads(stream.rest())
        return
    stream.position += 1
    if stream.skip_space() == "]":
        stream.position += 1
    else:
        while True:
            yield stream.decode()
            following = stream.skip_space()
            if following == ",":
                stream.position += 1
                stream.skip_space()
            elif following == "]":
                stream.position += 1
                break
            else:
                raise stream.error("Expecting ',' delimiter")
    if stream.skip_space():
        raise stream.error("Extra data")


# The csv module's default 128 KiB cell limit would reject valid long cells; these
# are chunked like any oversized record instead. 2**31 - 1 fits a C long everywhere.
_FIELD_SIZE_LIMIT = 2**31 - 1
# csv.field_size_limit is process-wide. Files parse with the current limit; only a file
# with a cell over it is parsed again with the limit raised, under this lock (so
# concurrent preembed reads do not restore it mid-parse), and restored afterwards. A
# change other code makes to the limit during that retry is overwritten by the restore,
# and other code calling the csv module meanwhile sees the raised limit.
_FIELD_SIZE_LOCK = threading.Lock()


class _FieldTooLarge(ValueError):
    """A cell is longer than csv.field_size_limit()."""


def _read_delimited(path: Path, delimiter: str) -> str:
    try:
        return _decode_delimited(path, delimiter)
    except _FieldTooLarge:
        pass
    with _FIELD_SIZE_LOCK:
        previous = csv.field_size_limit(_FIELD_SIZE_LIMIT)
        try:
            return _decode_delimited(path, delimiter)
        finally:
            csv.field_size_limit(previous)


def _decode_delimited(path: Path, delimiter: str) -> str:
    # Rows stream from the file; like read_text, invalid UTF-8 restarts the read with
    # lossy decoding.
    try:
        return _parse_delimited(path, delimiter, "strict")
    except UnicodeDecodeError:
        return _parse_delimited(path, delimiter, "replace")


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
            error = (
                _FieldTooLarge
                if "field larger than field limit" in str(exc)
                else ValueError
            )
            raise error(f"invalid {path.suffix or 'delimited'} file: {exc}") from exc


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
    """Records' ``key: value`` lines, one paragraph per record, built as they come."""
    # Record strings are joined in groups, so the output never sits in thousands of
    # small objects at once. (io.StringIO keeps 4 bytes per character on Python 3.10
    # and 3.11, which made it the largest allocation.)
    parts: list[str] = []
    pending: list[str] = []
    for record in records:
        lines = [
            _escape_fence(f"{key}: {value}" if key else value) for key, value in record
        ]
        if lines:
            pending.append("\n".join(lines))
            if len(pending) >= _PARAGRAPH_GROUP:
                parts.append("\n\n".join(pending))
                pending = []
    if pending:
        parts.append("\n\n".join(pending))
    return "\n\n".join(parts)


_PARAGRAPH_GROUP = 256


def _escape_fence(line: str) -> str:
    # A record line starting with ``` or ~~~ would open a Markdown code fence for the
    # chunker; a leading backslash keeps it data. Shorter runs are left as written.
    return "\\" + line if line[:3] in ("```", "~~~") else line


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
