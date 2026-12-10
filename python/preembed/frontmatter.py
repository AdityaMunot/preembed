"""Dependency-free detection and parsing of YAML/TOML frontmatter."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

# Frontmatter lives at the top of a file, so ranking reads this much of it first, then
# more only while a block is open, up to MAX_HEADER_CHARS.
HEAD_CHARS = 8192
MAX_HEADER_CHARS = 1 << 20
# Checked in order; the first key holding a parseable date wins.
DATE_KEYS = ("updated", "lastmod", "last_modified", "date")

# YAML needs whitespace or end of line after the colon, so "https://x" is not a key.
_YAML_KEY = re.compile(r"^([A-Za-z0-9_][\w.-]*)\s*:(?:\s+(.*))?$")
_TOML_KEY = re.compile(r"^([A-Za-z0-9_][\w.-]*)\s*=\s*(.*)$")
_TOML_MULTILINE = ('"""', "'''")
# The name is stripped in code: `\s*([^\]]+?)\s*` backtracks cubically on long lines.
_TOML_TABLE = re.compile(r"^\[\[?([^\]]+)\]\]?\s*(?:#.*)?$")
_DATE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?)?"
    r"\s*(Z|[+-]\d{2}:?\d{2})?$"
)


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split leading frontmatter off ``text``: ``(parsed values, remaining text)``.

    Without a well-formed block the values are empty and the text is returned unchanged.
    """
    start = 1 if text.startswith("\ufeff") else 0
    # Cheap exit for the common case: the first non-blank text must open a block.
    if not text.startswith(("---", "+++"), _skip_blank(text, start)):
        return {}, text
    lines = text[start:].split("\n")
    first = 0
    while first < len(lines) and not lines[first].strip():
        first += 1
    if first >= len(lines):
        return {}, text
    opener = lines[first].rstrip()
    closers = {"---": ("---", "..."), "+++": ("+++",)}.get(opener)
    if closers is None:
        return {}, text
    for end in range(first + 1, len(lines)):
        if lines[end].rstrip() in closers:
            block = lines[first + 1 : end]
            break
    else:
        return {}, text
    toml = opener == "+++"
    key = _TOML_KEY if toml else _YAML_KEY
    # A block with no key lines is just a horizontal rule around prose.
    if block and not any(key.match(line.strip() if toml else line) for line in block):
        return {}, text
    # Prose between two thematic breaks is not YAML just because one line has a colon.
    if not toml and not all(_is_yaml_line(line) for line in block):
        return {}, text
    values = _parse_toml(block) if toml else _parse_yaml(block)
    offset = start + sum(len(line) + 1 for line in lines[: end + 1])
    return values, text[min(offset, len(text)) :]


def frontmatter_is_open(text: str) -> bool:
    """Whether ``text``, the head of a document, opens a frontmatter block whose
    closing delimiter is not among its complete lines, so more may close it."""
    start = 1 if text.startswith("\ufeff") else 0
    first = _skip_blank(text, start)
    if not text.startswith(("---", "+++"), first):
        return False
    # The opener's whole line: indentation or trailing text means no block.
    line_start = max(start, text.rfind("\n", 0, first) + 1)
    line_end = text.find("\n", first)
    if line_end == -1:
        return text[line_start:].rstrip() in ("---", "+++")
    opener = text[line_start:line_end].rstrip()
    closers = {"---": ("---", "..."), "+++": ("+++",)}.get(opener)
    if closers is None:
        return False
    # Only complete lines count: a partial last line may be the start of a longer one.
    lines = text[line_end + 1 : text.rfind("\n")].split("\n")
    if any(line.rstrip() in closers for line in lines):
        return False
    # Prose after a leading thematic break is not worth reading on for.
    return opener == "+++" or all(_is_yaml_line(line) for line in lines)


def _skip_blank(text: str, start: int) -> int:
    """Index of the first non-whitespace character from ``start``, else ``len(text)``.

    Strips a window at a time: ``text[start:].lstrip()`` would copy the whole document.
    """
    while start < len(text):
        window = text[start : start + 4096]
        rest = len(window.lstrip())
        if rest:
            return start + len(window) - rest
        start += len(window)
    return len(text)


def frontmatter_time(values: dict[str, Any]) -> float | None:
    """POSIX time of the first parseable date under ``DATE_KEYS``, else None."""
    for key in DATE_KEYS:
        value = values.get(key)
        if isinstance(value, str):
            parsed = _parse_date(value)
            if parsed is not None:
                return parsed
    return None


def _parse_date(value: str) -> float | None:
    match = _DATE.match(value.strip())
    if match is None:
        return None
    year, month, day, hour, minute, second, zone = match.groups()
    offset = timedelta(0)
    if zone and zone != "Z":
        digits = zone[1:].replace(":", "")
        offset = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
        if zone[0] == "-":
            offset = -offset
    try:
        moment = datetime(
            int(year),
            int(month),
            int(day),
            int(hour or 0),
            int(minute or 0),
            int(second or 0),
            tzinfo=timezone(offset),
        )
    except ValueError:
        return None
    return moment.timestamp()


def _parse_yaml(lines: list[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    i = 0
    while i < len(lines):
        match = _YAML_KEY.match(lines[i].rstrip())
        i += 1
        if match is None:
            continue
        key, raw = match.group(1), (match.group(2) or "").strip()
        # Indented lines and "- item" lines continue the value of an empty or block key;
        # blank lines belong to the value when more indented lines follow.
        nested: list[str] = []
        while i < len(lines):
            line = lines[i]
            if line.startswith((" ", "\t")) and line.strip() or line.startswith("- "):
                nested.append(line.rstrip())
            elif not line.strip() and _continues(lines, i + 1):
                nested.append("")
            else:
                break
            i += 1
        values[key] = _parse_value(raw, nested)
    return values


def _parse_toml(lines: list[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    table: str | None = None
    # Open multiline string: its delimiter, the key it belongs to, and its lines.
    delimiter = ""
    owner: str | None = None
    buffer: list[str] = []
    for line in lines:
        if delimiter:
            end = line.find(delimiter)
            if table is not None:
                values[table] = f"{values[table]}\n{line.strip()}".strip()
            elif end == -1:
                buffer.append(line)
            else:
                buffer.append(line[:end])
                assert owner is not None
                values[owner] = "\n".join(buffer)
            if end != -1:
                delimiter = ""
            continue
        line = line.strip()
        header = _TOML_TABLE.match(line)
        if header is not None:
            table = header.group(1).strip()
            values.setdefault(table, "")
            continue
        match = _TOML_KEY.match(line)
        if table is not None:
            # Table contents stay raw so they cannot shadow root keys.
            if line:
                values[table] = f"{values[table]}\n{line}".strip()
        if match is None:
            continue
        key, raw = match.group(1), match.group(2).strip()
        opener = raw[:3]
        if opener not in _TOML_MULTILINE:
            if table is None:
                values[key] = _parse_value(raw, [])
            continue
        end = raw.find(opener, 3)
        if end != -1:
            if table is None:
                values[key] = raw[3:end]
        else:
            delimiter, owner = opener, key
            # A newline right after the opening delimiter is not part of the value.
            buffer = [raw[3:]] if raw[3:] else []
    return values


def _is_yaml_line(line: str) -> bool:
    """Whether ``line`` can appear in a YAML frontmatter block.

    Blank, indented (continuation or block scalar), comment, list item and key lines do.
    """
    stripped = line.rstrip()
    if not stripped or line.startswith((" ", "\t")):
        return True
    if stripped.startswith("#") or stripped == "-" or stripped.startswith("- "):
        return True
    return _YAML_KEY.match(stripped) is not None


def _continues(lines: list[str], start: int) -> bool:
    """Whether the next non-blank line from ``start`` is indented."""
    for line in lines[start:]:
        if line.strip():
            return line.startswith((" ", "\t"))
    return False


def _fold(parts: list[str]) -> str:
    """YAML folding: lines join with spaces, and a blank line becomes a line break."""
    paragraphs: list[list[str]] = [[]]
    for part in parts:
        if part:
            paragraphs[-1].append(part)
        elif paragraphs[-1]:
            paragraphs.append([])
    return "\n".join(" ".join(words) for words in paragraphs if words)


def _parse_value(raw: str, nested: list[str]) -> Any:
    if raw[:1] in ("|", ">") and not raw[1:].strip(" +-0123456789"):
        parts = [line.strip() for line in nested]
        if raw[0] == "|":
            return "\n".join(parts).strip("\n")
        return _fold(parts)
    if (
        raw
        and nested
        and not raw.startswith("[")
        and not any(line.startswith("- ") for line in nested)
    ):
        # A plain or quoted scalar wrapped onto indented lines.
        raw = _fold([raw.strip(), *(line.strip() for line in nested)])
        return _unquote(raw) if raw[:1] in "\"'" else _strip_comment(raw)
    raw = _strip_comment(raw)
    if raw:
        if raw.startswith("[") and raw.endswith("]"):
            return _split_list(raw[1:-1])
        return _unquote(raw)
    if not nested:
        return ""
    items = [line.strip() for line in nested]
    if all(item.startswith("- ") or item == "-" for item in items):
        return [_unquote(item[1:].strip()) for item in items]
    return "\n".join(items)


def _split_list(inner: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    quote = ""
    for index, char in enumerate(inner):
        if quote:
            if char == quote and not (quote == '"' and _escaped(inner, index)):
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == ",":
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    cleaned = [_unquote(item.strip()) for item in items]
    return [item for item in cleaned if item]


def _strip_comment(value: str) -> str:
    """Drop a trailing ``# comment`` that sits outside any quotes."""
    quote = ""
    for index, char in enumerate(value):
        previous = value[index - 1] if index else " "
        if quote:
            # A backslash escapes the next character inside double quotes.
            if char == quote and not (quote == '"' and _escaped(value, index)):
                quote = ""
        elif char in "\"'" and previous in " \t[,":
            quote = char
        elif char == "#" and previous in " \t":
            return value[:index].strip()
    return value.strip()


def _escaped(value: str, index: int) -> bool:
    # Walks back from index; slicing the prefix would make long quoted lines quadratic.
    start = index
    while start and value[start - 1] == "\\":
        start -= 1
    return (index - start) % 2 == 1


def _unquote(value: str) -> str:
    value = _strip_comment(value)
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value
