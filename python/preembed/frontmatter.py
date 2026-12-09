"""Dependency-free detection and parsing of YAML/TOML frontmatter."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

# Frontmatter lives at the top of a file, so ranking only needs this much of it.
HEAD_BYTES = 8192
# Checked in order; the first key holding a parseable date wins.
DATE_KEYS = ("updated", "lastmod", "last_modified", "date")

# YAML needs whitespace or end of line after the colon, so "https://x" is not a key.
_YAML_KEY = re.compile(r"^([A-Za-z0-9_][\w.-]*)\s*:(?:\s+(.*))?$")
_TOML_KEY = re.compile(r"^([A-Za-z0-9_][\w.-]*)\s*=\s*(.*)$")
_TOML_TABLE = re.compile(r"^\[\[?\s*([^\]]+?)\s*\]\]?$")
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
    values = _parse_toml(block) if toml else _parse_yaml(block)
    offset = start + sum(len(line) + 1 for line in lines[: end + 1])
    return values, text[min(offset, len(text)) :]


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
        # Indented lines and "- item" lines continue the value of an empty or block key.
        nested: list[str] = []
        while i < len(lines) and (
            lines[i].startswith((" ", "\t")) or lines[i].startswith("- ")
        ):
            nested.append(lines[i].rstrip())
            i += 1
        values[key] = _parse_value(raw, nested)
    return values


def _parse_toml(lines: list[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    table: str | None = None
    for line in lines:
        line = line.strip()
        header = _TOML_TABLE.match(line)
        if header is not None:
            table = header.group(1)
            values.setdefault(table, "")
            continue
        if table is not None:
            # Table contents stay raw so they cannot shadow root keys.
            if line:
                values[table] = f"{values[table]}\n{line}".strip()
            continue
        match = _TOML_KEY.match(line)
        if match is not None:
            values[match.group(1)] = _parse_value(match.group(2).strip(), [])
    return values


def _parse_value(raw: str, nested: list[str]) -> Any:
    if raw[:1] in ("|", ">") and not raw[1:].strip(" +-0123456789"):
        parts = [line.strip() for line in nested]
        return ("\n" if raw[0] == "|" else " ").join(parts)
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
    for char in inner:
        if quote:
            quote = "" if char == quote else quote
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
    value = value.strip()
    if value[:1] in ("'", '"'):
        close = value.find(value[0], 1)
        return value if close == -1 else value[: close + 1]
    if value.startswith("#"):
        return ""
    return re.sub(r"\s+#.*$", "", value)


def _unquote(value: str) -> str:
    value = _strip_comment(value)
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value
