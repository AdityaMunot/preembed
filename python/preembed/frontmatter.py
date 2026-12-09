"""Dependency-free detection and parsing of YAML/TOML frontmatter."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any

# Frontmatter lives at the top of a file, so ranking only needs this much of it.
HEAD_BYTES = 8192
# Checked in order; the first key holding a parseable date wins.
DATE_KEYS = ("updated", "lastmod", "last_modified", "date")

_KEY = re.compile(r"^([A-Za-z0-9_][\w.-]*)\s*([:=])\s*(.*)$")
_DATE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?)?"
    r"\s*(Z|[+-]\d{2}:?\d{2})?$"
)


def split_frontmatter(
    text: str, *, partial: bool = False
) -> tuple[dict[str, Any], str]:
    """Split leading frontmatter off ``text``: ``(parsed values, remaining text)``.

    Without a well-formed block the values are empty and the text is returned unchanged.
    ``partial`` accepts a block cut off before its closing line (a truncated file head);
    the remaining text is then meaningless.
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
        if not partial:
            return {}, text
        # The last line may be cut mid-way.
        block, end = lines[first + 1 : -1], len(lines)
    toml = opener == "+++"
    # A block with no key lines is just a horizontal rule around prose.
    if block and not any(_KEY.match(line.rstrip()) for line in block):
        return {}, text
    values = _parse_block(block, toml=toml)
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


def _parse_block(lines: list[str], *, toml: bool) -> dict[str, Any]:
    values: dict[str, Any] = {}
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        i += 1
        match = _KEY.match(line)
        if match is None or (match.group(2) == ":") == toml:
            continue
        key, raw = match.group(1), match.group(3).strip()
        # Indented lines and "- item" lines continue the value of an empty or block key.
        nested: list[str] = []
        while i < len(lines) and (
            lines[i].startswith((" ", "\t")) or lines[i].startswith("- ")
        ):
            nested.append(lines[i].rstrip())
            i += 1
        values[key] = _parse_value(raw, nested)
    return values


def _parse_value(raw: str, nested: list[str]) -> Any:
    if raw[:1] in ("|", ">") and not raw[1:].strip(" +-0123456789"):
        parts = [line.strip() for line in nested]
        return ("\n" if raw[0] == "|" else " ").join(parts)
    if raw and not raw.startswith("#"):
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


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    # An unquoted trailing " # comment" is not part of the value.
    return re.sub(r"\s+#.*$", "", value)
