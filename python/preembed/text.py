"""Public text preparation functions."""

from __future__ import annotations

import html
import sys
import warnings
from bisect import bisect_left, bisect_right
from itertools import accumulate
import re
import unicodedata
from dataclasses import asdict
from typing import Any, Literal, overload
from collections.abc import Callable, Iterable, Mapping

from . import preembed_core as _core
from .types import Chunk, DedupeResult, ScoreConfig, Scorer, Tokenizer


class PreembedError(RuntimeError):
    """Raised when the native extension encounters an unexpected error."""


def _native_call(fn, *args, context: str = ""):
    try:
        return fn(*args)
    except Exception as e:
        raise PreembedError(f"{context}: {e}") from e


# --- Regex rules (compiled and executed in Rust) ---

# Each registry is one immutable snapshot, replaced whole on register/clear, so a call
# that reads it once sees compiled patterns and rule metadata that belong together.
_clean_rules: tuple[tuple[str, str], ...] = ()
_clean_rule_set: _core.CleanRuleSet | None = None
# (compiled patterns, (pattern, weight, warning) per pattern), or None without rules.
_score_rules: (
    tuple[_core.PatternSet, tuple[tuple[str, float, str | None], ...]] | None
) = None


def register_cleaner(pattern: str, replacement: str = "") -> None:
    """Register a regex rule applied by ``clean_text`` after built-in cleaning.

    ``replacement`` uses Rust regex syntax: ``$1``/``${name}`` insert groups, ``$$`` is a
    literal dollar. Raises ``ValueError`` for an invalid pattern.

    The registry is process-wide: it applies to every ``Pipeline`` in this process
    and is not saved by ``Pipeline.to_config()``.
    """
    global _clean_rules, _clean_rule_set
    if not isinstance(pattern, str) or not isinstance(replacement, str):
        raise TypeError("pattern and replacement must be strings.")
    rules = (*_clean_rules, (pattern, replacement))
    _clean_rule_set = _core.CleanRuleSet(list(rules))
    _clean_rules = rules


def clear_cleaners() -> None:
    """Remove all registered regex cleaning rules."""
    global _clean_rules, _clean_rule_set
    _clean_rule_set = None
    _clean_rules = ()


def register_score_rule(
    pattern: str, weight: float, *, warning: str | None = None
) -> None:
    """Adjust the score of chunks matching ``pattern`` by ``weight`` (in [-1, 1]).

    Use a negative weight to penalize boilerplate the built-in scorer misses (for example
    non-English navigation text) and ``warning`` to label matching chunks.

    The registry is process-wide: it applies to every ``Pipeline`` in this process
    and is not saved by ``Pipeline.to_config()``.
    """
    global _score_rules
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a string.")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError("weight must be a number.")
    if not -1 <= weight <= 1 or weight == 0:
        raise ValueError("weight must be non-zero and between -1 and 1.")
    if warning is not None and not isinstance(warning, str):
        raise TypeError("warning must be a string or None.")
    rules = (
        *(_score_rules[1] if _score_rules else ()),
        (pattern, float(weight), warning),
    )
    _score_rules = (_core.PatternSet([rule[0] for rule in rules]), rules)


def clear_score_rules() -> None:
    """Remove all registered regex score rules."""
    global _score_rules
    _score_rules = None


# --- Custom scorers (Python functions) ---

# One immutable snapshot, replaced whole on register/clear like the rule registries.
_custom_scorers: tuple[tuple[str, float, Callable[[str], float]], ...] = ()


def register_scorer(name: str, *, weight: float = 0.1) -> Callable[[Scorer], Scorer]:
    """Decorator to register a custom scoring function.

    The function must accept a chunk string and return a float in [0.0, 1.0].
    The weight determines how much this scorer contributes to the final blended score.
    Rust-computed base score is weighted at (1 - sum_of_custom_weights).

    The registry is process-wide: it applies to every ``Pipeline`` in this process
    and is not saved by ``Pipeline.to_config()``.
    """
    if not 0 < weight <= 1:
        raise ValueError("weight must be between 0 (exclusive) and 1 (inclusive)")

    def decorator(fn: Scorer) -> Scorer:
        global _custom_scorers
        if not callable(fn):
            raise TypeError("scorer must be callable")
        _custom_scorers = (*_custom_scorers, (name, weight, fn))
        return fn

    return decorator


def clear_scorers() -> None:
    """Remove all registered custom scorers."""
    global _custom_scorers
    _custom_scorers = ()


def _active_registrations(*, clean: bool, score: bool) -> list[str]:
    """Names of the process-wide registries in use that affect a pipeline's output."""
    active = []
    if clean and _clean_rules:
        active.append("register_cleaner")
    if score and _score_rules:
        active.append("register_score_rule")
    if score and _custom_scorers:
        active.append("register_scorer")
    return active


def clean_text(text: str, *, preserve_structure: bool = False) -> str:
    """Clean raw text or simple HTML into normalized text.

    With ``preserve_structure=True`` line and paragraph breaks are kept (HTML block
    tags become paragraph breaks) so structure-aware chunking can use them.
    """
    if not isinstance(text, str):
        raise TypeError("clean_text() expects a string.")
    if not isinstance(preserve_structure, bool):
        raise TypeError("preserve_structure must be a boolean.")

    native = _core.clean_text_structured if preserve_structure else _core.clean_text
    result = _native_text_call(native, text, context="clean_text")
    # Decode entities and apply NFKC only after tags are stripped: escaped markup survives
    # as text, full-width brackets cannot form tags, and scripts and markup (most of a
    # typical web page) are not normalized.
    normalized = _unescape_if_needed(result)
    if not normalized.isascii():
        normalized = _nfkc_outside_fence_marks(normalized)
    renormalize = (
        _core.normalize_structure if preserve_structure else _core.normalize_whitespace
    )
    if normalized != result:
        result = renormalize(normalized)

    rule_set = _clean_rule_set
    if rule_set is not None:
        ruled = rule_set.apply(result)
        # Removing text can leave doubled or edge whitespace; tidy it like built-in cleaning.
        if ruled is not result:
            result = renormalize(ruled)

    return result


_SURROGATE = re.compile("[\ud800-\udfff]")
# The only characters NFKC maps to "`" or "~" (Greek varia, full-width grave and
# tilde). They stay as they are: normalizing them after cleaning could open or close
# a code fence the cleaner has already sized.
_FENCE_LOOKALIKES = re.compile("([\u1fef\uff40\uff5e])")


def _nfkc_outside_fence_marks(text: str) -> str:
    if not _FENCE_LOOKALIKES.search(text):
        return unicodedata.normalize("NFKC", text)
    parts = _FENCE_LOOKALIKES.split(text)
    # re.split with a group alternates text and separators: normalize only the text.
    return "".join(
        part if index % 2 else unicodedata.normalize("NFKC", part)
        for index, part in enumerate(parts)
    )


def _native_text_call(fn, text: str, *args, context: str):
    """``_native_call(fn, text, *args)``, retried with lone surrogates (e.g. from
    ``surrogateescape`` decoding) replaced by U+FFFD if Rust rejects them.

    Rust strings must be valid UTF-8. One code point stays one code point, so offsets
    hold. Retrying instead of checking first keeps the common case free.
    """
    try:
        return _native_call(fn, text, *args, context=context)
    except PreembedError as error:
        if not isinstance(error.__cause__, UnicodeEncodeError):
            raise
    return _native_call(fn, _SURROGATE.sub("\ufffd", text), *args, context=context)


def _unescape_if_needed(text: str) -> str:
    return html.unescape(text) if "&" in text else text


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    preserve_headings: bool = True,
    *,
    mode: str = "word",
    tokenizer: Tokenizer | None = None,
) -> list[str]:
    """Split text into LLM-ready chunks.

    ``mode="word"`` (default) packs words up to ``chunk_size``; ``"token"`` measures the
    budget with ``tokenizer``; ``"semantic"`` measures it in words but splits paragraphs,
    then sentences, then words only as needed and overlaps whole trailing units.
    """
    spans = chunk_spans(
        text, chunk_size, overlap, preserve_headings, mode=mode, tokenizer=tokenizer
    )
    return [text[start:end] for start, end in spans]


def chunk_spans(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    preserve_headings: bool = True,
    *,
    mode: str = "word",
    tokenizer: Tokenizer | None = None,
) -> list[tuple[int, int]]:
    """Return ``(start, end)`` offsets of the chunks ``chunk_text`` produces."""
    _validate_chunk_config(text, chunk_size, overlap)
    if not isinstance(preserve_headings, bool):
        raise TypeError("preserve_headings must be a boolean.")
    if mode not in {"word", "token", "semantic"}:
        raise ValueError("mode must be 'word', 'token', or 'semantic'.")
    if mode == "token":
        if tokenizer is None or not callable(tokenizer):
            raise TypeError("token mode requires a callable tokenizer.")
        return _chunk_spans_by_tokens(
            text, chunk_size, overlap, preserve_headings, tokenizer
        )

    return _native_text_call(
        _core.chunk_text_spans,
        text,
        chunk_size,
        overlap,
        preserve_headings,
        mode == "semantic",
        context="chunk_text",
    )


def _validate_chunk_config(text: str, chunk_size: int, overlap: int) -> None:
    if not isinstance(text, str):
        raise TypeError("chunk_text() expects a string.")
    for name, value in (("chunk_size", chunk_size), ("overlap", overlap)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    _validate_chunk_size_limit(chunk_size)
    if overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")


def _validate_chunk_size_limit(chunk_size: int) -> None:
    # The native core takes sizes as machine-sized unsigned integers.
    if chunk_size > sys.maxsize:
        raise ValueError(f"chunk_size must be at most {sys.maxsize}.")


# --- Token-mode chunking (Python, uses caller's tokenizer) ---
#
# Mirrors the Rust word chunker: words are (start, end) character spans into the text being
# chunked (the cleaned text in a Pipeline) and every chunk is an exact slice of it, so token budgets apply to the text actually emitted.

_Span = tuple[int, int]
_WORD = re.compile(r"\S+")


def _split_structural_units(text: str, preserve_headings: bool) -> list[_Span]:
    units: list[_Span] = []
    current: _Span | None = None
    fence: tuple[str, int] | None = None
    line_start = 0

    for raw_line in text.split("\n"):
        line = (line_start, line_start + len(raw_line.rstrip("\r")))
        stripped = raw_line.strip()
        line_start += len(raw_line) + 1

        if fence is not None:
            current = line if current is None else (current[0], line[1])
            if _closes_fence(stripped, *fence):
                fence = None
                units.append(current)
                current = None
            continue

        opened = _fence_open(stripped)
        if opened is not None:
            current = line if current is None else (current[0], line[1])
            fence = opened
            continue

        if not stripped:
            if current is not None:
                units.append(current)
                current = None
            continue

        if preserve_headings and stripped.startswith("#") and current is not None:
            units.append(current)
            current = None

        current = line if current is None else (current[0], line[1])

    if current is not None:
        units.append(current)
    return units


def _structural_units(text: str, preserve_headings: bool) -> list[_Span]:
    """Structural units, each heading-only unit joined to the unit after it."""
    units = _split_structural_units(text, preserve_headings)
    if not preserve_headings:
        return units
    joined: list[_Span] = []
    headings: _Span | None = None
    for start, end in units:
        piece = text[start:end]
        if piece.lstrip().startswith("#") and "\n" not in piece:
            headings = (start, end) if headings is None else (headings[0], end)
        else:
            joined.append((start if headings is None else headings[0], end))
            headings = None
    if headings is not None:
        joined.append(headings)
    return joined


def _heading_prefix_end(text: str, start: int, end: int) -> int | None:
    """End of the heading lines (and blank lines between them) opening the span."""
    heading_end = None
    position = start
    while position < end:
        line_end = text.find("\n", position, end)
        line_end = end if line_end < 0 else line_end
        line = text[position:line_end]
        if line.lstrip().startswith("#"):
            heading_end = line_end
        elif line.strip():
            break
        position = line_end + 1
    return heading_end


def _fence_open(line: str) -> tuple[str, int] | None:
    """Marker and length of a code fence opened by this stripped line."""
    if line[:1] not in ("`", "~"):
        return None
    length = len(line) - len(line.lstrip(line[0]))
    # A backtick fence's info string cannot contain backticks (``` `x` ``` is inline code).
    if length < 3 or (line[0] == "`" and "`" in line[length:]):
        return None
    return (line[0], length)


def _closes_fence(line: str, marker: str, length: int) -> bool:
    return len(line) >= length and line == marker * len(line)


def _code_lines(text: str, unit: _Span, headings: bool) -> list[_Span] | None:
    """Non-blank lines of a unit containing a code fence, with fences joined to code.

    Opening fences join the line after them and closing fences the line before, so no
    piece is a bare fence. With ``headings``, opening heading lines join the first code
    piece too. None when the unit has no fence or only one line.
    """
    lines: list[tuple[_Span, str]] = []
    fence: tuple[str, int] | None = None
    position = unit[0]
    for raw_line in text[unit[0] : unit[1]].split("\n"):
        line_end = position + len(raw_line.rstrip("\r"))
        stripped = text[position:line_end].strip()
        if stripped:
            if fence is not None and _closes_fence(stripped, *fence):
                fence, kind = None, "close"
            elif fence is None and (opened := _fence_open(stripped)) is not None:
                fence, kind = opened, "open"
            else:
                kind = "line"
            lines.append(((position, line_end), kind))
        position += len(raw_line) + 1
    if len(lines) < 2 or all(kind == "line" for _, kind in lines):
        return None

    merged: list[_Span] = []
    carry: int | None = None
    for (line_start, line_end), kind in lines:
        if kind == "open":
            carry = line_start if carry is None else carry
        elif kind == "close" and carry is None and merged:
            merged[-1] = (merged[-1][0], line_end)
        else:
            merged.append((line_start if carry is None else carry, line_end))
            carry = None
    if carry is not None:
        # A trailing unclosed opening fence has no code after it.
        if not merged:
            return None
        merged[-1] = (merged[-1][0], unit[1])
    # Nested fences (a ```` block showing a ``` example) can leave pieces that hold only
    # delimiters; join them to the following piece if first, otherwise the previous one.
    index = 0
    while index < len(merged) and len(merged) > 1:
        if not _only_fences(text[merged[index][0] : merged[index][1]]):
            index += 1
        elif index == 0:
            merged[1] = (merged[0][0], merged[1][1])
            del merged[0]
        else:
            merged[index - 1] = (merged[index - 1][0], merged[index][1])
            del merged[index]
    heading_end = _heading_prefix_end(text, *unit) if headings else None
    if heading_end is not None:
        count = sum(1 for _, end in merged if end <= heading_end)
        if 0 < count < len(merged):
            merged[: count + 1] = [(merged[0][0], merged[count][1])]
    return merged if len(merged) > 1 else None


def _only_fences(piece: str) -> bool:
    """Whether every non-blank line is a code fence delimiter."""
    lines = [line.strip() for line in piece.splitlines() if line.strip()]
    return all(
        _fence_open(line) is not None or (len(line) >= 3 and set(line) <= {"`", "~"})
        for line in lines
    )


def _whole_line_tail(
    words: list[_Span],
    units: list[tuple[int, bool]],
    cut: int,
    following: list[_Span],
    chunk_size: int,
    overlap: int,
    budget: _TokenBudget,
    *,
    headings: bool,
) -> tuple[list[_Span], list[tuple[int, bool]]]:
    """Overlap tail ``words[cut:]``, moved forward if it would start inside a code line
    or, with ``headings``, inside a heading line.

    The tail must fit ``overlap`` on its own and ``chunk_size`` with ``following``;
    whole units are dropped from its front until both hold.
    """
    starts = [start for start, _ in units]
    index = bisect_right(starts, cut) - 1
    if index >= 0 and starts[index] != cut and units[index][1]:
        cut = starts[index + 1] if index + 1 < len(starts) else len(words)
    elif headings and index >= 0 and starts[index] != cut:
        heading_end = _heading_prefix_end(
            budget.text, words[starts[index]][0], len(budget.text)
        )
        while heading_end is not None and cut < len(words):
            if words[cut][0] >= heading_end:
                break
            cut += 1
    # A shorter tail can tokenize to more tokens on its own, and offset estimates can
    # undercount, so check exactly.
    while cut < len(words) and (
        budget.exact(words[cut:]) > overlap
        or budget.exact(words[cut:] + following) > chunk_size
    ):
        next_unit = bisect_right(starts, cut)
        cut = starts[next_unit] if next_unit < len(starts) else len(words)
    tail = words[cut:]
    tail_units = [(start - cut, is_code) for start, is_code in units if start >= cut]
    if tail and (not tail_units or tail_units[0][0] != 0):
        tail_units.insert(0, (0, False))
    return tail, tail_units


class _TokenBudget:
    """Counts tokens for spans of one source text with a caller-supplied tokenizer.

    With token offsets for the whole text, ``count`` estimates a span's tokens from the
    offsets (tokens overlapping the span) without calling the tokenizer; ``exact``
    always re-tokenizes. Without offsets both are exact.
    """

    __slots__ = ("ends", "starts", "text", "tokenizer")

    def __init__(self, text: str, tokenizer: Tokenizer) -> None:
        self.text = text
        self.tokenizer = tokenizer
        offsets = _token_offsets(text, tokenizer)
        self.starts, self.ends = offsets if offsets else ([], [])

    @property
    def has_offsets(self) -> bool:
        return bool(self.starts)

    def slice(self, words: list[_Span]) -> str:
        return self.text[words[0][0] : words[-1][1]] if words else ""

    def count(self, words: list[_Span]) -> int:
        if not words:
            return 0
        if self.has_offsets:
            return self._overlapping(words[0][0], words[-1][1])
        return _token_count(self.slice(words), self.tokenizer)

    def exact(self, words: list[_Span]) -> int:
        return _token_count(self.slice(words), self.tokenizer) if words else 0

    def count_range(self, start: int, end: int) -> int:
        if self.has_offsets:
            return self._overlapping(start, end)
        return _token_count(self.text[start:end], self.tokenizer)

    def _overlapping(self, start: int, end: int) -> int:
        # Tokens that start before `end` minus tokens that ended by `start`.
        return bisect_left(self.starts, end) - bisect_right(self.ends, start)


def _token_offsets(
    text: str, tokenizer: Tokenizer
) -> tuple[list[int], list[int]] | None:
    """Sorted token start/end offsets for ``text``, or None if unavailable."""
    if not text:
        return None
    token_spans = getattr(tokenizer, "token_spans", None)
    spans: list[tuple[int, int]] | None
    if callable(token_spans):
        spans = [(int(start), int(end)) for start, end in token_spans(text)]
    else:
        spans = _tiktoken_spans(text, tokenizer)
    if not spans:
        return None
    starts = [start for start, _ in spans]
    ends = [end for _, end in spans]
    if starts != sorted(starts) or ends != sorted(ends):
        return None
    return starts, ends


_TIKTOKEN_TOKEN_LENGTHS: dict[tuple[str, int], list[int]] = {}


def _tiktoken_token_lengths(encoding: Any) -> list[int]:
    """Byte length of every token id, built once per encoding (ids without bytes: 0)."""
    key = (encoding.name, encoding.n_vocab)
    table = _TIKTOKEN_TOKEN_LENGTHS.get(key)
    if table is None:
        table = []
        for token in range(encoding.n_vocab):
            try:
                table.append(len(encoding.decode_single_token_bytes(token)))
            except KeyError:
                table.append(0)
        _TIKTOKEN_TOKEN_LENGTHS[key] = table
    return table


def _tiktoken_spans(text: str, tokenizer: Tokenizer) -> list[tuple[int, int]] | None:
    # Bound tiktoken methods (enc.encode / enc.encode_ordinary) expose their Encoding.
    encoding = getattr(tokenizer, "__self__", None)
    if encoding is None or not type(encoding).__module__.startswith("tiktoken"):
        return None
    try:
        text_bytes = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        # Lone surrogates: tiktoken replaces them, so byte offsets would not line up.
        return None
    tokens: list[Any] = list(tokenizer(text))
    if not tokens:
        return None
    # Token byte lengths give byte offsets in C; tiktoken's decode_with_offsets loops in
    # Python per token and dominated token-mode time.
    lengths = _tiktoken_token_lengths(encoding)
    try:
        token_lengths = list(map(lengths.__getitem__, tokens))
    except (IndexError, TypeError):
        token_lengths = list(map(len, encoding.decode_tokens_bytes(tokens)))
    byte_starts = [0, *accumulate(token_lengths)]
    if byte_starts[-1] != text_bytes:
        return None
    if text.isascii():
        starts = byte_starts[:-1]
    else:
        # A token starting inside a multi-byte character maps to that character's start.
        char_byte_ends = list(accumulate(len(ch.encode("utf-8")) for ch in text))
        starts = [bisect_right(char_byte_ends, byte) for byte in byte_starts[:-1]]
    return list(zip(starts, [*starts[1:], len(text)], strict=True))


def _chunk_spans_by_tokens(
    text: str,
    chunk_size: int,
    overlap: int,
    preserve_headings: bool,
    tokenizer: Tokenizer,
) -> list[_Span]:
    budget = _TokenBudget(text, tokenizer)
    # Unit counts are added incrementally; exact re-tokenization happens only near the
    # budget, and every emitted chunk is verified exactly before it is kept.
    slack = max(4, chunk_size // 32)
    chunks: list[_Span] = []
    current: list[_Span] = []
    # (index into current where a unit starts, whether it is a code line)
    current_units: list[tuple[int, bool]] = []
    current_count = 0
    # Set when `current` gave units back to `pending`: the next unit then ends the chunk
    # rather than being re-added on the same (too low) estimate.
    sealed = False

    pending = [
        (start, end, False)
        for start, end in reversed(_structural_units(text, preserve_headings))
    ]

    def heading_end(start: int, end: int) -> int | None:
        return _heading_prefix_end(text, start, end) if preserve_headings else None

    def flush(retry: tuple[int, int, bool] | None) -> bool:
        """Emit ``current``, the only way a packed chunk is emitted.

        If ``current`` exceeds the budget once tokenized exactly, its trailing units go
        back to ``pending`` after ``retry`` (the work that caused the flush) and this
        returns False so the caller retries; the chunk then ends on a unit boundary, so
        a heading stays with its body. Otherwise ``current`` is emitted, left for the
        caller to refill, and this returns True.
        """
        nonlocal sealed
        if not current:
            return True
        if retry is not None:
            pending.append(retry)
        if _return_trailing_units(current, current_units, pending, chunk_size, budget):
            sealed = True
            return False
        if retry is not None:
            pending.pop()
        sealed = False
        if len(current_units) > 1:
            # _return_trailing_units already verified that it fits.
            chunks.append((current[0][0], current[-1][1]))
        else:
            _emit_token_chunk(
                chunks,
                current,
                chunk_size,
                overlap,
                budget,
                heading_end(current[0][0], current[-1][1]),
            )
        return True

    while pending or current:
        if not pending:
            if flush(None):
                break
            continue
        unit = pending.pop()
        unit_start, unit_end, is_code_line = unit
        unit_words = [
            match.span() for match in _WORD.finditer(text, unit_start, unit_end)
        ]
        if not unit_words:
            continue
        if is_code_line:
            # Code lines start at the line start so chunks keep their indentation.
            unit_words[0] = (unit_start, unit_words[0][1])

        unit_count = budget.count(unit_words)
        if (
            unit_count <= chunk_size
            and budget.has_offsets
            and (
                "```" in text[unit_start:unit_end] or "~~~" in text[unit_start:unit_end]
            )
        ):
            # Offset estimates can undercount; decide line splitting of code exactly.
            unit_count = budget.exact(unit_words)
        if unit_count > chunk_size:
            # Oversized code is packed line by line instead of being cut mid-line.
            lines = _code_lines(text, (unit_start, unit_end), preserve_headings)
            if lines is not None:
                pending.extend((start, end, True) for start, end in reversed(lines))
                continue
            if not flush(unit):
                continue
            current, current_units, current_count = [], [], 0
            chunks.extend(
                _split_words_by_token_count(
                    unit_words,
                    chunk_size,
                    overlap,
                    budget,
                    heading_end(unit_start, unit_end),
                )
            )
            continue

        if not current:
            current, current_count = list(unit_words), unit_count
            current_units = [(0, is_code_line)]
            continue

        if not sealed:
            estimate = current_count + budget.count_range(current[-1][1], unit_end)
            if (
                estimate <= chunk_size - slack
                or (estimate := budget.count(current + unit_words)) <= chunk_size
            ):
                current_units.append((len(current), is_code_line))
                current.extend(unit_words)
                current_count = estimate
                continue

        if not flush(unit):
            continue
        tail = _trim_front(current, overlap, budget)
        tail = _fit_overlap(tail, unit_words, chunk_size, overlap, budget)
        current, current_units = _whole_line_tail(
            current,
            current_units,
            len(current) - len(tail),
            unit_words,
            chunk_size,
            overlap,
            budget,
            headings=preserve_headings,
        )
        current_units.append((len(current), is_code_line))
        current.extend(unit_words)
        current_count = budget.count(current)

    return chunks


def _return_trailing_units(
    current: list[_Span],
    current_units: list[tuple[int, bool]],
    pending: list[tuple[int, int, bool]],
    chunk_size: int,
    budget: _TokenBudget,
) -> bool:
    """Move trailing units of an over-budget chunk back to ``pending``.

    Offset estimates can undercount, so a chunk can exceed the budget once tokenized
    exactly. Dropping whole units keeps it ending on a unit boundary instead of being
    cut between words (which could leave a heading at its end). Returns whether any
    unit moved.
    """
    moved = False
    while len(current_units) > 1 and budget.exact(current) > chunk_size:
        start, is_code_line = current_units.pop()
        pending.append((current[start][0], current[-1][1], is_code_line))
        del current[start:]
        moved = True
    return moved


def _emit_token_chunk(
    chunks: list[_Span],
    words: list[_Span],
    chunk_size: int,
    overlap: int,
    budget: _TokenBudget,
    heading_end: int | None = None,
) -> None:
    if not words:
        return
    if budget.exact(words) <= chunk_size:
        chunks.append((words[0][0], words[-1][1]))
    else:
        chunks.extend(
            _split_words_by_token_count(words, chunk_size, overlap, budget, heading_end)
        )


def _split_words_by_token_count(
    words: list[_Span],
    chunk_size: int,
    overlap: int,
    budget: _TokenBudget,
    heading_end: int | None = None,
) -> list[_Span]:
    """Chunks of ``words`` cut between words; ``heading_end`` (the end of heading lines
    opening the words) keeps that heading from filling a chunk on its own."""
    # Binary searches keep tokenizer calls near O(log n) per chunk instead of per word.
    words = list(words)
    chunks: list[_Span] = []
    start = 0

    while start < len(words):
        if budget.exact([words[start]]) > chunk_size:
            words[start : start + 1] = _split_oversized_word(
                words[start], chunk_size, budget
            )
        # A non-empty word is at least one token, so a chunk never spans more words
        # than chunk_size; capping the window keeps each probe bounded.
        low, high = start + 1, min(len(words), start + chunk_size)
        while low < high:
            middle = (low + high + 1) // 2
            if budget.count(words[start:middle]) <= chunk_size:
                low = middle
            else:
                high = middle - 1
        end = low
        if budget.has_offsets and budget.exact(words[start:end]) > chunk_size:
            # The offset estimate was optimistic; settle this chunk with exact counts.
            low, high = start + 1, end - 1
            while low < high:
                middle = (low + high + 1) // 2
                if budget.exact(words[start:middle]) <= chunk_size:
                    low = middle
                else:
                    high = middle - 1
            end = low
        if (
            heading_end is not None
            and end < len(words)
            and words[end - 1][1] <= heading_end
        ):
            end = _join_heading_to_body(words, start, end, chunk_size, budget)

        # Trailing code fences must not form a chunk on their own: cut before the last
        # code word so they keep it company.
        def is_fence(k: int) -> bool:
            return _fence_open(budget.text[words[k][0] : words[k][1]]) is not None

        if end < len(words) and all(is_fence(k) for k in range(end, len(words))):
            shorter = next(
                (k for k in range(end - 1, start, -1) if not is_fence(k)), None
            )
            # A shorter prefix can tokenize to more tokens, so only take a cut that
            # fits; the token budget wins over keeping the fence with code.
            while (
                shorter is not None
                and shorter - start > 1
                and budget.exact(words[start:shorter]) > chunk_size
            ):
                shorter -= 1
            if shorter is not None and budget.exact(words[start:shorter]) <= chunk_size:
                end = shorter
        chunks.append((words[start][0], words[end - 1][1]))
        if end == len(words):
            break

        tail = _trim_front(words[start + 1 : end], overlap, budget)
        fitted = _fit_overlap(tail, [words[end]], chunk_size, overlap, budget)
        start = end - len(fitted)

    return chunks


def _join_heading_to_body(
    words: list[_Span], start: int, end: int, chunk_size: int, budget: _TokenBudget
) -> int:
    """New chunk end after splitting ``words[end]``, the body word that did not fit
    after the heading ``words[start:end]``, so its first piece joins the heading.

    Returns ``end`` unchanged if not even one character fits.
    """
    word_start, word_end = words[end]
    low, high = word_start, word_end - 1
    while low < high:
        middle = (low + high + 1) // 2
        if budget.exact([(words[start][0], middle)]) <= chunk_size:
            low = middle
        else:
            high = middle - 1
    if low == word_start:
        return end
    words[end : end + 1] = [(word_start, low), (low, word_end)]
    return end + 1


def _fit_overlap(
    tail: list[_Span],
    following: list[_Span],
    chunk_size: int,
    overlap: int,
    budget: _TokenBudget,
) -> list[_Span]:
    """Shorten an overlap ``tail`` so it plus ``following`` fits in ``chunk_size``.

    Dropping leading words can make the remaining text tokenize to more tokens on its
    own, so a shortened tail is re-checked against the overlap limit.
    """
    fitted = _trim_front(tail, chunk_size, budget, extra=following)
    if len(fitted) < len(tail):
        while fitted and budget.exact(fitted) > overlap:
            fitted = fitted[1:]
    return fitted


def _trim_front(
    words: list[_Span],
    limit: int,
    budget: _TokenBudget,
    *,
    extra: list[_Span] | None = None,
) -> list[_Span]:
    """Longest suffix of ``words`` whose text, followed by ``extra``, fits in ``limit``."""
    extra = extra or []
    if limit == 0 and not extra:
        return []
    low, high = 0, len(words)
    while low < high:
        middle = (low + high) // 2
        if budget.count(words[middle:] + extra) <= limit:
            high = middle
        else:
            low = middle + 1
    if budget.has_offsets and not extra:
        # Overlap tails: offset estimates can undercount a suffix encoded on its own, so
        # confirm exactly, dropping leading words until it fits (usually 0-1 times).
        # Calls with `extra` size the next chunk, which is verified exactly when emitted.
        while low < len(words) and budget.exact(words[low:]) > limit:
            low += 1
    return words[low:]


def _split_oversized_word(
    word: _Span, chunk_size: int, budget: _TokenBudget
) -> list[_Span]:
    # Binary-search the longest prefix that fits; a single character is the minimum piece.
    pieces: list[_Span] = []
    start, end = word
    while start < end:
        low, high = start + 1, end
        while low < high:
            middle = (low + high + 1) // 2
            if budget.exact([(start, middle)]) <= chunk_size:
                low = middle
            else:
                high = middle - 1
        if budget.exact([(start, low)]) > chunk_size:
            raise ValueError(
                f"chunk_size={chunk_size} is smaller than the token count of a single "
                f"character ({budget.text[start:low]!r}); increase chunk_size."
            )
        pieces.append((start, low))
        start = low
    return pieces


def _token_count(text: str, tokenizer: Tokenizer) -> int:
    tokens = tokenizer(text)
    # A Hugging Face tokenizer object returns a BatchEncoding mapping, whose length is
    # its number of keys, not tokens.
    if isinstance(tokens, Mapping):
        raise TypeError(
            "tokenizer returned a mapping, not a sequence of tokens; for a Hugging "
            "Face tokenizer pass hf_tokenizer.tokenize or "
            "lambda s: hf_tokenizer.encode(s, add_special_tokens=False)."
        )
    try:
        return len(list(tokens))
    except TypeError as error:
        raise TypeError("tokenizer must return an iterable of tokens.") from error


# --- Dedupe ---


@overload
def dedupe_chunks(
    chunks: Iterable[str],
    *,
    return_stats: Literal[False] = False,
    near_duplicate_threshold: float = 0.9,
    exact: bool = True,
    normalized: bool = True,
    near_duplicates: bool = True,
) -> list[str]: ...


@overload
def dedupe_chunks(
    chunks: Iterable[str],
    *,
    return_stats: Literal[True],
    near_duplicate_threshold: float = 0.9,
    exact: bool = True,
    normalized: bool = True,
    near_duplicates: bool = True,
) -> DedupeResult: ...


@overload
def dedupe_chunks(
    chunks: Iterable[str],
    *,
    return_stats: bool,
    near_duplicate_threshold: float = 0.9,
    exact: bool = True,
    normalized: bool = True,
    near_duplicates: bool = True,
) -> list[str] | DedupeResult: ...


def dedupe_chunks(
    chunks: Iterable[str],
    *,
    return_stats: bool = False,
    near_duplicate_threshold: float = 0.9,
    exact: bool = True,
    normalized: bool = True,
    near_duplicates: bool = True,
) -> list[str] | DedupeResult:
    """Remove duplicate and near-duplicate chunks."""
    chunk_texts = _validate_chunk_iterable(chunks, "dedupe_chunks")
    _validate_threshold(near_duplicate_threshold)
    for name, value in {
        "exact": exact,
        "normalized": normalized,
        "near_duplicates": near_duplicates,
    }.items():
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")

    result = _native_call(
        _core.dedupe_chunks,
        chunk_texts,
        near_duplicate_threshold,
        exact,
        normalized,
        near_duplicates,
        context="dedupe_chunks",
    )

    if not return_stats:
        return result["retained_chunks"]

    return DedupeResult(
        retained_chunks=result["retained_chunks"],
        removed_chunks=result["removed_chunks"],
        duplicate_count=result["duplicate_count"],
        duplicate_ratio=result["duplicate_ratio"],
        duplicate_groups=result["duplicate_groups"],
        duplicate_metadata=result["duplicate_metadata"],
        retained_indices=result["retained_indices"],
    )


def _validate_threshold(threshold: object) -> None:
    """The one near_duplicate_threshold contract: a number in (0, 1]."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("near_duplicate_threshold must be a number.")
    # Written so NaN fails too: every comparison with NaN is False.
    if not 0 < threshold <= 1:
        raise ValueError(
            f"near_duplicate_threshold must be in (0, 1], got {threshold!r}."
        )


def _validate_chunk_iterable(chunks, function_name: str) -> list[str]:
    if isinstance(chunks, str) or not isinstance(chunks, Iterable):
        raise TypeError(f"{function_name}() expects an iterable of chunk strings.")

    chunk_texts = list(chunks)
    for chunk in chunk_texts:
        if not isinstance(chunk, str):
            raise TypeError(f"{function_name}() expects chunk strings.")

    return chunk_texts


# --- Score ---


def score_chunks(
    chunks: Iterable[str],
    *,
    tokenizer: Tokenizer | None = None,
    config: ScoreConfig | None = None,
) -> list[Chunk]:
    """Score chunk quality and attach warning labels.

    ``Chunk.tokens`` is a whitespace word count unless ``tokenizer`` is given, in which
    case it is the tokenizer's token count. ``config`` tunes the built-in scorer; the
    default reproduces the standard scores.
    """
    chunk_texts = _validate_chunk_iterable(chunks, "score_chunks")
    if tokenizer is not None and not callable(tokenizer):
        raise TypeError("tokenizer must be callable.")
    if config is not None and not isinstance(config, ScoreConfig):
        raise TypeError("config must be a ScoreConfig.")
    return _score(chunk_texts, tokenizer, config)[0]


def _score(
    chunk_texts: list[str],
    tokenizer: Tokenizer | None,
    config: ScoreConfig | None,
    duplicates: _core.DuplicateCounts | None = None,
) -> tuple[list[Chunk], list[int]]:
    """Scored chunks and each chunk's ``str.split()`` word count.

    ``duplicates`` carries the ``duplicate_likelihood`` counts across calls.
    """
    params = asdict(config) if config is not None else None
    rows = _native_call(
        _core.score_chunks, chunk_texts, params, duplicates, context="score_chunks"
    )
    # Chunk text is the caller's string; the native call returns only the scores.
    scored = [
        Chunk(text=text, tokens=tokens, score=score, warnings=warnings)
        for text, (tokens, score, warnings, _) in zip(chunk_texts, rows, strict=True)
    ]
    words = [row[3] for row in rows]

    if tokenizer is not None:
        for chunk in scored:
            chunk.tokens = _token_count(chunk.text, tokenizer)
    scorers = _custom_scorers
    if scorers:
        _blend_custom_scorers(scored, scorers)
    score_rules = _score_rules
    if score_rules is not None and scored:
        patterns, rules = score_rules
        _apply_score_rules(scored, patterns.matches(chunk_texts), rules)

    return scored, words


def _blend_custom_scorers(
    scored: list[Chunk],
    scorers: tuple[tuple[str, float, Callable[[str], float]], ...],
) -> None:
    # Weights above 1 in total are scaled down proportionally so each scorer keeps its share.
    total_custom_weight = sum(weight for _, weight, _ in scorers)
    scale = 1.0 / total_custom_weight if total_custom_weight > 1 else 1.0
    base_weight = max(0.0, 1.0 - total_custom_weight * scale)
    failed: set[int] = set()

    for chunk in scored:
        custom_total = 0.0
        for index, (name, weight, fn) in enumerate(scorers):
            try:
                value = max(0.0, min(1.0, float(fn(chunk.text))))
            except Exception as error:
                value = 0.5  # neutral on error
                if index not in failed:
                    failed.add(index)
                    warnings.warn(
                        f"custom scorer {name!r} raised {type(error).__name__}: "
                        f"{error}; its failing chunks score a neutral 0.5",
                        UserWarning,
                        stacklevel=2,
                    )
            custom_total += weight * scale * value
        blended = base_weight * (chunk.score or 0.0) + custom_total
        chunk.score = round(max(0.0, min(1.0, blended)), 3)


def _apply_score_rules(
    scored: list[Chunk],
    matches: list[list[int]],
    rules: tuple[tuple[str, float, str | None], ...],
) -> None:
    for chunk, matched in zip(scored, matches, strict=True):
        if not matched:
            continue
        adjustment = sum(rules[index][1] for index in matched)
        chunk.score = round(max(0.0, min(1.0, (chunk.score or 0.0) + adjustment)), 3)
        for index in matched:
            warning = rules[index][2]
            if warning and warning not in chunk.warnings:
                chunk.warnings.append(warning)
