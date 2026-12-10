"""Property-based tests using Hypothesis."""

from __future__ import annotations

import time

from hypothesis import given, settings, assume
from hypothesis import strategies as st

from preembed import chunk_text, clean_text, dedupe_chunks, score_chunks


# --- clean_text ---


@given(text=st.text(min_size=0, max_size=5000))
@settings(max_examples=200)
def test_clean_text_never_crashes(text: str):
    result = clean_text(text)
    assert isinstance(result, str)


@given(text=st.text(min_size=1, max_size=5000))
@settings(max_examples=200)
def test_clean_text_no_script_tags(text: str):
    result = clean_text(f"<script>{text}</script>")
    assert "<script>" not in result.lower()


# --- chunk_text ---


@given(
    text=st.text(
        min_size=1,
        max_size=3000,
        alphabet=st.characters(whitelist_categories=("L", "N", "Z")),
    ),
    chunk_size=st.integers(min_value=1, max_value=500),
    overlap=st.integers(min_value=0, max_value=499),
)
@settings(max_examples=200)
def test_chunk_size_invariant(text: str, chunk_size: int, overlap: int):
    assume(overlap < chunk_size)
    assume(len(text.split()) > 0)

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    assert isinstance(chunks, list)
    for chunk in chunks:
        assert isinstance(chunk, str)
        word_count = len(chunk.split())
        assert word_count <= chunk_size, (
            f"chunk has {word_count} words, max {chunk_size}"
        )


@given(
    text=st.text(
        min_size=10,
        max_size=2000,
        alphabet=st.characters(whitelist_categories=("L", "N", "Z")),
    ),
    chunk_size=st.integers(min_value=5, max_value=200),
)
@settings(max_examples=100)
def test_chunk_text_covers_all_words(text: str, chunk_size: int):
    assume(len(text.split()) > 0)
    overlap = min(chunk_size - 1, max(0, chunk_size // 4))

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    original_words = set(text.split())
    chunk_words = set()
    for chunk in chunks:
        chunk_words.update(chunk.split())

    # Every word in the original should appear in at least one chunk.
    assert original_words <= chunk_words


# --- dedupe_chunks ---


@given(
    chunks=st.lists(st.text(min_size=1, max_size=200), min_size=0, max_size=50),
)
@settings(max_examples=200)
def test_dedupe_never_adds_chunks(chunks: list[str]):
    result = dedupe_chunks(chunks)
    assert len(result) <= len(chunks)


@given(
    chunks=st.lists(st.text(min_size=1, max_size=200), min_size=1, max_size=50),
)
@settings(max_examples=200)
def test_dedupe_retains_are_subset(chunks: list[str]):
    retained = dedupe_chunks(chunks)
    for chunk in retained:
        assert chunk in chunks


# --- score_chunks ---


@given(
    chunks=st.lists(st.text(min_size=1, max_size=500), min_size=1, max_size=30),
)
@settings(max_examples=200)
def test_score_always_in_range(chunks: list[str]):
    scored = score_chunks(chunks)
    assert len(scored) == len(chunks)
    for chunk in scored:
        assert 0.0 <= chunk.score <= 1.0
        assert chunk.tokens >= 0
        assert isinstance(chunk.warnings, list)


_STRUCTURED_TEXT = st.lists(
    st.text(
        alphabet=st.sampled_from("abc xyz\t#`\n"),
        min_size=1,
        max_size=40,
    ),
    min_size=1,
    max_size=15,
).map("\n".join)


@given(
    text=_STRUCTURED_TEXT,
    chunk_size=st.integers(min_value=1, max_value=30),
    overlap=st.integers(min_value=0, max_value=29),
)
@settings(max_examples=200)
def test_word_chunks_are_source_slices(text: str, chunk_size: int, overlap: int):
    assume(overlap < chunk_size)

    for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
        assert chunk in text
        assert len(chunk.split()) <= chunk_size


@given(
    text=_STRUCTURED_TEXT,
    chunk_size=st.integers(min_value=2, max_value=60),
    overlap=st.integers(min_value=0, max_value=59),
)
@settings(max_examples=200)
def test_token_chunks_are_source_slices_within_budget(
    text: str, chunk_size: int, overlap: int
):
    assume(overlap < chunk_size)

    chunks = chunk_text(
        text, chunk_size=chunk_size, overlap=overlap, mode="token", tokenizer=list
    )

    for chunk in chunks:
        assert chunk in text
        assert len(chunk) <= chunk_size


@given(
    text=_STRUCTURED_TEXT,
    chunk_size=st.integers(min_value=2, max_value=60),
    overlap=st.integers(min_value=0, max_value=59),
    stride=st.integers(min_value=1, max_value=5),
)
@settings(max_examples=200)
def test_token_budget_holds_even_with_wrong_token_spans(
    text: str, chunk_size: int, overlap: int, stride: int
):
    assume(overlap < chunk_size)

    class WrongSpans:
        def __call__(self, value: str) -> list[str]:
            return list(value)

        def token_spans(self, value: str) -> list[tuple[int, int]]:
            return [
                (i, min(i + stride, len(value))) for i in range(0, len(value), stride)
            ]

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap,
        mode="token",
        tokenizer=WrongSpans(),
    )

    for chunk in chunks:
        assert chunk in text
        assert len(chunk) <= chunk_size


# --- adversarial HTML ---

# Generous: linear work on these inputs takes milliseconds, the quadratic paths this
# guards against took seconds to hours.
_TIME_BOUND = 2.0

# Caps one repeated fragment (an anchor can be 20,000 chars) so inputs stay small.
_MAX_REPEATED_CHARS = 200_000

_TAGS = st.sampled_from(
    ["div", "nav", "aside", "footer", "pre", "code", "script", "style", "p", "b", "a"]
)
_FRAGMENTS = st.one_of(
    _TAGS.map("<{}>".format),
    _TAGS.map("</{}>".format),
    _TAGS.map("<{} ".format),
    st.sampled_from(
        ["<!--", "-->", "<!", "<?", "<", ">", "`", "```\n", "&#96;", "&amp", "\n\n"]
    ),
    st.text(max_size=20),
    st.integers(0, 200).map(lambda n: f'<a href="{"x" * n * 100}">'),
    st.integers(0, 50).map(lambda n: "\ud800\udfff"[n % 2] * (n + 1)),
)
_ADVERSARIAL_HTML = st.one_of(
    st.lists(_FRAGMENTS, max_size=200).map("".join),
    # Deep nesting, and many copies of one unclosed fragment.
    st.tuples(_TAGS, st.integers(1, 5000)).map(
        lambda pair: f"<{pair[0]}>" * pair[1] + "x" + f"</{pair[0]}>" * pair[1]
    ),
    st.tuples(_FRAGMENTS, st.integers(1, 20000)).map(
        lambda pair: pair[0] * min(pair[1], _MAX_REPEATED_CHARS // max(len(pair[0]), 1))
    ),
)


@given(text=_ADVERSARIAL_HTML, preserve_structure=st.booleans())
@settings(max_examples=150, deadline=None)
def test_clean_text_handles_adversarial_html_quickly(
    text: str, preserve_structure: bool
):
    started = time.perf_counter()
    result = clean_text(text, preserve_structure=preserve_structure)
    assert time.perf_counter() - started < _TIME_BOUND
    assert isinstance(result, str)


@given(
    text=_ADVERSARIAL_HTML,
    chunk_size=st.integers(min_value=1, max_value=300),
    overlap=st.integers(min_value=0, max_value=299),
    preserve_headings=st.booleans(),
)
@settings(max_examples=150, deadline=None)
def test_chunk_text_handles_adversarial_html_quickly(
    text: str, chunk_size: int, overlap: int, preserve_headings: bool
):
    assume(overlap < chunk_size)
    started = time.perf_counter()
    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap,
        preserve_headings=preserve_headings,
    )
    assert time.perf_counter() - started < _TIME_BOUND
    for chunk in chunks:
        assert chunk in text


# --- fence detection parity ---

# Python's whitespace (incl. Unicode and U+001C..U+001F), non-whitespace look-alikes
# (U+200B, U+FEFF), fence characters, and some text.
_LINE_CHARS = st.text(
    alphabet=st.sampled_from(
        list("`~ \t\r\x0b\x0ca")
        + ["\x1c", "\x1f", "\x85", "\xa0", "\u2003", "\u3000", "\u200b", "\ufeff", "é"]
    ),
    max_size=4,
)
_FENCE_LINE = st.builds(
    lambda head, marker, count, tail: head + marker * count + tail,
    _LINE_CHARS,
    st.sampled_from("`~"),
    st.integers(min_value=0, max_value=5),
    _LINE_CHARS,
)


def _python_code_blocks(text: str) -> list[tuple[int, int, str]]:
    """``code_blocks`` rebuilt from the fence helpers token-mode chunking uses."""
    from preembed.text import _closes_fence, _fence_open

    blocks: list[tuple[int, int, str]] = []
    fence: tuple[str, int] | None = None
    content_start, language, position = 0, "", 0
    for line in text.split("\n"):
        line_end = position + len(line) + 1
        stripped = line.strip()
        if fence is None:
            if (opened := _fence_open(stripped)) is not None:
                fence, content_start = opened, line_end
                language = next(iter(stripped[opened[1] :].split()), "")
        elif _closes_fence(stripped, *fence):
            blocks.append((content_start, position, language))
            fence = None
        position = line_end
    if fence is not None:
        blocks.append((content_start, len(text), language))
    return blocks


@given(lines=st.lists(_FENCE_LINE, max_size=12))
@settings(max_examples=500)
def test_python_and_rust_fence_detection_agree(lines: list[str]):
    from preembed import preembed_core

    text = "\n".join(lines)
    assert [tuple(block) for block in preembed_core.code_blocks(text)] == (
        _python_code_blocks(text)
    )


_HEADING = st.lists(
    st.sampled_from(["Setup", "Usage", "Why?", "Notes."]), min_size=1, max_size=3
).map(lambda words: "## " + " ".join(words))
_PARAGRAPH = st.lists(
    st.sampled_from(["data", "model", "index", "query.", "cache", "Done!"]),
    min_size=1,
    max_size=25,
).map(" ".join)
_CODE = st.integers(min_value=1, max_value=12).map(
    lambda n: "```python\n" + "\n".join(f"x{i} = {i}" for i in range(n)) + "\n```"
)
_SECTIONS = st.lists(
    st.tuples(_HEADING, st.lists(_PARAGRAPH | _CODE, min_size=1, max_size=3)),
    min_size=1,
    max_size=6,
).map(
    lambda sections: "\n\n".join(
        "\n\n".join([heading, *blocks]) for heading, blocks in sections
    )
)


@given(
    text=_SECTIONS,
    chunk_size=st.integers(min_value=10, max_value=60),
    overlap=st.integers(min_value=0, max_value=59),
    mode=st.sampled_from(["word", "semantic", "token"]),
)
@settings(max_examples=300)
def test_no_chunk_but_the_last_ends_with_a_heading(
    text: str, chunk_size: int, overlap: int, mode: str
):
    assume(overlap < chunk_size)
    tokenizer = str.split if mode == "token" else None

    chunks = chunk_text(text, chunk_size, overlap, mode=mode, tokenizer=tokenizer)

    for chunk in chunks:
        assert chunk in text
    for chunk in chunks[:-1]:
        assert not chunk.splitlines()[-1].startswith("#"), chunks


class _StartSensitive:
    """One token per character, plus 5 when the text starts with "q"."""

    def __call__(self, text: str) -> list[str]:
        return list(text) + (["!"] * 5 if text.startswith("q") else [])

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text))]


_MIXED_BLOCK = st.one_of(
    st.sampled_from(["q", "qq a", "aaaa", "bbbbbbbbb"]),
    st.integers(min_value=15, max_value=80).map(lambda n: "z" * n),
    st.integers(min_value=15, max_value=80).map(lambda n: "q" * n),
    st.integers(min_value=1, max_value=4).map(
        lambda n: "```python\n" + "\n".join(f"x{i} = {i}" for i in range(n)) + "\n```"
    ),
)
_MIXED_SECTIONS = st.lists(
    st.tuples(
        st.sampled_from(["# h", "# long h", "## z"]),
        st.lists(_MIXED_BLOCK, min_size=1, max_size=3),
    ),
    min_size=1,
    max_size=5,
).map(
    lambda sections: "\n\n".join(
        "\n\n".join([heading, *blocks]) for heading, blocks in sections
    )
)


@given(
    text=_MIXED_SECTIONS,
    chunk_size=st.integers(min_value=26, max_value=60),
    overlap=st.integers(min_value=0, max_value=59),
    mode=st.sampled_from(["word", "semantic", "token", "start_sensitive"]),
)
@settings(max_examples=300)
def test_headings_stay_with_oversized_and_mixed_blocks(
    text: str, chunk_size: int, overlap: int, mode: str
):
    assume(overlap < chunk_size)
    tokenizer = {"token": list, "start_sensitive": _StartSensitive()}.get(mode)

    chunks = chunk_text(
        text,
        chunk_size,
        overlap,
        mode="token" if tokenizer else mode,
        tokenizer=tokenizer,
    )

    for chunk in chunks:
        assert chunk in text
        if tokenizer is not None:
            assert len(tokenizer(chunk)) <= chunk_size
    for chunk in chunks[:-1]:
        assert not chunk.splitlines()[-1].startswith("#"), chunks
