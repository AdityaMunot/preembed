"""Edge case tests for the public preembed primitives."""

from __future__ import annotations

from pathlib import Path

import pytest

from preembed import (
    Pipeline,
    chunk_spans,
    chunk_text,
    clean_text,
    dedupe_chunks,
    score_chunks,
)


def test_chunk_text_empty_returns_empty_list():
    assert chunk_text("") == []


def test_dedupe_chunks_empty_returns_empty_list():
    assert dedupe_chunks([]) == []


def test_score_chunks_empty_returns_empty_list():
    assert score_chunks([]) == []


def test_chunk_text_very_long_single_word():
    long_word = "a" * 20_000
    chunks = chunk_text(long_word, chunk_size=64, overlap=8)
    assert chunks
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_dedupe_all_identical_chunks_keeps_one():
    chunks = ["alpha beta gamma"] * 10
    result = dedupe_chunks(chunks, return_stats=True)
    assert len(result.retained_chunks) == 1
    assert result.duplicate_count == 9


def test_chunk_text_token_mode_tokenizer_returns_empty():
    chunks = chunk_text(
        "hello world",
        chunk_size=4,
        overlap=1,
        mode="token",
        tokenizer=lambda value: [],
    )
    assert chunks


def test_chunk_text_token_mode_requires_callable_tokenizer():
    with pytest.raises(TypeError):
        chunk_text(
            "hello", chunk_size=8, overlap=1, mode="token", tokenizer="not-callable"
        )


def test_chunk_text_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=4, overlap=4)


def test_dedupe_chunks_rejects_non_string_items():
    with pytest.raises(TypeError):
        dedupe_chunks(["ok", 42])


def test_dedupe_chunks_rejects_none_item():
    with pytest.raises(TypeError):
        dedupe_chunks(["ok", None])


def test_score_chunks_rejects_non_string_items():
    with pytest.raises(TypeError):
        score_chunks([42])


def test_pipeline_rejects_invalid_path_type():
    with pytest.raises(TypeError):
        Pipeline().run(123)  # type: ignore[arg-type]


def test_clean_text_handles_emoji_and_combining_marks():
    raw = "<p>café 🚀 \u202eRTL\u202c</p>"
    cleaned = clean_text(raw)
    assert "🚀" in cleaned
    assert "café" in cleaned


def test_clean_text_handles_zero_width_characters():
    cleaned = clean_text("hello\u200bworld")
    assert "hello" in cleaned and "world" in cleaned


@pytest.mark.parametrize(
    "threshold, error",
    [
        # 0 never meant "everything": pairs with Jaccard 0 were never compared.
        (0, ValueError),
        (0.0, ValueError),
        (-0.1, ValueError),
        (float("nan"), ValueError),
        (True, TypeError),
        ("0.5", TypeError),
    ],
)
def test_dedupe_chunks_threshold_must_be_a_number_in_zero_one(threshold, error):
    with pytest.raises(error, match="near_duplicate_threshold"):
        dedupe_chunks(["a", "b"], near_duplicate_threshold=threshold)


def test_dedupe_threshold_one_keeps_distinct():
    chunks = ["alpha beta gamma delta", "alpha beta gamma epsilon"]
    result = dedupe_chunks(chunks, near_duplicate_threshold=1.0, return_stats=True)
    assert len(result.retained_chunks) == 2


def test_dedupe_threshold_out_of_range_raises():
    with pytest.raises(ValueError):
        dedupe_chunks(["a"], near_duplicate_threshold=1.5)


# 27 words; the copy swaps the last two, so 23 of 27 word 3-shingles match (~0.85).
NEAR_WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray "
    "yankee zulu amber"
).split()
NEAR_COPY = " ".join([*NEAR_WORDS[:-2], "cobalt", "dune"])


def _dedupe_corpus(root: Path) -> Path:
    original = " ".join(NEAR_WORDS)
    docs = {
        "a.txt": original,
        "b.txt": original,  # exact
        "c.txt": original.upper(),  # normalized
        "d.txt": NEAR_COPY,  # near duplicate
    }
    for name, text in docs.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def _removed(pipeline: Pipeline, root: Path, streamed: bool) -> dict[str, str]:
    if streamed:
        batches = list(pipeline.stream(str(root), batch_size=1))
        duplicates = [d for batch in batches for d in batch.duplicates]
    else:
        duplicates = pipeline.run(str(root)).duplicates
    return {d.removed.source_document: d.kind for d in duplicates}


@pytest.mark.parametrize("streamed", [False, True], ids=["run", "stream"])
@pytest.mark.parametrize(
    "settings, near_removed",
    [
        ({"near_duplicate_threshold": 0.8}, True),
        ({"near_duplicate_threshold": 0.9}, False),
        ({"near_duplicate_threshold": 0.8, "near_duplicates": False}, False),
    ],
    ids=["threshold-0.8", "threshold-0.9", "near-off"],
)
def test_pipeline_near_duplicate_settings(tmp_path, settings, near_removed, streamed):
    pipeline = Pipeline(chunk_size=100, overlap=0, score=False, **settings)

    removed = _removed(pipeline, _dedupe_corpus(tmp_path), streamed)

    expected = {"b.txt": "exact", "c.txt": "normalized"}
    if near_removed:
        expected["d.txt"] = "near_duplicate"
    assert removed == expected


@pytest.mark.parametrize(
    "settings, error, message",
    [
        ({"near_duplicate_threshold": 0}, ValueError, "in \\(0, 1\\]"),
        ({"near_duplicate_threshold": 1.5}, ValueError, "in \\(0, 1\\]"),
        ({"near_duplicate_threshold": float("nan")}, ValueError, "in \\(0, 1\\]"),
        ({"near_duplicate_threshold": True}, TypeError, "must be a number"),
        ({"near_duplicate_threshold": "0.8"}, TypeError, "must be a number"),
        ({"near_duplicates": 1}, TypeError, "near_duplicates must be a boolean"),
    ],
)
def test_pipeline_rejects_bad_near_duplicate_settings(settings, error, message):
    with pytest.raises(error, match=message):
        Pipeline(**settings).run("some text")


def test_score_chunks_max_penalty_floors_at_zero():
    boilerplate = "home login contact privacy policy terms of service copyright"
    scored = score_chunks([boilerplate, boilerplate])
    assert scored[0].score >= 0.0


def test_pipeline_metadata_for_retained_duplicates_points_at_first_occurrence():
    result = Pipeline(chunk_size=1, overlap=0, score=False).run("A B A C")

    assert result.chunks == ["A", "B", "C"]
    assert [m.chunk_index for m in result.chunk_metadata] == [0, 1, 3]
    assert [(m.start_offset, m.end_offset) for m in result.chunk_metadata] == [
        (0, 1),
        (2, 3),
        (6, 7),
    ]


def test_save_report_creates_parent_dirs(tmp_path: Path):
    result = Pipeline().run("hello world " * 20)
    target = tmp_path / "nested" / "deeper" / "report.json"
    result.save_report(str(target))
    assert target.exists()


def test_chunk_text_with_long_token_overlap_still_terminates():
    chunks = chunk_text("word " * 200, chunk_size=10, overlap=9)
    assert chunks


def test_pipeline_keeps_code_indentation():
    source = "# Example\n\n```python\ndef f():\n    if x:\n        return 1\n```\n"

    [chunk] = Pipeline(chunk_size=50, overlap=0).run(source).chunks

    assert "def f():\n    if x:\n        return 1" in chunk


@pytest.mark.parametrize("mode", ["word", "token"])
def test_oversized_code_block_splits_on_lines_with_fences_attached(mode):
    lines = "\n".join(f"x{i} = {i}  # value" for i in range(40))
    source = f"Intro.\n\n```python\n{lines}\n```\n\nAfter."
    tokenizer = str.split if mode == "token" else None

    chunks = chunk_text(source, 12, 2, mode=mode, tokenizer=tokenizer)

    for chunk in chunks:
        assert not set(chunk.split()) <= {"```", "```python"}
        for line in chunk.splitlines():
            assert not line.startswith("x") or line.endswith("value")
    assert any("```python\nx0 = 0" in chunk for chunk in chunks)
    assert any("x39 = 39  # value\n```" in chunk for chunk in chunks)


@pytest.mark.parametrize("mode", ["word", "semantic", "token"])
def test_heading_starts_the_next_chunk_with_its_body(mode):
    intro = " ".join(f"a{i}" for i in range(45))
    body = " ".join(f"b{i}" for i in range(30))
    source = f"# Intro\n\n{intro}\n\n## Setup Guide\n\n{body}"
    tokenizer = str.split if mode == "token" else None

    chunks = chunk_text(source, 50, 0, mode=mode, tokenizer=tokenizer)

    assert len(chunks) == 2
    assert chunks[0].endswith("a44")
    assert chunks[1].startswith("## Setup Guide\n\nb0")


@pytest.mark.parametrize("overlap", [6, 8])
def test_token_overlap_does_not_start_inside_a_heading(overlap):
    first = " ".join(f"a{i}" for i in range(40))
    second = " ".join(f"b{i}" for i in range(5))
    third = " ".join(f"c{i}" for i in range(10))
    source = f"{first}\n\n## Setup Guide\n\n{second}\n\n{third}"

    chunks = chunk_text(source, 50, overlap, mode="token", tokenizer=str.split)

    assert chunks[1].startswith("b0" if overlap == 6 else "## Setup Guide")


def test_token_mode_heading_with_trailing_spaces_joins_split_code():
    source = "Intro words.\n\n## Setup  \n\n```python\nx0 = 0\nx1 = 1\nx2 = 2\n```"

    chunks = chunk_text(source, 6, 0, mode="token", tokenizer=str.split)

    assert not any(c.splitlines()[-1].startswith("#") for c in chunks[:-1]), chunks


def test_overlap_after_a_heading_respects_the_token_limit():
    class StartSensitive:
        """One token per character, plus 5 when the text starts with "q"."""

        def __call__(self, text):
            return list(text) + (["!"] * 5 if text.startswith("q") else [])

        def token_spans(self, text):
            return [(i, i + 1) for i in range(len(text))]

    source = "aaaaaaaaaa\n\n# h\n\nq\n\nbbbbbbbbbbbb"

    chunks = chunk_text(source, 20, 4, mode="token", tokenizer=StartSensitive())

    assert chunks == ["aaaaaaaaaa\n\n# h\n\nq", "bbbbbbbbbbbb"]

    # "q" fits overlap 6, but "q" plus the next section would exceed chunk_size.
    source = "aaaa\n\n# long h\n\nq\n\n# z\n\nbbbbbbbbb"

    chunks = chunk_text(source, 20, 6, mode="token", tokenizer=StartSensitive())

    assert chunks == ["aaaa\n\n# long h\n\nq", "# z\n\nbbbbbbbbb"]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # An oversized unit after the chunk must not skip the over-budget repair.
        (
            "qqqqqqqqqq\n\n# h\n\nb\n\n" + "z" * 21,
            ["qqqqqqqqqq", "# h\n\nb", "z" * 20, "z"],
        ),
        # A body word too large to follow its heading is split to join it.
        (
            "aaaa\n\n# h\n\n" + "z" * 40,
            ["aaaa", "# h\n\n" + "z" * 15, "z" * 20, "z" * 5],
        ),
    ],
)
def test_token_mode_never_leaves_a_heading_before_an_oversized_unit(source, expected):
    class StartSensitive:
        def __call__(self, text):
            return list(text) + (["!"] * 5 if text.startswith("q") else [])

        def token_spans(self, text):
            return [(i, i + 1) for i in range(len(text))]

    assert (
        chunk_text(source, 20, 0, mode="token", tokenizer=StartSensitive()) == expected
    )


@pytest.mark.parametrize(
    "text",
    ["if a<b and c>d then", "x < 3 and y > 2", "List<String> or Array<object>"],
)
def test_comparisons_and_generics_survive_cleaning(text):
    assert clean_text(text) == text


def test_cleaning_drops_boilerplate_by_attributes_but_keeps_callouts():
    html = (
        '<div class="cookie-banner">We use cookies</div>'
        "<p>Article text that matters.</p>"
        '<aside class="related-posts">Related posts</aside>'
        '<aside class="note">Rotate keys yearly.</aside>'
    )

    assert clean_text(html) == "Article text that matters. Rotate keys yearly."


@pytest.mark.parametrize("mode", ["word", "token"])
@pytest.mark.parametrize("overlap", [0, 2, 5])
def test_code_chunks_keep_indentation_and_overlap_whole_lines(mode, overlap):
    lines = "\n".join(f"    x{i} = {i}  # value" for i in range(10))
    source = f"```python\ndef f():\n{lines}\n```"
    tokenizer = str.split if mode == "token" else None

    chunks = chunk_text(source, 12, overlap, mode=mode, tokenizer=tokenizer)

    for chunk in chunks[1:]:
        first = chunk.splitlines()[0]
        assert first.startswith("    x") and first.endswith("value"), chunk


def test_pre_fence_accounts_for_entity_encoded_backticks():
    cleaned = clean_text(
        "<pre>&#96;&#96;&#96;\n    x = 1</pre><p>After</p>", preserve_structure=True
    )

    assert cleaned == "````\n```\n    x = 1\n````\n\nAfter"


def test_html_code_class_sets_code_language():
    html = '<p>Intro.</p><pre><code class="language-python">x = 1</code></pre>'

    result = Pipeline(chunk_size=3, overlap=0).run(html)

    assert result.chunks == ["Intro.", "```python\nx =", "1\n```"]
    assert [c.code_language for c in result.scored_chunks] == [None, None, "python"]


def test_shortening_before_a_trailing_fence_respects_the_token_budget():
    from preembed import text as text_module

    def tokenizer(text: str) -> list[str]:
        # "a b" on its own is four tokens; with a following fence it is two.
        if text == "a b":
            return ["a", "b", "b", "b"]
        return (
            ["AB"] + text.replace("a b", "", 1).split()
            if "a b" in text
            else text.split()
        )

    class OptimisticBudget(text_module._TokenBudget):
        """Offset estimates that undercount, as tiktoken offsets can."""

        @property
        def has_offsets(self) -> bool:
            return True

        def count(self, words):
            return len(words)

    source = "a b ``` ```"
    words = [(0, 1), (2, 3), (4, 7), (8, 11)]
    budget = OptimisticBudget(source, tokenizer)

    spans = text_module._split_words_by_token_count(words, 3, 0, budget)

    assert all(budget.exact([w for w in words if s <= w[0] < e]) <= 3 for s, e in spans)


def test_cleaning_edge_cases_from_review():
    article = "<p>" + "The article body is the main content of this page. " * 3 + "</p>"
    commented = '<div class="cookie"><!-- <div> -->COOKIE_LEAK</div>' + article
    escaped = "Use \\`track()\\` here.<script>track()</script>"

    assert "COOKIE_LEAK" not in clean_text(commented)
    assert "track()</script>" not in clean_text(escaped)
    assert clean_text(escaped).startswith("Use \\`track()\\` here.")


@pytest.mark.parametrize("mode", ["word", "token"])
def test_nested_fence_example_never_yields_delimiter_only_chunks(mode):
    code = "\n".join(
        f"step_{i} = run(task_{i}, retries=3, timeout=30, log=True)" for i in range(6)
    )
    source = f"````markdown\n```python\n{code}\n```\n````"
    tokenizer = str.split if mode == "token" else None

    for size in range(3, 20):
        for chunk in chunk_text(source, size, 0, mode=mode, tokenizer=tokenizer):
            assert not all(word.startswith("`") for word in chunk.split()), (
                size,
                chunk,
            )


def test_pieces_of_a_split_code_block_carry_its_language():
    code = "\n".join(f"x{i} = compute({i}, retries=3)" for i in range(30))
    source = f"Intro paragraph.\n\n```python\n{code}\n```\n\nClosing words here.\n\n```\nplain\n```"

    result = Pipeline(chunk_size=16, overlap=0).run(source)

    by_language = {
        (c.text.splitlines()[0], c.code_language) for c in result.scored_chunks
    }
    middle = [
        c
        for c in result.scored_chunks
        if c.text.startswith("x") and "```" not in c.text
    ]
    assert middle and all(c.code_language == "python" for c in middle)
    assert ("Intro paragraph.", None) in by_language
    assert all(
        c.code_language is None
        for c in result.scored_chunks
        if c.text.startswith(("Intro", "Closing", "```"))
    )


def test_semantic_mode_splits_at_sentences_not_abbreviations():
    text = "Use tools e.g. hammers now. Dr. Smith agreed. Pi is 3.14 exactly!"

    chunks = chunk_text(text, chunk_size=5, overlap=0, mode="semantic")

    assert chunks == [
        "Use tools e.g. hammers now.",
        "Dr. Smith agreed.",
        "Pi is 3.14 exactly!",
    ]


def test_semantic_mode_oversized_sentence_falls_back_to_words():
    chunks = chunk_text("Short one. a b c d e f g h.", 3, 0, mode="semantic")

    assert chunks == ["Short one. a", "b c d", "e f g", "h."]


def test_semantic_mode_spans_are_exact_code_point_slices():
    text = "Ça va très bien. Énorme ñandú 🚀!\n\nFin du 文档. Merci."

    spans = chunk_spans(text, 4, 1, mode="semantic")

    assert [text[start:end] for start, end in spans] == [
        "Ça va très bien.",
        "Énorme ñandú 🚀!",
        "Fin du 文档. Merci.",
    ]


def test_pipeline_semantic_chunk_mode():
    text = "First point is here. Second point follows. Third point ends."

    result = Pipeline(chunk_size=4, overlap=0, chunk_mode="semantic").run(text)

    assert result.chunks == [
        "First point is here.",
        "Second point follows.",
        "Third point ends.",
    ]


@pytest.mark.parametrize(
    "config",
    [{"chunk_mode": "sentence"}, {"chunk_mode": "semantic", "tokenizer": str.split}],
)
def test_pipeline_rejects_invalid_chunk_mode(config):
    with pytest.raises(ValueError, match="chunk_mode"):
        Pipeline(**config).run("Some text.")


@pytest.mark.parametrize("text", ["", " ", "\t\n \r\n"])
def test_primitives_on_empty_and_whitespace_only_text(text):
    assert clean_text(text) == ""
    assert clean_text(text, preserve_structure=True) == ""
    assert chunk_text(text, 4, 0) == []
    assert chunk_text(text, 4, 0, mode="semantic") == []
    assert chunk_text(text, 4, 0, mode="token", tokenizer=str.split) == []
    assert Pipeline().run(text).chunks == []


def test_pipeline_run_treats_empty_string_as_text_not_current_folder(
    tmp_path, monkeypatch
):
    (tmp_path / "doc.md").write_text("Some document in the working directory.")
    monkeypatch.chdir(tmp_path)

    result = Pipeline().run("")

    assert result.chunks == []
    assert result.stats.total_documents == 1


@pytest.mark.parametrize("mode", ["word", "semantic", "token"])
def test_unicode_graphemes_are_never_split(mode):
    words = ["日本", "👍🏽", "e\u0301", "👨\u200d👩\u200d👧"]
    text = " ".join(words)
    tokenizer = str.split if mode == "token" else None

    assert chunk_text(text, 1, 0, mode=mode, tokenizer=tokenizer) == words
    spans = chunk_spans(text, 1, 0, mode=mode, tokenizer=tokenizer)
    assert [text[start:end] for start, end in spans] == words


@pytest.mark.parametrize("mode", ["word", "semantic", "token"])
def test_crlf_line_endings_are_line_breaks(mode):
    text = "alpha\r\nbeta\r\n\r\ngamma"
    tokenizer = str.split if mode == "token" else None

    assert chunk_text(text, 2, 0, mode=mode, tokenizer=tokenizer) == [
        "alpha\r\nbeta",
        "gamma",
    ]
    assert clean_text(text) == "alpha beta gamma"
    assert clean_text(text, preserve_structure=True) == "alpha\nbeta\n\ngamma"
    assert Pipeline(chunk_size=2, overlap=0).run(text).chunks == [
        "alpha\nbeta",
        "gamma",
    ]


@pytest.mark.parametrize("mode", ["word", "semantic", "token"])
def test_document_of_exactly_chunk_size_is_one_chunk(mode):
    words = [f"w{i}" for i in range(8)]
    tokenizer = str.split if mode == "token" else None

    assert chunk_text(" ".join(words), 8, 0, mode=mode, tokenizer=tokenizer) == [
        " ".join(words)
    ]
    assert (
        len(chunk_text(" ".join([*words, "w8"]), 8, 0, mode=mode, tokenizer=tokenizer))
        == 2
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chunk_size": 2.5}, "chunk_size must be an integer"),
        ({"chunk_size": "8"}, "chunk_size must be an integer"),
        ({"chunk_size": True}, "chunk_size must be an integer"),
        ({"overlap": None}, "overlap must be an integer"),
        ({"preserve_headings": "yes"}, "preserve_headings must be a boolean"),
    ],
)
def test_chunk_functions_reject_wrong_argument_types(kwargs, message):
    options = {"chunk_size": 4, "overlap": 0, **kwargs}
    for chunk in (chunk_text, chunk_spans):
        with pytest.raises(TypeError, match=message):
            chunk("a b c", **options)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"chunk_size": 0, "overlap": 0}, "chunk_size must be greater than 0"),
        ({"overlap": -1}, "overlap must be greater than or equal to 0"),
        ({"chunk_size": 10, "overlap": 10}, "overlap must be smaller than chunk_size"),
    ],
)
def test_sizes_are_validated_at_every_entry_point(tmp_path, config, message):
    (tmp_path / "a.md").write_text("text")
    options = {"chunk_size": 512, "overlap": 64, **config}
    for chunk in (chunk_text, chunk_spans):
        with pytest.raises(ValueError, match=message):
            chunk("text", options["chunk_size"], options["overlap"])
    with pytest.raises(ValueError, match=message):
        Pipeline(**config).run("text")
    with pytest.raises(ValueError, match=message):
        list(Pipeline(**config).stream(str(tmp_path)))


def test_clean_text_rejects_non_boolean_preserve_structure():
    with pytest.raises(TypeError, match="preserve_structure must be a boolean"):
        clean_text("text", preserve_structure="yes")  # type: ignore[arg-type]


def test_stream_rejects_non_string_source():
    with pytest.raises(TypeError, match="expects a path string"):
        list(Pipeline().stream(Path(".")))  # type: ignore[arg-type]


def test_reader_returning_non_string_is_a_type_error(tmp_path):
    (tmp_path / "a.md").write_text("text")
    pipeline = Pipeline(readers={".md": lambda path: b"bytes"})  # type: ignore[dict-item]

    with pytest.raises(
        TypeError, match=r"reader for '\.md' returned bytes, expected str"
    ):
        pipeline.run(str(tmp_path))


def test_keep_function_with_incomparable_keys_is_a_value_error(tmp_path):
    (tmp_path / "a.md").write_text("first document text")
    (tmp_path / "b.md").write_text("second document text")
    keys = iter([1, "x"])

    with pytest.raises(ValueError, match="keep function returned incomparable keys"):
        Pipeline(keep=lambda info: next(keys)).run(str(tmp_path))


def test_unclosed_code_fence_still_labels_split_code_chunks():
    code = "\n".join(f"    value_{i} = compute({i}) + offset" for i in range(6))
    result = Pipeline(chunk_size=8, overlap=0).run(f"Intro.\n\n```python\n{code}\n")

    languages = [chunk.code_language for chunk in result.scored_chunks]
    assert languages[0] is None
    assert languages[1:] == ["python"] * 5


def test_code_blocks_use_python_whitespace_and_code_point_offsets():
    from preembed.pipeline import _code_blocks

    # U+001C counts as whitespace for str.strip() but not for Rust's char::is_whitespace.
    text = "é日本\n\x1c```rust\x1c\nfn main() {}\n\u3000```\u3000\ntail"
    start = text.index("fn")
    end = text.index("\u3000```")
    assert _code_blocks(text) == [(start, end, "rust")]
    unclosed = "```\nunclosed é"
    assert _code_blocks(unclosed) == [(4, len(unclosed), "")]
