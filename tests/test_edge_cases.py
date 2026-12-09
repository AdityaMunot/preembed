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


def test_dedupe_threshold_zero_collapses_overlapping_chunks():
    chunks = ["alpha beta gamma delta", "alpha beta gamma omega"]
    result = dedupe_chunks(chunks, near_duplicate_threshold=0.0, return_stats=True)
    assert len(result.retained_chunks) == 1


def test_dedupe_threshold_one_keeps_distinct():
    chunks = ["alpha beta gamma delta", "alpha beta gamma epsilon"]
    result = dedupe_chunks(chunks, near_duplicate_threshold=1.0, return_stats=True)
    assert len(result.retained_chunks) == 2


def test_dedupe_threshold_out_of_range_raises():
    with pytest.raises(ValueError):
        dedupe_chunks(["a"], near_duplicate_threshold=1.5)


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
