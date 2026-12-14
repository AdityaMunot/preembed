import json
import re

import pytest

from preembed import (
    Pipeline,
    chunk_spans,
    chunk_text,
    clean_text,
    dedupe_chunks,
    score_chunks,
)


def test_pipeline_placeholder_exists():
    pipe = Pipeline()

    result = pipe.run("Hello world. Hello world.")

    assert result.stats.total_documents == 1
    assert result.stats.total_chunks == 1
    assert result.chunks == ["Hello world. Hello world."]


def test_clean_text_normalizes_whitespace():
    assert clean_text("hello\n\n  world") == "hello world"


def test_clean_text_strips_simple_html():
    assert clean_text("<h1>Hello</h1><p>world</p>") == "Hello world"


def test_clean_text_unescapes_html_entities():
    assert clean_text("<p>Tom &amp; Jerry</p>") == "Tom & Jerry"


def test_clean_text_keeps_escaped_markup_as_text():
    source = "<p>Use the &lt;div&gt; element &amp; avoid&nbsp;&nbsp;tables.</p>"

    assert clean_text(source) == "Use the <div> element & avoid tables."
    assert (
        clean_text("<p>a &lt;b&gt;</p><p>c</p>", preserve_structure=True)
        == "a <b>\n\nc"
    )


def test_clean_text_removes_script_and_style_blocks():
    source = "<style>.x{}</style><p>Hello</p><script>alert(1)</script>"

    assert clean_text(source) == "Hello"


def test_clean_text_normalizes_unicode():
    assert clean_text("ＡＢＣ") == "ABC"


def test_full_width_brackets_stay_text_and_are_normalized_after_cleaning():
    # NFKC runs after tags are stripped, so full-width brackets cannot form markup.
    source = "<p>Use ＜script＞ tags \u00a0 with ｃａｒｅ</p><script>x()</script>"

    assert clean_text(source) == "Use <script> tags with care"


def test_clean_text_preserves_markdown_markers_as_text():
    assert clean_text("# Heading\n\n- item") == "# Heading - item"


def test_full_width_backticks_do_not_break_a_code_fence():
    source = "<pre>\uff40\uff40\uff40\n    x\n\uff40\uff40\uff40</pre>"

    assert clean_text(source, preserve_structure=True) == (
        "```\n\uff40\uff40\uff40\n    x\n\uff40\uff40\uff40\n```"
    )


def test_clean_text_requires_string():
    with pytest.raises(TypeError):
        clean_text(None)


def test_chunk_text_splits_by_word_count():
    chunks = chunk_text("one two three four five", chunk_size=2, overlap=0)

    assert chunks == [
        "one two",
        "three four",
        "five",
    ]
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_chunk_text_supports_overlap():
    assert chunk_text("one two three four five", chunk_size=3, overlap=1) == [
        "one two three",
        "three four five",
    ]


def test_chunk_text_word_mode_is_default_behavior():
    text = "one two three four five"

    assert chunk_text(text, chunk_size=3, overlap=1) == chunk_text(
        text,
        chunk_size=3,
        overlap=1,
        mode="word",
    )


def test_chunk_text_preserves_fourth_positional_argument():
    source = "# Heading\n\nbody text"

    assert chunk_text(source, 10, 0, False) == ["# Heading\n\nbody text"]


def test_chunk_text_token_mode_uses_tokenizer_budget():
    chunks = chunk_text(
        "alpha, beta gamma.",
        chunk_size=3,
        overlap=0,
        mode="token",
        tokenizer=_punctuation_tokenizer,
    )

    assert chunks == ["alpha, beta", "gamma."]
    assert all(len(_punctuation_tokenizer(chunk)) <= 3 for chunk in chunks)


def test_chunk_text_token_mode_supports_token_overlap():
    chunks = chunk_text(
        "alpha, beta gamma.",
        chunk_size=3,
        overlap=1,
        mode="token",
        tokenizer=_punctuation_tokenizer,
    )

    assert chunks == ["alpha, beta", "beta gamma."]
    assert all(len(_punctuation_tokenizer(chunk)) <= 3 for chunk in chunks)


def test_chunk_text_token_mode_requires_tokenizer():
    with pytest.raises(TypeError):
        chunk_text("hello world", mode="token")


def test_chunk_text_preserves_code_block_as_unit_when_possible():
    source = "Intro\n\n```python\nprint('hello')\n```\n\nOutro"

    assert chunk_text(source, chunk_size=10, overlap=0) == [source]


def test_chunk_text_keeps_code_indentation():
    source = "```python\ndef f(x):\n    if x:\n        return x\n```"

    assert chunk_text(source, chunk_size=50, overlap=0) == [source]


def test_chunk_text_validates_config():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=2, overlap=2)

    with pytest.raises(ValueError):
        chunk_text("hello", mode="byte")


def _punctuation_tokenizer(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def test_dedupe_chunks_removes_exact_duplicates():
    assert dedupe_chunks(["a", "b", "a"]) == ["a", "b"]


def test_dedupe_chunks_removes_normalized_duplicates():
    assert dedupe_chunks(["Hello   world", "hello world"]) == ["Hello   world"]


def test_dedupe_chunks_removes_near_duplicates():
    chunks = [
        "alpha beta gamma delta epsilon zeta eta",
        "alpha beta gamma delta epsilon zeta theta",
    ]

    assert dedupe_chunks(chunks, near_duplicate_threshold=0.6) == [chunks[0]]


def test_dedupe_chunks_can_return_stats():
    result = dedupe_chunks(["a", "a", "b"], return_stats=True)

    assert result.retained_chunks == ["a", "b"]
    assert result.removed_chunks == ["a"]
    assert result.duplicate_count == 1
    assert result.duplicate_ratio == pytest.approx(1 / 3)
    assert result.duplicate_groups == [
        {
            "retained_index": 0,
            "retained_chunk": "a",
            "duplicates": [
                {
                    "index": 1,
                    "chunk": "a",
                    "retained_index": 0,
                    "retained_chunk": "a",
                    "kind": "exact",
                    "similarity": 1.0,
                }
            ],
        }
    ]
    assert result.duplicate_metadata[0]["kind"] == "exact"


def test_dedupe_chunks_can_disable_exact_matching():
    assert dedupe_chunks(
        ["same", "same"], exact=False, normalized=False, near_duplicates=False
    ) == [
        "same",
        "same",
    ]


def test_dedupe_chunks_can_disable_normalized_matching():
    assert dedupe_chunks(
        ["Hello   world", "hello world"],
        exact=True,
        normalized=False,
        near_duplicates=False,
    ) == [
        "Hello   world",
        "hello world",
    ]


def test_dedupe_chunks_threshold_controls_near_duplicates():
    chunks = [
        "alpha beta gamma delta epsilon zeta eta",
        "alpha beta gamma delta epsilon zeta theta",
    ]

    assert dedupe_chunks(
        chunks, exact=False, normalized=False, near_duplicate_threshold=0.6
    ) == [chunks[0]]
    assert (
        dedupe_chunks(
            chunks, exact=False, normalized=False, near_duplicate_threshold=0.9
        )
        == chunks
    )


def test_dedupe_chunks_requires_iterable_of_strings():
    with pytest.raises(TypeError):
        dedupe_chunks("not a chunk list")

    with pytest.raises(TypeError):
        dedupe_chunks(["ok", None])


def test_dedupe_chunks_validates_near_duplicate_threshold():
    with pytest.raises(ValueError):
        dedupe_chunks(["ok"], near_duplicate_threshold=1.5)


def test_score_chunks_returns_chunk_scores():
    scored = score_chunks(
        ["This is a useful chunk with several distinct words for testing quality."]
    )

    assert scored[0].text.startswith("This is")
    assert scored[0].tokens == 12
    assert 0 <= scored[0].score <= 1


def test_score_chunks_warns_for_duplicates_and_boilerplate():
    scored = score_chunks(
        [
            "Home Login About Contact Privacy Policy",
            "Home Login About Contact Privacy Policy",
        ]
    )

    assert "duplicate_likelihood" in scored[0].warnings
    assert "boilerplate" in scored[0].warnings


def test_score_chunks_penalizes_low_information_text():
    scored = score_chunks(
        [
            "status status status status status status status status status status "
            "status status status status status status status status status status"
        ]
    )

    assert scored[0].score < 0.4
    assert "low_information_density" in scored[0].warnings


def test_score_chunks_penalizes_duplicate_chunks():
    chunks = [
        "This chunk explains account recovery tokens, audit log retention, administrator approval workflows, requester verification steps, and escalation handling.",
        "This chunk explains account recovery tokens, audit log retention, administrator approval workflows, requester verification steps, and escalation handling.",
    ]

    scored = score_chunks(chunks)

    assert scored[0].score < 0.6
    assert "duplicate_likelihood" in scored[0].warnings


def test_score_chunks_preserves_code_structure_credit():
    scored = score_chunks(
        [
            "```python\n"
            "def normalize(items):\n"
            "    cleaned = []\n"
            "    for item in items:\n"
            "        if item:\n"
            "            cleaned.append(item.strip().lower())\n"
            "    return cleaned\n"
            "```\n"
            "The helper normalizes identifiers before duplicate comparison."
        ]
    )

    assert scored[0].score >= 0.6


def test_score_chunks_requires_iterable_of_strings():
    with pytest.raises(TypeError):
        score_chunks("not a chunk list")

    with pytest.raises(TypeError):
        score_chunks(["ok", None])


def test_pipeline_runs_on_file(tmp_path):
    source = tmp_path / "doc.md"
    source.write_text("# Title\n\nHello world", encoding="utf-8")

    result = Pipeline(chunk_size=10, overlap=0).run(str(source))

    assert result.stats.total_documents == 1
    assert result.chunks == ["# Title\n\nHello world"]
    assert result.chunk_metadata[0].source_document == "doc.md"
    assert result.chunk_metadata[0].chunk_index == 0
    assert result.chunk_metadata[0].start_offset == 0
    assert result.chunk_metadata[0].end_offset == len(
        clean_text(source.read_text(encoding="utf-8"), preserve_structure=True)
    )


def test_pipeline_runs_on_folder(tmp_path):
    (tmp_path / "a.md").write_text("Alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Beta", encoding="utf-8")

    result = Pipeline(chunk_size=10, overlap=0).run(str(tmp_path))

    assert result.stats.total_documents == 2
    assert result.stats.total_chunks == 2
    assert result.chunks == ["Alpha", "Beta"]
    assert [metadata.source_document for metadata in result.chunk_metadata] == [
        "a.md",
        "b.txt",
    ]
    assert [metadata.start_offset for metadata in result.chunk_metadata] == [0, 0]
    assert [metadata.end_offset for metadata in result.chunk_metadata] == [5, 4]


def test_pipeline_offsets_reference_cleaned_text():
    source = "<h1>Title</h1><p>Alpha &amp; Beta</p>"
    cleaned = clean_text(source, preserve_structure=True)

    result = Pipeline(chunk_size=10, overlap=0).run(source)

    assert cleaned == "Title\n\nAlpha & Beta"
    assert result.chunks == [cleaned]
    assert result.chunk_metadata[0].source_document == "<text>"
    assert result.chunk_metadata[0].start_offset == 0
    assert result.chunk_metadata[0].end_offset == len(cleaned)
    assert result.scored_chunks[0].start_offset == 0
    assert result.scored_chunks[0].end_offset == len(cleaned)


def test_clean_text_preserve_structure_keeps_blocks():
    source = "<h2>Setup</h2><p>Install   it.</p><ul><li>one</li><li>two</li></ul>"

    assert (
        clean_text(source, preserve_structure=True)
        == "Setup\n\nInstall it.\n\none\ntwo"
    )
    assert clean_text(source) == "Setup Install it. one two"


def test_pipeline_chunks_split_on_structure_from_html():
    paragraph_a = " ".join(f"a{i}" for i in range(6))
    paragraph_b = " ".join(f"b{i}" for i in range(6))
    source = f"<p>{paragraph_a}</p><p>{paragraph_b}</p>"

    result = Pipeline(chunk_size=8, overlap=0, dedupe=False, score=False).run(source)

    # Before structured cleaning, the paragraphs were flattened and split mid-paragraph.
    assert result.chunks == [paragraph_a, paragraph_b]


def test_chunk_text_never_exceeds_chunk_size_across_paragraphs():
    chunks = chunk_text("one two three four\n\nfive six seven eight", 5, 4)

    assert chunks == ["one two three four", "four\n\nfive six seven eight"]
    assert all(len(chunk.split()) <= 5 for chunk in chunks)


def test_chunk_text_token_mode_splits_oversized_word():
    def char_tokenizer(text: str) -> list[str]:
        return list(text)

    chunks = chunk_text(
        "supercalifragilistic ok",
        chunk_size=6,
        overlap=0,
        mode="token",
        tokenizer=char_tokenizer,
    )

    assert chunks == ["superc", "alifra", "gilist", "ic ok"]
    assert all(len(char_tokenizer(chunk)) <= 6 for chunk in chunks)


def test_pipeline_offsets_reference_raw_text_when_cleaning_disabled():
    source = "one two\nthree four five"

    result = Pipeline(
        clean=False, chunk_size=3, overlap=1, dedupe=False, score=False
    ).run(source)

    assert result.chunks == ["one two\nthree", "three four five"]
    for chunk, metadata in zip(result.chunks, result.chunk_metadata, strict=True):
        assert (
            source[metadata.start_offset : metadata.end_offset].split() == chunk.split()
        )


def test_pipeline_ignores_unsupported_folder_files(tmp_path):
    (tmp_path / "a.md").write_text("Alpha", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    result = Pipeline(chunk_size=10, overlap=0).run(str(tmp_path))

    assert result.stats.total_documents == 1
    assert result.chunks == ["Alpha"]


def test_pipeline_rejects_invalid_config():
    with pytest.raises(ValueError):
        Pipeline(chunk_size=10, overlap=10).run("hello")


def test_pipeline_saves_json_report(tmp_path):
    report_path = tmp_path / "report.json"
    result = Pipeline(chunk_size=10, overlap=0).run("Hello world")

    result.save_report(str(report_path))

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["stats"]["total_documents"] == 1
    assert payload["recommendations"]
    assert payload["chunks"][0]["text"] == "Hello world"
    assert payload["chunks"][0]["source_document"] == "<text>"
    assert payload["chunks"][0]["start_offset"] == 0
    assert payload["chunks"][0]["end_offset"] == len("Hello world")


def test_pipeline_rejects_unsupported_report_format(tmp_path):
    report_path = tmp_path / "report.xml"
    result = Pipeline(chunk_size=10, overlap=0).run("Hello world")

    with pytest.raises(ValueError):
        result.save_report(str(report_path))


def test_pipeline_report_includes_chunks_when_scoring_disabled(tmp_path):
    report_path = tmp_path / "report.json"
    result = Pipeline(chunk_size=10, overlap=0, score=False).run("Hello world")

    result.save_report(str(report_path))

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["chunks"][0]["text"] == "Hello world"
    assert payload["chunks"][0]["score"] is None
    assert payload["chunks"][0]["source_document"] == "<text>"
    assert payload["chunks"][0]["start_offset"] == 0
    assert payload["chunks"][0]["end_offset"] == len("Hello world")


def test_pipeline_saves_markdown_report(tmp_path):
    report_path = tmp_path / "report.md"
    result = Pipeline(chunk_size=10, overlap=0).run(
        "Home Login About Contact Privacy Policy"
    )

    result.save_report(str(report_path))

    content = report_path.read_text(encoding="utf-8")
    assert "# preembed Diagnostics Report" in content
    assert "Recommendations" in content


def test_pipeline_saves_html_report(tmp_path):
    report_path = tmp_path / "report.html"
    result = Pipeline(chunk_size=10, overlap=0).run("Hello <b>world</b>")

    result.save_report(str(report_path))

    content = report_path.read_text(encoding="utf-8")
    assert "<!doctype html>" in content
    assert "preembed Diagnostics Report" in content
    assert "Offsets:" in content
    assert "&lt;b&gt;" not in content


def test_pipeline_offsets_slice_structured_text_across_paragraphs():
    paragraphs = [" ".join(f"p{p}w{i}" for i in range(7)) for p in range(6)]
    source = "\n\n".join(paragraphs)
    prepared = clean_text(source, preserve_structure=True)

    result = Pipeline(chunk_size=10, overlap=3, dedupe=False, score=False).run(source)

    assert len(result.chunks) > 1
    for chunk, metadata in zip(result.chunks, result.chunk_metadata, strict=True):
        span = prepared[metadata.start_offset : metadata.end_offset]
        assert span.split() == chunk.split()


def test_chunk_text_token_mode_rejects_budget_below_one_character():
    def utf8_byte_tokenizer(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text(
            "\U0001f600",
            chunk_size=1,
            overlap=0,
            mode="token",
            tokenizer=utf8_byte_tokenizer,
        )


def test_pipeline_offsets_do_not_land_mid_word():
    result = Pipeline(chunk_size=1, overlap=0, dedupe=False, score=False).run("bat at")

    assert result.chunks == ["bat", "at"]
    assert [(m.start_offset, m.end_offset) for m in result.chunk_metadata] == [
        (0, 3),
        (4, 6),
    ]


def test_pipeline_offsets_for_split_oversized_word_pieces():
    source = "abcdefgh ij"

    result = Pipeline(
        chunk_size=3, overlap=0, dedupe=False, score=False, tokenizer=list
    ).run(source)

    assert len(result.chunks) > 2
    for chunk, metadata in zip(result.chunks, result.chunk_metadata, strict=True):
        assert source[metadata.start_offset : metadata.end_offset] == chunk


def test_chunk_spans_match_chunk_text_with_unicode():
    source = "héllo wörld\n\nñandú 🚀 cohete\n\n# Título\nmás texto aquí"

    spans = chunk_spans(source, chunk_size=3, overlap=1)

    assert [source[start:end] for start, end in spans] == chunk_text(source, 3, 1)


def test_dedupe_chunks_stats_match_golden_fixture():
    alpha = "alpha beta gamma delta epsilon zeta eta theta"
    count = "one two three four five six seven eight nine ten"
    chunks = [
        alpha,
        "Alpha, beta GAMMA delta epsilon zeta eta theta!",
        alpha,
        count,
        "alpha beta gamma delta epsilon zeta eta iota",
        count,
        "unrelated words here",
        "one two three four five six seven eight nine eleven",
        "",
        "!!!",
        "",
    ]

    result = dedupe_chunks(chunks, return_stats=True, near_duplicate_threshold=0.6)

    def dup(index, retained_index, kind, similarity):
        return {
            "index": index,
            "chunk": chunks[index],
            "retained_index": retained_index,
            "retained_chunk": chunks[retained_index],
            "kind": kind,
            "similarity": similarity,
        }

    metadata = [
        dup(1, 0, "normalized", 1.0),
        dup(2, 0, "exact", 1.0),
        dup(4, 0, "near_duplicate", 0.714),
        dup(5, 3, "exact", 1.0),
        dup(7, 3, "near_duplicate", 0.778),
        dup(10, 8, "exact", 1.0),
    ]
    assert result.retained_chunks == [alpha, count, "unrelated words here", "", "!!!"]
    assert result.retained_indices == [0, 3, 6, 8, 9]
    assert result.removed_chunks == [chunks[m["index"]] for m in metadata]
    assert result.duplicate_count == 6
    assert result.duplicate_ratio == 6 / 11
    assert result.duplicate_metadata == metadata
    assert result.duplicate_groups == [
        {"retained_index": 0, "retained_chunk": alpha, "duplicates": metadata[:3]},
        {"retained_index": 3, "retained_chunk": count, "duplicates": metadata[3:5]},
        {"retained_index": 8, "retained_chunk": "", "duplicates": metadata[5:]},
    ]
    # Group entries are separate dicts from the metadata entries.
    assert (
        result.duplicate_groups[0]["duplicates"][0] is not result.duplicate_metadata[0]
    )


def test_dedupe_chunks_reports_retained_indices():
    result = dedupe_chunks(["a b c", "x y z", "A  b c"], return_stats=True)

    assert result.retained_indices == [0, 1]
