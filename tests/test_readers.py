import csv
import json
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import pytest
from preembed import Pipeline
from preembed.readers import DEFAULT_READERS

TEXT = "Vector databases store embeddings for semantic search. " * 5


def test_custom_reader_overrides_default(tmp_path):
    (tmp_path / "a.md").write_text(TEXT, encoding="utf-8")

    result = Pipeline(readers={".MD": lambda path: f"Custom {path.stem} text."}).run(
        str(tmp_path)
    )

    assert result.chunks == ["Custom a text."]


def test_custom_suffix_is_loaded_instead_of_skipped(tmp_path):
    (tmp_path / "notes.xyz").write_text(TEXT, encoding="utf-8")

    default = Pipeline().run(str(tmp_path))
    custom = Pipeline(readers={".xyz": lambda path: path.read_text()}).run(
        str(tmp_path)
    )

    assert default.warnings[0].startswith("skipped_unsupported_files: 1 (.xyz=1)")
    assert custom.chunks and custom.chunk_metadata[0].source_document == "notes.xyz"
    assert not any(w.startswith("skipped_unsupported") for w in custom.warnings)


@pytest.mark.parametrize(
    ("readers", "error"),
    [
        ({"xyz": str}, ValueError),
        ({".": str}, ValueError),
        ({".tar.gz": str}, ValueError),
        ({".xyz": "not callable"}, TypeError),
        ({1: str}, TypeError),
        ([(".xyz", str)], TypeError),
    ],
)
def test_bad_reader_registration_is_rejected(readers, error):
    with pytest.raises(error, match="^reader"):
        Pipeline(readers=readers).run("text")


def _failing_reader(path):
    if path.name == "b.xyz":
        raise RuntimeError("cannot parse")
    return TEXT


def test_reader_error_is_collected(tmp_path):
    for name in ("a.xyz", "b.xyz"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    pipeline = Pipeline(readers={".xyz": _failing_reader}, on_error="collect")

    result = pipeline.run(str(tmp_path))
    streamed = list(pipeline.stream(str(tmp_path)))

    assert [(e.name, e.error_type) for e in result.errors] == [
        ("b.xyz", "RuntimeError")
    ]
    assert result.stats.total_documents == 1
    assert [e.name for batch in streamed for e in batch.errors] == ["b.xyz"]
    with pytest.raises(RuntimeError, match="cannot parse"):
        Pipeline(readers={".xyz": _failing_reader}).run(str(tmp_path))


def test_invalid_json_goes_through_on_error(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")

    result = Pipeline(on_error="collect").run(str(tmp_path))

    assert [(e.name, e.error_type) for e in result.errors] == [
        ("bad.json", "ValueError")
    ]


@pytest.mark.parametrize(("suffix", "delimiter"), [(".csv", ","), (".tsv", "\t")])
def test_delimited_rows_are_never_split_and_keep_header(tmp_path, suffix, delimiter):
    rows = [
        ("Alice", "engineer", "Paris, France"),
        ("Bob", "designer", "Rome"),
        ("Carol", "manager", "Oslo"),
        ("Dan", "analyst", "Lima"),
    ]
    lines = [delimiter.join(("name", "role", "city"))]
    lines += [delimiter.join(f'"{cell}"' for cell in row) for row in rows]
    (tmp_path / f"people{suffix}").write_text("\n".join(lines), encoding="utf-8")

    result = Pipeline(chunk_size=9, overlap=0, dedupe=False).run(str(tmp_path))

    records = [f"name: {n}\nrole: {r}\ncity: {c}" for n, r, c in rows]
    assert len(result.chunks) > 1
    for chunk in result.chunks:
        assert set(chunk.split("\n\n")) <= set(records)
    assert "\n\n".join(result.chunks) == "\n\n".join(records)


def test_json_emits_nested_key_paths_per_record(tmp_path):
    data = [
        {"id": 1, "user": {"name": "Alice", "tags": ["admin", "ops"]}, "note": None},
        {"id": 2, "user": {"name": "Bob\n\nSmith", "active": True}},
    ]
    (tmp_path / "users.json").write_text(json.dumps(data), encoding="utf-8")

    result = Pipeline(chunk_size=8, overlap=0, dedupe=False).run(str(tmp_path))

    assert result.chunks == [
        "id: 1\nuser.name: Alice\nuser.tags[0]: admin\nuser.tags[1]: ops",
        "id: 2\nuser.name: Bob Smith\nuser.active: true",
    ]


@pytest.mark.parametrize(("suffix", "delimiter"), [(".csv", ","), (".tsv", "\t")])
def test_unterminated_quote_is_a_document_error(tmp_path, suffix, delimiter):
    text = f'name{delimiter}role\nAlice{delimiter}"engineer\nBob{delimiter}designer\n'
    (tmp_path / f"people{suffix}").write_text(text, encoding="utf-8")

    result = Pipeline(on_error="collect").run(str(tmp_path))

    assert [e.error_type for e in result.errors] == ["ValueError"]
    assert not result.chunks


def test_json_key_whitespace_does_not_split_records(tmp_path):
    data = [{"first\n\nlast": "Alice Smith"}, {"first\n\nlast": "Bob Jones"}]
    (tmp_path / "people.json").write_text(json.dumps(data), encoding="utf-8")

    result = Pipeline(chunk_size=4, overlap=0, dedupe=False).run(str(tmp_path))

    assert result.chunks == ["first last: Alice Smith", "first last: Bob Jones"]


@pytest.mark.parametrize("chunk_mode", ["word", "semantic"])
@pytest.mark.parametrize("overlap", [1, 3])
def test_csv_overlap_never_starts_inside_a_record(tmp_path, overlap, chunk_mode):
    (tmp_path / "notes.csv").write_text(
        "id,note\n1,alpha beta\n2,gamma delta", encoding="utf-8"
    )

    result = Pipeline(
        chunk_size=8, overlap=overlap, chunk_mode=chunk_mode, dedupe=False
    ).run(str(tmp_path))

    assert result.chunks == ["id: 1\nnote: alpha beta", "id: 2\nnote: gamma delta"]


def test_json_overlap_keeps_whole_records(tmp_path):
    data = [{"note": {"text": "alpha beta"}}, {"id": 2}, {"id": 3}, {"id": 4}]
    (tmp_path / "items.json").write_text(json.dumps(data), encoding="utf-8")

    result = Pipeline(chunk_size=5, overlap=3, dedupe=False).run(str(tmp_path))

    # Partial tails such as "beta id: 2" are trimmed to the next whole record.
    assert result.chunks == [
        "note.text: alpha beta\n\nid: 2",
        "id: 2\n\nid: 3",
        "id: 3\n\nid: 4",
    ]


def test_csv_cell_longer_than_csv_default_limit_is_chunked(tmp_path):
    note = "word " * 40_000  # 200,000 characters, above csv's 131,072 default
    (tmp_path / "notes.csv").write_text(f'id,note\n1,"{note}"\n', encoding="utf-8")

    result = Pipeline(on_error="collect", dedupe=False).run(str(tmp_path))

    assert not result.errors
    assert len(result.chunks) > 1
    assert result.chunks[0].startswith("id: 1\nnote: word word")


@pytest.mark.parametrize("note", ["short", "word " * 40_000])
def test_csv_field_size_limit_is_restored_after_reading(tmp_path, note):
    (tmp_path / "notes.csv").write_text(f'id,note\n1,"{note}"\n', encoding="utf-8")
    original = csv.field_size_limit(131_072)
    try:
        Pipeline().run(str(tmp_path))
        assert csv.field_size_limit() == 131_072
    finally:
        csv.field_size_limit(original)


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_markup_in_values_does_not_split_records(tmp_path, suffix):
    if suffix == ".csv":
        text = "name,bio\nBob,\nAlice,<p>hello</p>"
    else:
        text = json.dumps([{"name": "Bob"}, {"name": "Alice", "bio": "<p>hello</p>"}])
    (tmp_path / f"people{suffix}").write_text(text, encoding="utf-8")

    result = Pipeline(chunk_size=5, overlap=0, dedupe=False).run(str(tmp_path))

    assert result.chunks == ["name: Bob", "name: Alice\nbio: hello"]


@pytest.mark.parametrize("chunk_mode", ["word", "semantic"])
def test_hash_field_names_do_not_split_records(tmp_path, chunk_mode):
    (tmp_path / "tags.csv").write_text("name,#tag\nBob,a\nAlice,b", encoding="utf-8")

    result = Pipeline(chunk_size=6, overlap=0, chunk_mode=chunk_mode, dedupe=False).run(
        str(tmp_path)
    )

    assert result.chunks == ["name: Bob\n#tag: a", "name: Alice\n#tag: b"]


@dataclass
class _UnhashableReader:
    text: str

    def __call__(self, path):
        return self.text


def test_unhashable_reader_is_used(tmp_path):
    (tmp_path / "a.xyz").write_text("x", encoding="utf-8")

    result = Pipeline(readers={".xyz": _UnhashableReader(TEXT)}).run(str(tmp_path))

    assert result.chunks == [TEXT.strip()]


class _StartSensitiveTokenizer:
    """One token per character, plus 5 when the text starts with "q"."""

    def __call__(self, text):
        return list(text) + (["!"] * 5 if text.startswith("q") else [])

    def token_spans(self, text):
        return [(i, i + 1) for i in range(len(text))]


def test_record_overlap_respects_token_budgets(tmp_path):
    data = [{"x": "a p"}, {"q": "b"}, {"r": "c"}]
    (tmp_path / "items.json").write_text(json.dumps(data), encoding="utf-8")
    tokenizer = _StartSensitiveTokenizer()

    result = Pipeline(chunk_size=13, overlap=7, tokenizer=tokenizer, dedupe=False).run(
        str(tmp_path)
    )

    # Overlapping with the whole "q: b" record would cost 15 tokens, so it is dropped.
    assert result.chunks == ["x: a p\n\nq: b", "r: c"]
    assert all(len(tokenizer(chunk)) <= 13 for chunk in result.chunks)


def test_record_output_is_not_treated_as_frontmatter(tmp_path):
    (tmp_path / "items.json").write_text(
        json.dumps(["---", "id: 1", "---", "body"]), encoding="utf-8"
    )
    (tmp_path / "rows.csv").write_text("---\nupdated: 2020-01-01\n---\n")
    seen = {}

    def group(info):
        seen[info.name] = info.frontmatter

    result = Pipeline(group=group, dedupe=False).run(str(tmp_path))

    assert result.chunks[0] == "---\n\nid: 1\n\n---\n\nbody"
    assert seen == {"items.json": {}, "rows.csv": {}}


def test_overlap_inside_an_oversized_record_is_kept(tmp_path):
    (tmp_path / "notes.csv").write_text("note\none two three four five six\n")

    result = Pipeline(chunk_size=4, overlap=2, dedupe=False).run(str(tmp_path))

    assert result.chunks == [
        "note: one two three",
        "two three four five",
        "four five six",
    ]


@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_fence_like_field_names_do_not_split_records(tmp_path, suffix, clean):
    if suffix == ".csv":
        text = "name,~~~tag\nBob,a\nAlice,b"
    else:
        text = json.dumps(
            [{"name": n, "```tag": t} for n, t in (("Bob", "a"), ("Alice", "b"))]
        )
    (tmp_path / f"tags{suffix}").write_text(text, encoding="utf-8")

    result = Pipeline(
        chunk_size=6, overlap=0, tokenizer=str.split, clean=clean, dedupe=False
    ).run(str(tmp_path))

    assert len(result.chunks) == 2
    assert result.chunks[0].startswith("name: Bob\n\\")
    assert result.chunks[1].startswith("name: Alice")
    assert all(meta.code_language is None for meta in result.chunk_metadata)


@pytest.mark.parametrize(
    ("value", "escaped"),
    [
        ("~10 dollars", False),
        ("~~10 dollars", False),
        ("~~~10 dollars", True),
        ("`x` value", False),
        ("``x`` value", False),
        ("```x value", True),
    ],
)
def test_only_fence_openers_in_record_lines_are_escaped(tmp_path, value, escaped):
    path = tmp_path / "items.json"
    path.write_text(json.dumps([value]), encoding="utf-8")

    assert DEFAULT_READERS[".json"](path) == ("\\" + value if escaped else value)


def test_record_overlap_keeps_original_span_when_no_trim_fits(tmp_path):
    data = [{"x": "a b"}, {"q": "c"}]
    (tmp_path / "items.json").write_text(json.dumps(data), encoding="utf-8")
    tokenizer = _StartSensitiveTokenizer()

    result = Pipeline(chunk_size=7, overlap=2, tokenizer=tokenizer, dedupe=False).run(
        str(tmp_path)
    )

    # "q: c" alone costs 9 tokens, so the chunker's own in-budget span stays.
    assert result.chunks == ["x: a b", "b\n\nq: c"]
    assert all(len(tokenizer(chunk)) <= 7 for chunk in result.chunks)


READER_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "readers"


@pytest.mark.parametrize(
    "name",
    ["quoted.csv", "latin1.csv", "data.tsv", "array.json", "object.json"],
)
def test_record_readers_match_golden_output(name):
    # BOMs, quotes, multiline cells, CRLF and lone CR, ragged rows, fence-like values,
    # and invalid UTF-8; the .expected files hold the pre-streaming readers' output.
    path = READER_FIXTURES / name
    expected = (READER_FIXTURES / f"{name}.expected").read_bytes().decode("utf-8")

    assert DEFAULT_READERS[path.suffix](path) == expected


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_record_readers_do_not_hold_the_file_several_times(tmp_path, suffix):
    path = tmp_path / f"rows{suffix}"
    if suffix == ".csv":
        path.write_text(
            "id,name,body\n"
            + "\n".join(f'{i},"value {i}",{"w" * 20}' for i in range(20000)),
            encoding="utf-8",
        )
    else:
        records = [
            {"id": i, "name": f"value {i}", "body": "w" * 20} for i in range(20000)
        ]
        path.write_text(json.dumps(records), encoding="utf-8")

    tracemalloc.start()
    try:
        text = DEFAULT_READERS[suffix](path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # Parsing everything up front (rows, or the whole JSON document) peaked at 9-13x.
    assert peak < 6 * len(text)


def test_csv_read_keeps_a_limit_other_code_sets_meanwhile(tmp_path, monkeypatch):
    import preembed.readers as readers

    path = tmp_path / "notes.csv"
    path.write_text("id,note\n1,short\n", encoding="utf-8")
    inline = readers._inline

    def other_thread_sets_limit(value: str) -> str:
        # Another thread changes the process-wide limit while the file parses.
        csv.field_size_limit(54_321)
        return inline(value)

    monkeypatch.setattr(readers, "_inline", other_thread_sets_limit)
    original = csv.field_size_limit()
    try:
        assert DEFAULT_READERS[".csv"](path) == "id: 1\nnote: short"
        assert csv.field_size_limit() == 54_321
    finally:
        csv.field_size_limit(original)


@pytest.mark.parametrize(
    "name", ["array.json", "object.json", "numbers.json", "invalid.json"]
)
def test_json_parses_the_same_across_read_boundaries(tmp_path, monkeypatch, name):
    import preembed.readers as readers

    if name in ("numbers.json", "invalid.json"):
        path = tmp_path / name
        body = (
            "[1, 22, 333.5, -4444e1, 1.25e+2, true]"
            if name == "numbers.json"
            else "[1, 2 3]"
        )
        path.write_text(f"\ufeff {body} \n", encoding="utf-8")
    else:
        path = READER_FIXTURES / name

    def read() -> str:
        try:
            return readers.read_json(path)
        except ValueError as error:
            return f"error: {error}"

    whole = read()
    if name != "invalid.json":
        # Valid input must parse from the pieces, never via the whole-file fallback.
        monkeypatch.setattr(readers, "_read_structured", None)
    # Pieces of a few characters split numbers, literals, and strings mid-value.
    for size in (1, 2, 3, 4, 5, 6, 7):
        monkeypatch.setattr(readers, "_JSON_READ_CHARS", size)
        assert read() == whole
    if name == "numbers.json":
        assert whole == "1\n\n22\n\n333.5\n\n-44440.0\n\n125.0\n\ntrue"
