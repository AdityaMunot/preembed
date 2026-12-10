"""Tests for Markdown frontmatter handling."""

from __future__ import annotations

import os
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import pytest

from preembed import DocumentInfo, Pipeline

BODY = " ".join(f"Agents coordinate tools and memory in step {i}." for i in range(40))


def _run(text: str, **options):
    return Pipeline(chunk_size=1000, overlap=0, **options).run(text)


def test_default_keeps_descriptive_frontmatter_values_as_text():
    block = "---\ntitle: Setup\ndescription: Install the CLI.\ntags: [a, b]\n---\n"
    result = _run(f"{block}# Heading\n\n{BODY}")
    assert result.chunks[0].startswith("Setup\n\nInstall the CLI.\n\n# Heading")
    assert "title:" not in result.chunks[0] and "tags" not in result.chunks[0]


def test_strip_mode_removes_frontmatter_entirely():
    result = _run(f"---\ntitle: Setup\n---\n# Heading\n\n{BODY}", frontmatter="strip")
    assert result.chunks[0].startswith("# Heading")


def test_frontmatter_without_descriptive_values_leaves_only_the_body():
    result = _run(f"---\nslug: setup\nweight: 3\n---\n{BODY}")
    assert result.chunks[0].startswith("Agents coordinate")


def test_keep_mode_leaves_frontmatter_in_text():
    result = _run(f"---\ntitle: Setup\n---\n{BODY}", frontmatter="keep")
    assert "title: Setup" in result.chunks[0]


def test_toml_bom_and_dots_closer_are_recognised():
    toml = _run(f'+++\ntitle = "Setup"\n+++\n{BODY}')
    bom = _run(f"\ufeff\n---\ntitle: Setup\n...\n{BODY}")
    for result in (toml, bom):
        assert "title" not in result.chunks[0]
        assert result.chunks[0].startswith("Setup\n\nAgents coordinate")


@pytest.mark.parametrize(
    "text",
    [
        f"---\ntitle: Setup\n{BODY}",  # never closed
        f"Intro\n---\ntitle: Setup\n---\n{BODY}",  # not at the start
        f"---\njust prose here\n---\n{BODY}",  # a rule around prose
    ],
)
def test_malformed_frontmatter_stays_text(text):
    assert "---" in _run(text).chunks[0]


def test_thematic_break_with_one_key_like_line_keeps_all_text():
    text = "---\nThis is a rule\ntitle: looks like yaml\n---\nBody stays."
    chunk = _run(text).chunks[0]
    assert "This is a rule" in chunk and "title: looks like yaml" in chunk
    assert "Body stays." in chunk


def test_invalid_frontmatter_option():
    with pytest.raises(ValueError, match="frontmatter"):
        Pipeline(frontmatter="drop").run("text")


def test_parsed_values_reach_keep_function(tmp_path: Path):
    (tmp_path / "a.md").write_text(
        "---\ntitle: 'Quoted'\ntags:\n  - x\n  - y\nnested:\n  k: v\n---\n" + BODY
    )
    (tmp_path / "b.md").write_text(BODY)
    seen: list[DocumentInfo] = []

    def keep(info: DocumentInfo) -> int:
        seen.append(info)
        return 0

    def group(info: DocumentInfo) -> None:
        seen.append(info)

    Pipeline(keep=keep).run(str(tmp_path))
    Pipeline(group=group).run(f"---\ntitle: Raw\n---\n{BODY}")
    assert seen[0].frontmatter == {
        "title": "Quoted",
        "tags": ["x", "y"],
        "nested": "k: v",
    }
    assert seen[-1].frontmatter == {"title": "Raw"}


def _versions(root: Path, dates: dict[str, str]) -> Path:
    for name, date in dates.items():
        page = root / name / "page.md"
        page.parent.mkdir(parents=True)
        page.write_text(f"---\nupdated: {date}\n---\n{BODY} Version {name}.")
        os.utime(page, (1_700_000_000, 1_700_000_000))
    return root


def test_keep_newest_uses_frontmatter_dates_when_mtimes_match(tmp_path: Path):
    docs = _versions(tmp_path, {"a": "2024-01-05", "b": "2025-03-01T10:00:00Z"})
    for keep, winner in (("newest", "b"), ("oldest", "a")):
        result = Pipeline(chunk_size=1000, overlap=0, keep=keep).run(str(docs))
        assert [m.source_document for m in result.chunk_metadata] == [
            f"{winner}/page.md"
        ]
        assert not result.warnings


def test_keep_warns_when_frontmatter_dates_do_not_help(tmp_path: Path):
    docs = _versions(tmp_path, {"a": "2024-01-05", "b": "2024-01-05"})
    result = Pipeline(keep="newest").run(str(docs))
    assert any(w.startswith("keep_policy_unreliable") for w in result.warnings)


def test_group_superseded_files_are_not_stripped_into_results(tmp_path: Path):
    docs = _versions(tmp_path, {"a": "2024-01-05", "b": "2025-01-05"})
    result = Pipeline(keep="newest", group=lambda info: "page").run(str(docs))
    assert result.superseded == {"a/page.md": "b/page.md"}
    assert all("updated" not in chunk for chunk in result.chunks)


def test_stream_strips_frontmatter_and_ranks_by_it(tmp_path: Path):
    docs = _versions(tmp_path, {"a": "2024-01-05", "b": "2025-01-05"})
    batches = list(
        Pipeline(chunk_size=1000, overlap=0, keep="newest").stream(str(docs))
    )
    chunks = [c for batch in batches for c in batch.chunks]
    assert len(chunks) == 1 and "updated" not in chunks[0] and "Version b" in chunks[0]


def _parsed(tmp_path: Path, block: str) -> dict:
    # newline="" keeps CRLF blocks byte-exact on Windows.
    (tmp_path / "a.md").write_text(f"{block}\n{BODY}", encoding="utf-8", newline="")
    (tmp_path / "b.md").write_text(BODY, encoding="utf-8")
    seen: list[DocumentInfo] = []

    def keep(info: DocumentInfo) -> int:
        seen.append(info)
        return 0

    Pipeline(keep=keep).run(str(tmp_path))
    return next(info.frontmatter for info in seen if info.name == "a.md")


def test_url_in_block_is_not_a_key(tmp_path: Path):
    # An unkeyed line means the block is prose, not frontmatter.
    assert _parsed(tmp_path, "---\ntitle: Setup\nhttps://example.com\n---") == {}
    assert "https" not in _parsed(tmp_path, "---\nlink: https://example.com\n---")


def test_toml_tables_do_not_leak_into_root(tmp_path: Path):
    values = _parsed(
        tmp_path, '+++\ndate = "2024-01-01"\n[params]\ndate = "2030-01-01"\n+++'
    )
    assert values["date"] == "2024-01-01"
    assert "2030-01-01" in values["params"]


def test_toml_indented_assignments(tmp_path: Path):
    values = _parsed(tmp_path, '+++\n  title = "A"\n\tdraft = true\n+++')
    assert values == {"title": "A", "draft": "true"}


def test_trailing_comments_are_stripped_outside_quotes(tmp_path: Path):
    values = _parsed(
        tmp_path,
        '---\nupdated: "2025-01-05" # c\nname: x # c\ntag: "a # b"\n'
        "list: [a, 'b'] # c\n---",
    )
    assert values == {
        "updated": "2025-01-05",
        "name": "x",
        "tag": "a # b",
        "list": ["a", "b"],
    }


def test_frontmatter_never_closed_gives_no_values(tmp_path: Path):
    padding = "\n".join(f"key{i}: value" for i in range(1500))
    values = _parsed(tmp_path, f"---\nupdated: 2025-01-05\n{padding}")
    assert values == {}


# A long header that closes past the first 8,192 bytes, and a CR-only header: both
# parse when the document is read, so ranking must see the same values.
_LONG_HEADER = "---\nupdated: 2025-01-05\n{}\n---\n".format(
    "\n".join(f"key{i:04d}: value" for i in range(568))
)
_CR_HEADER = "---\rupdated: 2025-01-05\r---\r"


@pytest.mark.parametrize("header", [_LONG_HEADER, _CR_HEADER], ids=["long", "cr"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_keep_newest_ranks_by_header_the_document_read_parses(
    tmp_path: Path, header: str, streaming: bool, workers: int
):
    if header is _LONG_HEADER:
        assert 8192 < len(header.encode()) < 8700
    (tmp_path / "a.md").write_text(header + BODY, newline="")
    (tmp_path / "b.md").write_text(f"---\nupdated: 2020-01-01\n---\n{BODY}")
    # Equal, older file times: only a.md's frontmatter date can make it newest.
    old = datetime(2015, 1, 1, tzinfo=timezone.utc).timestamp()
    for name in ("a.md", "b.md"):
        os.utime(tmp_path / name, (old, old))

    pipeline = Pipeline(keep="newest", frontmatter="strip", max_workers=workers)
    if streaming:
        results = list(pipeline.stream(str(tmp_path), batch_size=1))
    else:
        results = [pipeline.run(str(tmp_path))]

    duplicates = [d for result in results for d in result.duplicates]
    assert duplicates
    assert {d.kept.source_document for d in duplicates} == {"a.md"}


def test_frontmatter_longer_than_the_cap_is_ignored_with_a_warning(tmp_path: Path):
    padding = "\n".join(f"key{i:06d}: value" for i in range(70_000))
    with pytest.warns(UserWarning, match="not closed within 1048576 characters"):
        values = _parsed(tmp_path, f"---\nupdated: 2025-01-05\n{padding}\n---")
    assert values == {}


def test_toml_table_header_with_comment(tmp_path: Path):
    values = _parsed(
        tmp_path,
        '+++\ndate = "2024-01-01"\n[params] # metadata\ndate = "2030-01-01"\n'
        '[[authors.list]] # more\nname = "x"\n+++',
    )
    assert values["date"] == "2024-01-01"
    assert set(values) == {"date", "params", "authors.list"}


def test_toml_multiline_strings_are_values(tmp_path: Path):
    values = _parsed(
        tmp_path,
        '+++\ntitle = "T"\nsummary = """\nupdated = "2030-01-01"\nmore\n"""\n'
        'note = \'\'\'\ndate = 1\n\'\'\'\none = """inline"""\nafter = "x"\n+++',
    )
    assert values == {
        "title": "T",
        "summary": 'updated = "2030-01-01"\nmore\n',
        "note": "date = 1\n",
        "one": "inline",
        "after": "x",
    }


def test_hash_inside_quoted_array_elements_is_kept(tmp_path: Path):
    yaml = _parsed(tmp_path, "---\ntags: [\"a # b\", 'c # d', e] # note\n---")
    assert yaml == {"tags": ["a # b", "c # d", "e"]}
    toml = _parsed(tmp_path, '+++\ntags = ["a \\" # b", "c"] # note\n+++')
    assert toml == {"tags": ['a \\" # b', "c"]}


def test_keep_compares_frontmatter_dates_across_utc_offsets(tmp_path: Path):
    # Local clocks read a > c > b, but in UTC a (04:30) < c (04:45) < b (05:00).
    docs = _versions(
        tmp_path,
        {
            "a": "2025-01-05T10:00:00+05:30",
            "b": "2025-01-05 05:00Z",
            "c": "2025-01-05T00:15:00-0430",
        },
    )
    for keep, winner in (("newest", "b"), ("oldest", "a")):
        result = Pipeline(chunk_size=1000, overlap=0, keep=keep).run(str(docs))
        assert [m.source_document for m in result.chunk_metadata] == [
            f"{winner}/page.md"
        ]


def test_frontmatter_time_skips_unparseable_dates():
    from preembed.frontmatter import frontmatter_time

    assert frontmatter_time({"updated": "2025-02-30", "date": "2024-01-01"}) == (
        datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp()
    )
    assert frontmatter_time({"updated": "soon", "lastmod": 20250105}) is None


def test_yaml_block_scalars_and_crlf_line_endings(tmp_path: Path):
    values = _parsed(
        tmp_path,
        "---\r\ntitle: A\r\ndesc: |\r\n  line one\r\n  line two\r\n"
        "fold: >-\r\n  a\r\n  b\r\nempty:\r\n---",
    )
    assert values == {
        "title": "A",
        "desc": "line one\nline two",
        "fold": "a b",
        "empty": "",
    }


def test_toml_multiline_string_inside_table_stays_in_table(tmp_path: Path):
    values = _parsed(
        tmp_path,
        '+++\ntitle = "T"\n[params]\n# note\ntext = """\ndate = 1\n"""\n+++',
    )
    assert values == {
        "title": "T",
        "params": '# note\ntext = """\ndate = 1\n"""',
    }


@pytest.mark.parametrize(
    "make_block",
    [
        # Long table header line: the old header regex backtracked cubically.
        lambda n: f"+++\n[{' ' * n}a{' ' * n}\nk = 1\n+++",
        # Long line of quoted values: escape checks copied the line prefix each time.
        lambda n: "---\nk: " + '"a" ' * (n * 30) + "\n---",
    ],
)
def test_hostile_frontmatter_parses_in_linear_time(make_block):
    # Compare growth instead of a fixed time limit, so slow or traced CI runners
    # (coverage) do not fail it: 4x the input costs about 4x when linear, 16x when
    # quadratic.
    def best_time(n: int) -> float:
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            result = _run(f"{make_block(n)}\n{BODY}")
            best = min(best, time.perf_counter() - started)
        assert result.chunks[0].startswith("Agents")
        return best

    small, large = best_time(2_500), best_time(10_000)
    assert large < 8 * small + 0.05


def test_toml_table_name_is_trimmed(tmp_path: Path):
    values = _parsed(tmp_path, '+++\n[  params  ] # c\ndate = "2030-01-01"\n+++')
    assert set(values) == {"params"}


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ("description: Install the CLI\n  with pip.", "Install the CLI with pip."),
        ('description: "Install the CLI\n  with pip."', "Install the CLI with pip."),
        (
            "description: |\n  First part.\n\n  Second part.",
            "First part.\n\nSecond part.",
        ),
        ("description: >\n  Folded\n  line.\n\n  Next.", "Folded line.\nNext."),
    ],
)
def test_multiline_description_is_kept_whole(block, expected):
    result = _run(f"---\n{block}\n---\n{BODY}")
    assert result.chunks[0].startswith(expected)


def test_frontmatter_check_does_not_copy_the_document():
    from preembed.frontmatter import split_frontmatter

    # Leading blanks past one scan window, with the opener straddling its end.
    lead = " \u3000\n" * 1365
    assert split_frontmatter(f"\ufeff{lead}---\na: 1\n---\nbody")[0] == {"a": "1"}
    document = "\ufeff \n" + "word " * 2_000_000
    tracemalloc.start()
    try:
        assert split_frontmatter(document) == ({}, document)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < len(document) // 10
