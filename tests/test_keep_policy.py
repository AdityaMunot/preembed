"""Tests for the dedupe keep policy and duplicate reporting."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from preembed import DocumentInfo, Pipeline
from preembed.cli import main

BASE = " ".join(f"Agents coordinate tools and memory in step {i}." for i in range(60))
DAY = 86_400


def _versioned_docs(root: Path) -> Path:
    """Same page in three releases; each changes one fact. v1 is oldest on disk."""
    docs = root / "docs"
    for age, (version, seconds) in enumerate((("v1", 30), ("v2", 60), ("v10", 90))):
        page = docs / version / "config.md"
        page.parent.mkdir(parents=True)
        page.write_text(f"{BASE} The default timeout is {seconds} seconds.")
        modified = 1_700_000_000 + age * DAY
        os.utime(page, (modified, modified))
    (docs / "zz-unique.md").write_text("A different page about billing. " * 20)
    return docs


def _run(docs: Path, keep) -> list[str]:
    result = Pipeline(chunk_size=1000, overlap=0, keep=keep).run(str(docs))
    return [m.source_document for m in result.chunk_metadata]


def _version_key(doc: DocumentInfo) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", doc.name.split("/")[0]))


@pytest.mark.parametrize(
    ("keep", "kept"),
    [
        ("first", "v1/config.md"),  # input (sorted path) order
        ("newest", "v10/config.md"),
        ("oldest", "v1/config.md"),
        (_version_key, "v10/config.md"),
    ],
)
def test_keep_policy_selects_surviving_copy(tmp_path: Path, keep, kept):
    assert _run(_versioned_docs(tmp_path), keep) == [kept, "zz-unique.md"]


def test_custom_keep_overrides_alphabetical_version_order(tmp_path: Path):
    docs = _versioned_docs(tmp_path)
    for page in docs.glob("v*/config.md"):
        os.utime(page, (1_700_000_000, 1_700_000_000))

    # "v10" sorts before "v2" as text; the version key still prefers v10.
    assert _run(docs, _version_key)[0] == "v10/config.md"


def test_duplicates_report_kind_and_kept_copy(tmp_path: Path):
    result = Pipeline(chunk_size=1000, overlap=0, keep="newest").run(
        str(_versioned_docs(tmp_path))
    )

    pairs = {
        (d.kind, d.removed.source_document, d.kept.source_document)
        for d in result.duplicates
    }
    assert pairs == {
        ("near_duplicate", "v1/config.md", "v10/config.md"),
        ("near_duplicate", "v2/config.md", "v10/config.md"),
    }
    assert all(0.9 <= d.similarity < 1.0 for d in result.duplicates)


def test_close_modification_times_warn_and_keep_input_order(tmp_path: Path):
    docs = _versioned_docs(tmp_path)
    # Seconds apart, as after a git clone: not evidence of which copy is newer.
    for age, page in enumerate(sorted(docs.rglob("*.md"))):
        os.utime(page, (1_700_000_000 + age, 1_700_000_000 + age))

    result = Pipeline(chunk_size=1000, overlap=0, keep="newest").run(str(docs))

    assert result.chunk_metadata[0].source_document == "v1/config.md"
    assert any(w.startswith("keep_policy_unreliable") for w in result.warnings)


def test_stream_applies_keep_policy_across_batches(tmp_path: Path):
    for age, version in enumerate(("v1", "v2", "v10")):
        page = tmp_path / version / "config.md"
        page.parent.mkdir()
        page.write_text(BASE)
        modified = 1_700_000_000 + age * DAY
        os.utime(page, (modified, modified))
    pipeline = Pipeline(chunk_size=1000, overlap=0, keep="newest")

    batches = list(pipeline.stream(str(tmp_path), batch_size=1))

    kept = [m.source_document for b in batches for m in b.chunk_metadata]
    assert kept == ["v10/config.md"]


def test_stream_reports_cross_batch_exact_duplicates(tmp_path: Path):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(BASE)

    batches = list(
        Pipeline(chunk_size=1000, overlap=0).stream(str(tmp_path), batch_size=1)
    )

    [duplicate] = [d for b in batches for d in b.duplicates]
    assert duplicate.kind == "exact"
    assert (duplicate.removed.source_document, duplicate.kept.source_document) == (
        "b.md",
        "a.md",
    )


def test_keep_policy_validation(tmp_path: Path):
    (tmp_path / "a.md").write_text(BASE)
    (tmp_path / "b.md").write_text(BASE)

    with pytest.raises(ValueError, match="keep must be one of"):
        Pipeline(keep="latest").run(str(tmp_path))
    with pytest.raises(TypeError, match="keep must be"):
        Pipeline(keep=3).run(str(tmp_path))  # type: ignore[arg-type]

    def broken(doc: DocumentInfo) -> int:
        raise RuntimeError("boom")

    with pytest.raises(ValueError, match="keep function failed for 'a.md'"):
        Pipeline(keep=broken).run(str(tmp_path))


def test_cli_keep_loads_function_from_file(tmp_path: Path, capsys):
    docs = _versioned_docs(tmp_path)
    policy = tmp_path / "policy.py"
    policy.write_text(
        "import re\n"
        "def by_version(doc):\n"
        "    top = doc.name.split('/')[0]\n"
        "    return tuple(int(n) for n in re.findall(r'\\d+', top))\n"
    )

    code = main(
        ["check", str(docs), "--keep", f"{policy}:by_version", "--format", "json"]
    )

    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary["duplicates"] == {"near_duplicate": 2}
    assert {pair["kept"] for pair in summary["near_duplicates"]} == {"v10/config.md#0"}


@pytest.mark.parametrize("spec", ["latest", "missing_module_xyz:rank", "os:sep"])
def test_cli_rejects_bad_keep_spec(tmp_path: Path, spec: str, capsys):
    (tmp_path / "a.md").write_text(BASE)

    assert main(["check", str(tmp_path), "--keep", spec]) == 2
    assert "--keep" in capsys.readouterr().err


def _page(doc: DocumentInfo) -> str | None:
    """'v2/config.md' -> 'config.md'; files outside a version folder are not grouped."""
    parts = doc.name.split("/", 1)
    return parts[1] if len(parts) == 2 else None


def test_group_keeps_only_preferred_version_of_each_document(tmp_path: Path):
    docs = _versioned_docs(tmp_path)
    pipeline = Pipeline(chunk_size=1000, overlap=0, keep=_version_key, group=_page)

    result = pipeline.run(str(docs))
    streamed = list(pipeline.stream(str(docs), batch_size=1))

    expected = {"v1/config.md": "v10/config.md", "v2/config.md": "v10/config.md"}
    assert result.superseded == expected
    assert result.duplicates == []
    assert [m.source_document for m in result.chunk_metadata] == [
        "v10/config.md",
        "zz-unique.md",
    ]
    assert streamed[0].superseded == expected
    assert sorted(m.source_document for b in streamed for m in b.chunk_metadata) == [
        "v10/config.md",
        "zz-unique.md",
    ]


def test_group_function_errors_are_reported(tmp_path: Path):
    (tmp_path / "a.md").write_text(BASE)

    def broken(doc: DocumentInfo) -> list[str]:
        return [doc.name]  # unhashable

    with pytest.raises(ValueError, match="group function failed for 'a.md'"):
        Pipeline(group=broken).run(str(tmp_path))
    with pytest.raises(TypeError, match="group must be"):
        Pipeline(group="pages").run(str(tmp_path))  # type: ignore[arg-type]


def test_cli_group_skips_older_versions(tmp_path: Path, capsys):
    docs = _versioned_docs(tmp_path)
    policy = tmp_path / "policy.py"
    policy.write_text(
        "def page(doc):\n"
        "    parts = doc.name.split('/', 1)\n"
        "    return parts[1] if len(parts) == 2 else None\n"
    )

    code = main(["check", str(docs), "--keep", "newest", "--group", f"{policy}:page"])

    out = capsys.readouterr().out
    assert code == 0
    assert "superseded docs:    2 other versions skipped" in out


def test_group_never_reads_superseded_files(tmp_path: Path, monkeypatch):
    from preembed.readers import DEFAULT_READERS

    docs = _versioned_docs(tmp_path)
    read = []
    original = DEFAULT_READERS[".md"]
    monkeypatch.setitem(
        DEFAULT_READERS,
        ".md",
        lambda path: read.append(path.relative_to(docs).as_posix()) or original(path),
    )

    Pipeline(keep=_version_key, group=_page).run(str(docs))

    assert sorted(read) == ["v10/config.md", "zz-unique.md"]


def test_stream_reports_true_kind_for_copies_of_removed_chunks(tmp_path: Path):
    near = BASE.replace("step 3.", "stage 3.")
    (tmp_path / "a.md").write_text(BASE)
    (tmp_path / "b.md").write_text(near)  # near duplicate of a.md, same batch
    (tmp_path / "c.md").write_text(near)  # exact copy of b.md, next batch

    batches = list(
        Pipeline(chunk_size=1000, overlap=0).stream(str(tmp_path), batch_size=2)
    )

    assert len(batches) == 2
    [early], [late] = batches[0].duplicates, batches[1].duplicates
    assert early.kind == late.kind == "near_duplicate"
    assert late.similarity == early.similarity < 1.0
    assert late.kept.source_document == "a.md"


def test_cli_policy_file_can_define_dataclasses(tmp_path: Path):
    (tmp_path / "a.md").write_text(BASE)
    policy = tmp_path / "policy.py"
    policy.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class Rank:\n"
        "    value: int\n\n"
        "def rank(doc):\n"
        "    return Rank(1).value\n"
    )

    assert main(["check", str(tmp_path), "--keep", f"{policy}:rank"]) == 0


def test_cli_export_prints_keep_fallback_warning(tmp_path: Path, capsys):
    docs = _versioned_docs(tmp_path)
    for page in docs.rglob("*.md"):
        os.utime(page, (1_700_000_000, 1_700_000_000))

    code = main(
        ["export", str(docs), "--keep", "newest", "-o", str(tmp_path / "o.jsonl")]
    )

    assert code == 0
    assert "warning: keep_policy_unreliable" in capsys.readouterr().err


@pytest.mark.parametrize("keep", ["first", "newest"])
def test_run_releases_dedupe_temporaries_before_scoring(tmp_path, monkeypatch, keep):
    import inspect

    for name, age in (("a.md", 0), ("b.md", 1)):
        (tmp_path / name).write_text(BASE)
        os.utime(tmp_path / name, (1_700_000_000 + age * DAY,) * 2)
    score = Pipeline._score
    alive: list[str] = []

    def checking_score(self, *args):
        run_frame = inspect.currentframe().f_back
        temporaries = {"order", "matches", "retained", "kept", "ordered_chunks"}
        alive.extend(sorted(temporaries & set(run_frame.f_locals)))
        alive.extend(["chunk_document"] * bool(run_frame.f_locals["chunk_document"]))
        return score(self, *args)

    monkeypatch.setattr(Pipeline, "_score", checking_score)
    result = Pipeline(keep=keep).run(str(tmp_path))

    assert len(result.duplicates) == 1
    assert alive == []
