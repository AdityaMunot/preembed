"""Pipeline I/O tests: encoding, traversal, and offset edge cases."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest


from preembed import (
    Chunk,
    ChunkMetadata,
    DuplicateInfo,
    Pipeline,
    PipelineMetrics,
    PipelineResult,
    PipelineStats,
    ScoreConfig,
    score_chunks,
)


def test_pipeline_handles_non_utf8_file(tmp_path: Path):
    bad = tmp_path / "latin1.txt"
    bad.write_bytes("café résumé".encode("latin-1"))

    result = Pipeline().run(str(tmp_path))

    assert result.stats.total_documents >= 1


def test_pipeline_skips_hidden_files(tmp_path: Path):
    (tmp_path / "visible.txt").write_text(
        "visible document content " * 50, encoding="utf-8"
    )
    (tmp_path / ".hidden.txt").write_text("hidden content", encoding="utf-8")

    result = Pipeline().run(str(tmp_path))

    sources = {meta.source_document for meta in result.chunk_metadata}
    assert "visible.txt" in sources
    assert ".hidden.txt" not in sources


def test_pipeline_loads_docs_site_formats(tmp_path: Path):
    for name in ("guide.mdx", "api.rst", "manual.adoc"):
        (tmp_path / name).write_text(f"{name} body text " * 40, encoding="utf-8")

    result = Pipeline().run(str(tmp_path))

    sources = {meta.source_document for meta in result.chunk_metadata}
    assert sources == {"guide.mdx", "api.rst", "manual.adoc"}
    assert result.warnings == []


def test_pipeline_warns_about_skipped_files(tmp_path: Path):
    (tmp_path / "doc.md").write_text("markdown content " * 40, encoding="utf-8")
    for name in ("a.ipynb", "b.ipynb", "logo.png"):
        (tmp_path / name).write_bytes(b"\x89binary")

    result = Pipeline().run(str(tmp_path))
    batches = list(Pipeline().stream(str(tmp_path)))

    expected = "skipped_unsupported_files: 3 (.ipynb=2, .png=1)"
    assert result.warnings == [expected]
    assert batches[0].warnings == [expected]


def test_stream_keeps_skip_warning_past_empty_batches(tmp_path: Path):
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    (tmp_path / "b.txt").write_text("streamed content " * 40, encoding="utf-8")
    (tmp_path / "c.ipynb").write_bytes(b"{}")

    batches = list(Pipeline().stream(str(tmp_path), batch_size=1))

    assert [b.warnings for b in batches] == [
        ["skipped_unsupported_files: 1 (.ipynb=1)"]
    ]
    assert batches[0].stats.total_chunks > 0


def test_stream_reports_folder_with_only_unsupported_files(tmp_path: Path):
    (tmp_path / "notebook.ipynb").write_bytes(b"{}")

    batches = list(Pipeline().stream(str(tmp_path)))

    assert len(batches) == 1
    assert batches[0].chunks == []
    assert batches[0].warnings == ["skipped_unsupported_files: 1 (.ipynb=1)"]


def test_pipeline_bounds_recursion_depth(tmp_path: Path):
    deep = tmp_path
    for index in range(15):
        deep = deep / f"level{index}"
        deep.mkdir()
    (deep / "deep.txt").write_text("ignored deep content", encoding="utf-8")
    (tmp_path / "shallow.txt").write_text("shallow content " * 20, encoding="utf-8")

    result = Pipeline().run(str(tmp_path))

    sources = {meta.source_document for meta in result.chunk_metadata}
    assert any(name.startswith("shallow") for name in sources)


def test_pipeline_offsets_after_aggressive_cleaning(tmp_path: Path):
    raw = (
        "<html><body>"
        + ("<script>noise</script>" * 50)
        + "Real content here. " * 30
        + "</body></html>"
    )
    file = tmp_path / "noisy.html"
    file.write_text(raw, encoding="utf-8")

    result = Pipeline().run(str(file))

    assert result.chunks
    for meta in result.chunk_metadata:
        assert meta.start_offset >= 0
        assert meta.end_offset >= meta.start_offset


def test_pipeline_handles_empty_file(tmp_path: Path):
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    result = Pipeline().run(str(empty))
    assert result.stats.total_chunks == 0


def test_pipeline_handles_broken_symlink(tmp_path: Path):
    link = tmp_path / "broken.txt"
    link.symlink_to(tmp_path / "nonexistent.txt")
    (tmp_path / "real.txt").write_text("real content " * 30, encoding="utf-8")

    result = Pipeline().run(str(tmp_path))

    sources = {m.source_document for m in result.chunk_metadata}
    assert "real.txt" in sources
    assert "broken.txt" not in sources


def test_pipeline_does_not_follow_symlinks_out_of_the_folder(tmp_path: Path, caplog):
    caplog.set_level(logging.DEBUG, logger="preembed")
    corpus = tmp_path / "corpus"
    secrets = tmp_path / "secrets"
    corpus.mkdir()
    secrets.mkdir()
    (secrets / "key.txt").write_text("secret token " * 30, encoding="utf-8")
    (corpus / "real.txt").write_text("real content " * 30, encoding="utf-8")
    (corpus / "inside.txt").symlink_to(corpus / "real.txt")
    (corpus / "outside.txt").symlink_to(secrets / "key.txt")
    (corpus / "linked_dir").symlink_to(secrets, target_is_directory=True)
    (corpus / "loop").symlink_to(corpus, target_is_directory=True)

    pipeline = Pipeline(dedupe=False)
    for result in (pipeline.run(str(corpus)), *pipeline.stream(str(corpus))):
        sources = {m.source_document for m in result.chunk_metadata}
        assert sources == {"real.txt", "inside.txt"}
    skipped = {
        Path(r.document).name
        for r in caplog.records
        if getattr(r, "event", "") == "document_symlink"
    }
    assert skipped == {"outside.txt", "linked_dir", "loop"}


def test_report_json_with_special_chars(tmp_path: Path):
    src = tmp_path / "input.txt"
    src.write_text(
        'Special chars: <script>alert("xss")</script> & "quotes" apostrophe ' * 20,
        encoding="utf-8",
    )
    result = Pipeline().run(str(src))
    target = tmp_path / "report.json"
    result.save_report(str(target))
    assert target.exists()
    import json

    data = json.loads(target.read_text(encoding="utf-8"))
    assert "chunks" in data


def test_report_markdown_with_special_chars(tmp_path: Path):
    src = tmp_path / "input.md"
    src.write_text(
        "## Heading\n\n" + ("Content with `code` and *markdown* " * 30),
        encoding="utf-8",
    )
    result = Pipeline().run(str(src))
    target = tmp_path / "report.md"
    result.save_report(str(target))
    assert target.exists()
    text = target.read_text(encoding="utf-8")
    assert "# preembed Diagnostics Report" in text


def test_markdown_report_fence_contains_backticks_in_chunks(tmp_path: Path):
    result = Pipeline(dedupe=False).run("intro ```` and ``` " * 20)
    target = tmp_path / "report.md"
    result.save_report(str(target))
    text = target.read_text(encoding="utf-8")
    assert "`````text\n" in text
    assert "\n```text\n" not in text


def test_report_html_with_special_chars(tmp_path: Path):
    src = tmp_path / "input.html"
    src.write_text(
        "<p>HTML &amp; entities &lt;tag&gt;</p> " * 30,
        encoding="utf-8",
    )
    result = Pipeline().run(str(src))
    target = tmp_path / "report.html"
    result.save_report(str(target))
    assert target.exists()
    text = target.read_text(encoding="utf-8")
    assert "<!doctype html>" in text


def test_report_without_scoring(tmp_path: Path):
    src = tmp_path / "input.txt"
    src.write_text("hello world " * 50, encoding="utf-8")
    result = Pipeline(score=False).run(str(src))
    target = tmp_path / "report.json"
    result.save_report(str(target))
    assert target.exists()
    import json

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["chunks"][0]["score"] is None


def test_mixed_language_scoring():

    chunks = [
        "这是中文文本的一个测试 " * 20,
        "Ceci est un test en français avec des accents " * 10,
        "Dies ist ein deutscher Textblock für Qualitätstests " * 10,
    ]
    scored = score_chunks(chunks)
    assert len(scored) == 3
    for chunk in scored:
        assert 0.0 <= chunk.score <= 1.0


def test_pipeline_accepts_raw_text_longer_than_a_path():
    text = " ".join(f"word{i}" for i in range(2000))

    result = Pipeline(chunk_size=500, overlap=0).run(text)

    assert result.stats.total_chunks == 4


def test_unscored_report_keeps_code_language(tmp_path: Path):
    code = "\n".join(f"value_{i} = {i}" for i in range(40))
    result = Pipeline(chunk_size=20, overlap=0, score=False).run(
        f"```python\n{code}\n```"
    )
    report = tmp_path / "report.json"

    result.save_report(str(report))

    chunks = json.loads(report.read_text())["chunks"]
    assert {chunk["code_language"] for chunk in chunks[1:]} == {"python"}


def test_pipeline_reraises_unrelated_path_errors(monkeypatch):
    def deny(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "exists", deny)

    with pytest.raises(PermissionError):
        Pipeline().run("some/protected/path")


def _html_report(result, tmp_path: Path) -> str:
    target = tmp_path / "report.html"
    result.save_report(str(target))
    return target.read_text(encoding="utf-8")


def test_html_report_dashboard_sections_and_counts(tmp_path: Path):
    shared = "Shared paragraph about retrieval pipelines and clean text. " * 12
    (tmp_path / "a.txt").write_text(shared, encoding="utf-8")
    (tmp_path / "b.txt").write_text(shared, encoding="utf-8")
    (tmp_path / "c.txt").write_text("Unique words here. " * 40, encoding="utf-8")
    result = Pipeline().run(str(tmp_path))
    assert result.duplicates

    text = _html_report(result, tmp_path)

    assert text.count("<svg") == 3
    assert text.count('role="img"') == 3
    for heading in (
        "Score distribution",
        "Chunk size distribution",
        "Duplicate removal",
    ):
        assert f"<h2>{heading}</h2>" in text
    assert f"exact: {sum(d.kind == 'exact' for d in result.duplicates)}" in text
    assert "threshold 0.5" in text
    assert "<td>a.txt</td>" in text and "<td>c.txt</td>" in text
    removed = result.duplicates[0].removed.source_document
    row = text.split(f"<td>{removed}</td>")[1].split("</tr>")[0]
    assert (
        f"<td>{sum(d.removed.source_document == removed for d in result.duplicates)}</td>"
        in row
    )


def test_html_report_without_scores_skips_score_chart(tmp_path: Path):
    result = Pipeline(score=False).run("hello world " * 50)

    text = _html_report(result, tmp_path)

    assert "No scores" in text
    assert text.count("<svg") == 1
    assert "<td>n/a</td>" in text


def test_html_report_empty_result(tmp_path: Path):
    from preembed.types import PipelineResult, PipelineStats

    text = _html_report(PipelineResult([], [], PipelineStats()), tmp_path)

    assert "<svg" not in text
    assert "No chunks." in text and "No documents." in text


def test_html_report_escapes_names_and_has_no_external_references(tmp_path: Path):
    result = Pipeline().run("<script>alert(1)</script> http://x.test " * 30)
    # Windows forbids < and > in filenames, so set the hostile name directly.
    for chunk in result.scored_chunks:
        chunk.source_document = "<img src=x>&.txt"

    text = _html_report(result, tmp_path)

    assert "&lt;img src=x&gt;&amp;.txt" in text
    assert "<img" not in text
    assert "<script" not in text
    assert "http://www.w3.org" not in text and 'src="http' not in text


def test_html_report_caps_document_rows_and_chunk_details(tmp_path: Path):
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(105):
        words = " ".join(f"d{i}w{j}" for j in range(30))
        (docs / f"doc{i:03}.txt").write_text(words, encoding="utf-8")
    result = Pipeline(chunk_size=10, overlap=0).run(str(docs))

    text = _html_report(result, tmp_path)

    assert result.stats.total_chunks == 315
    assert "lowest-scoring of 105 documents" in text
    assert text.count("<h3>Chunk ") == 200
    assert "Showing the first 200 of 315 chunks" in text
    assert text.count("<tr><td>doc") == 100


def test_html_report_size_bins_are_integer_ranges(tmp_path: Path):
    result = Pipeline(chunk_size=3, overlap=0).run("a b c d e f g")
    report = tmp_path / "report.html"

    result.save_report(str(report))

    content = report.read_text(encoding="utf-8")
    chart = content[
        content.index('id="size-chart"') : content.index(
            "</svg>", content.index('id="size-chart"')
        )
    ]
    assert ">1-0<" not in chart and ">1<" in chart and ">3<" in chart


def test_html_report_size_bins_match_labels_and_describe_data():
    from preembed.report import _size_section

    two = _size_section([100, 101])
    three = _size_section([100, 103, 115])

    assert "100: 1; 101: 1" in two
    assert "102-103: 1" in three and "114-115: 1" in three


def test_run_dedupe_does_not_copy_chunk_text(tmp_path: Path):
    import random
    import tracemalloc

    rng = random.Random(0)
    words = [f"w{i}" for i in range(2000)]
    for i in range(10):
        text = " ".join(rng.choices(words, k=20_000))
        (tmp_path / f"a{i}.txt").write_text(text)
        (tmp_path / f"b{i}.txt").write_text(text)
    corpus_bytes = sum(path.stat().st_size for path in tmp_path.iterdir())

    tracemalloc.start()
    try:
        result = Pipeline(score=False).run(str(tmp_path))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert len(result.duplicates) == len(result.chunks)
    # Chunks plus overlap stay near the corpus size; returning deduped text would not.
    assert peak < 2 * corpus_bytes


def test_html_report_counts_superseded_documents(tmp_path: Path):
    (tmp_path / "a.md").write_text("First page about retrieval and chunking. " * 5)
    (tmp_path / "b.md").write_text("Second page about embeddings and search. " * 5)
    result = Pipeline(group=lambda info: "page").run(str(tmp_path))
    assert result.superseded == {"b.md": "a.md"} and not result.duplicates

    text = _html_report(result, tmp_path)

    assert "superseded documents: 1" in text
    assert "No duplicates or superseded documents" not in text


def test_report_recommends_smaller_chunks_for_too_long_chunks(tmp_path: Path):
    config = ScoreConfig(too_short_below=1, too_long_above=5, ideal_min=1, ideal_max=5)
    result = Pipeline(chunk_size=50, overlap=0, score_config=config).run(
        "Long chunk with many distinct words about retrieval pipelines. " * 3
    )
    assert "too_long" in result.scored_chunks[0].warnings
    target = tmp_path / "report.json"

    result.save_report(str(target))

    recommendations = json.loads(target.read_text())["recommendations"]
    assert any("Reduce chunk_size" in rec for rec in recommendations)


REPORT_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "reports"


def _report_result(scored: bool) -> PipelineResult:
    """A fixed result (no pipeline run), so golden reports never drift with scoring."""
    texts = [
        "Intro <b>&amp;</b> text with ``` fence and café",
        'Second chunk\nwith a newline and a "quote"',
        "",
        "x " * 40,
        "Last chunk ~~~ tilde",
    ]
    metadata = [
        ChunkMetadata(f"docs/{'a' if i < 3 else 'b'}.md", i % 3, i * 10, i * 10 + 9)
        for i in range(len(texts))
    ]
    metadata[1].code_language = "python"
    chunks = [
        Chunk(
            text,
            tokens=None if i == 3 else len(text.split()),
            score=None if i == 4 else 0.1 + 0.2 * i,
            warnings=["too_short", "boilerplate"] if i == 0 else [],
            source_document=meta.source_document,
            chunk_index=meta.chunk_index,
            start_offset=meta.start_offset,
            end_offset=meta.end_offset,
            code_language=meta.code_language,
        )
        for i, (text, meta) in enumerate(zip(texts, metadata))
    ]
    return PipelineResult(
        chunks=texts,
        scored_chunks=chunks if scored else [],
        stats=PipelineStats(2, len(texts), 7.25, 0.125, 1),
        chunk_metadata=metadata,
        warnings=["skipped_unsupported_files: 1 (.png=1)"],
        duplicates=[DuplicateInfo("near_duplicate", 0.93, metadata[2], metadata[0])],
        superseded={"v1/a.md": "docs/a.md"},
        metrics=PipelineMetrics(
            load_seconds=0.5,
            score_seconds=0.25,
            input_documents=3,
            output_chunks=len(texts),
            dedupe_removal_rate=0.125,
            chunk_chars_min=0,
            chunk_chars_max=80,
            chunk_chars_mean=31.4,
            chunk_chars_p50=20,
            chunk_chars_p95=80,
            wall_seconds=1.0,
        ),
    )


@pytest.mark.parametrize("suffix", [".json", ".md", ".html"])
@pytest.mark.parametrize("scored", [True, False])
def test_streamed_reports_match_golden_files(
    tmp_path: Path, monkeypatch, suffix, scored
):
    # Small limits put batch and detail cut-offs inside the five chunks.
    monkeypatch.setattr("preembed.report._MAX_DETAIL_CHUNKS", 3)
    monkeypatch.setattr("preembed.report._JSON_CHUNK_BATCH", 2, raising=False)
    name = "scored" if scored else "unscored"
    report = tmp_path / f"report{suffix}"

    _report_result(scored).save_report(str(report))

    expected = (REPORT_FIXTURES / f"{name}{suffix}").read_text(encoding="utf-8")
    assert report.read_text(encoding="utf-8") == expected


def test_html_report_keeps_nothing_per_chunk(tmp_path: Path):
    import tracemalloc

    text = " ".join(f"word{i % 997}filler" for i in range(100_000))
    result = Pipeline(chunk_size=1, overlap=0, dedupe=False).run(text)
    chunk_bytes = sum(len(chunk) for chunk in result.chunks)

    tracemalloc.start()
    try:
        result.save_report(str(tmp_path / "report.html"))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # A tuple of chart fields per chunk peaked at several times the chunk text.
    assert peak < chunk_bytes / 2


@pytest.mark.parametrize("suffix", [".json", ".md"])
def test_reports_are_written_without_holding_every_chunk(tmp_path: Path, suffix):
    import tracemalloc

    text = " ".join(f"word{i % 997} filler" for i in range(300_000))
    result = Pipeline(chunk_size=60, overlap=0, dedupe=False).run(text)
    chunk_bytes = sum(len(chunk) for chunk in result.chunks)

    tracemalloc.start()
    try:
        result.save_report(str(tmp_path / f"report{suffix}"))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # Building the whole document first peaked at several times the chunk text.
    assert peak < chunk_bytes / 2


def test_html_report_serializes_only_the_chunks_it_shows(tmp_path: Path, monkeypatch):
    import preembed.report as report

    result = Pipeline(chunk_size=20, overlap=0, dedupe=False).run(
        " ".join(f"word{i}" for i in range(5000))
    )
    serialized = []
    real_asdict = report.asdict

    def counting_asdict(value):
        if isinstance(value, Chunk):
            serialized.append(value)
        return real_asdict(value)

    monkeypatch.setattr(report, "asdict", counting_asdict)
    result.save_report(str(tmp_path / "report.html"))

    assert len(result.scored_chunks) == 250
    assert len(serialized) == report._MAX_DETAIL_CHUNKS


def test_folder_documents_are_listed_in_path_component_order(tmp_path: Path):
    # Plain string order would put "a-b/" and "a.b/" before "a/" ("-" and "." sort
    # before "/"); paths compare component by component.
    for name in ("b.md", "ab.md", "a.b/y.md", "a-b/x.md", "a/c/d.md", "a/b.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(f"{name} content " * 20, encoding="utf-8")
    expected = ["a/b.md", "a/c/d.md", "a-b/x.md", "a.b/y.md", "ab.md", "b.md"]

    pipeline = Pipeline(dedupe=False, score=False)
    for results in ([pipeline.run(str(tmp_path))], pipeline.stream(str(tmp_path))):
        names = [m.source_document for r in results for m in r.chunk_metadata]
        assert list(dict.fromkeys(names)) == expected


def test_nested_symlinks_are_named_and_logged_by_their_folder_path(
    tmp_path: Path, caplog
):
    caplog.set_level(logging.DEBUG, logger="preembed")
    corpus = tmp_path / "corpus"
    (corpus / "sub").mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("secret " * 30, encoding="utf-8")
    (corpus / "real.txt").write_text("real content " * 30, encoding="utf-8")
    (corpus / "sub" / "inside.txt").symlink_to(Path("..") / "real.txt")
    (corpus / "sub" / "outside.txt").symlink_to(tmp_path / "secret.txt")
    (corpus / "sub" / "dir").symlink_to(corpus, target_is_directory=True)
    (corpus / "sub" / "notes.bin").write_bytes(b"\x00")

    result = Pipeline(dedupe=False).run(str(corpus))

    assert sorted({m.source_document for m in result.chunk_metadata}) == [
        "real.txt",
        "sub/inside.txt",
    ]
    logged = {(r.event, r.document) for r in caplog.records if hasattr(r, "document")}
    assert logged == {
        ("document_symlink", str(corpus / "sub" / "outside.txt")),
        ("document_symlink", str(corpus / "sub" / "dir")),
        ("document_unsupported", str(corpus / "sub" / "notes.bin")),
    }


def test_keep_first_without_group_skips_document_info(tmp_path: Path, monkeypatch):
    import preembed.pipeline as pipeline_module

    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(f"{name} content " * 20, encoding="utf-8")

    def no_info(*args, **kwargs):
        raise AssertionError("document info is not needed for keep='first'")

    monkeypatch.setattr(pipeline_module, "_file_info", no_info)
    result = Pipeline().run(str(tmp_path))
    batches = list(Pipeline().stream(str(tmp_path)))

    assert result.stats.total_documents == 2
    assert sum(b.stats.total_documents for b in batches) == 2


def test_looping_symlinks_are_skipped_and_logged(tmp_path: Path, caplog):
    caplog.set_level(logging.DEBUG, logger="preembed")
    (tmp_path / "real.txt").write_text("real content " * 30, encoding="utf-8")
    try:
        (tmp_path / "loop.txt").symlink_to("loop.txt")
        (tmp_path / "ping.md").symlink_to("pong.md")
        (tmp_path / "pong.md").symlink_to("ping.md")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported here")

    pipeline = Pipeline(dedupe=False)
    for result in (pipeline.run(str(tmp_path)), *pipeline.stream(str(tmp_path))):
        assert {m.source_document for m in result.chunk_metadata} == {"real.txt"}
    skipped = [
        Path(r.document).name
        for r in caplog.records
        if getattr(r, "event", "") == "document_symlink"
    ]
    assert sorted(skipped) == ["loop.txt"] * 2 + ["ping.md"] * 2 + ["pong.md"] * 2


def test_folder_listing_holds_compact_paths(tmp_path):
    import tracemalloc

    from preembed.pipeline import _list_documents

    for i in range(2000):
        (tmp_path / f"document_{i:04d}.md").write_text("x", encoding="utf-8")

    tracemalloc.start()
    try:
        files, _ = _list_documents(tmp_path)
        retained = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    path, name = files[0]
    assert (Path(path), name) == (tmp_path / "document_0000.md", "document_0000.md")
    # Two strings and a tuple per file; a Path object per file took ~400 bytes more.
    assert retained / len(files) < 250 + len(path) + len(name)
