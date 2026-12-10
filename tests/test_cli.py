import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from preembed import __version__
from preembed.cli import main

PROSE = (
    "Vector databases store dense embeddings so that semantic search can find "
    "related passages even when the exact keywords differ. Careful chunking keeps "
    "each passage focused on one idea, which improves retrieval precision. Removing "
    "navigation menus, cookie banners, and repeated footers before embedding avoids "
    "wasting index space on text that never answers a question."
)
BOILERPLATE = "Home | About | Contact | Login\nCopyright 2024. All rights reserved."


def _good_corpus(root: Path) -> Path:
    corpus = root / "good"
    corpus.mkdir()
    topics = ["databases", "chunking", "cleaning", "ranking"]
    for i, topic in enumerate(topics):
        text = f"This guide covers {topic} for retrieval systems. {PROSE}"
        (corpus / f"doc{i}.md").write_text(text, encoding="utf-8")
    return corpus


def _duplicate_corpus(root: Path) -> Path:
    corpus = root / "dupes"
    corpus.mkdir()
    for i in range(4):
        (corpus / f"page{i}.txt").write_text(BOILERPLATE, encoding="utf-8")
    return corpus


def test_check_passes_on_clean_corpus(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)

    code = main(["check", str(corpus), "--chunk-size", "64", "--overlap", "8"])

    out = capsys.readouterr().out
    assert code == 0
    assert "PASS" in out
    assert "documents:" in out


def test_check_fails_duplicate_threshold(tmp_path, capsys):
    corpus = _duplicate_corpus(tmp_path)

    code = main(["check", str(corpus), "--max-duplicate-ratio", "0.0"])

    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out
    assert "duplicate ratio" in out


def test_check_fails_when_no_chunks(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()

    code = main(["check", str(empty)])

    assert code == 1
    assert "no chunks produced" in capsys.readouterr().out


def test_check_missing_path_is_usage_error(tmp_path, capsys):
    code = main(["check", str(tmp_path / "missing")])

    assert code == 2
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [
        ["--chunk-size", "10", "--overlap", "10"],
        ["--chunk-size", "0"],
        ["--min-score", "1.5"],
        ["--max-low-quality-ratio", "-0.1"],
    ],
)
def test_check_invalid_args_are_usage_errors(tmp_path, capsys, extra):
    corpus = _good_corpus(tmp_path)

    code = main(["check", str(corpus), *extra])

    assert code == 2
    assert capsys.readouterr().err


def test_check_json_format_is_parseable(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)

    code = main(["check", str(corpus), "--format", "json"])

    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary["passed"] is True
    assert summary["documents"] == 4
    assert summary["chunks"] > 0
    assert 0.0 <= summary["low_quality_ratio"] <= 1.0
    assert isinstance(summary["worst_chunks"], list)


def test_check_writes_report(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    report = tmp_path / "out" / "report.json"

    code = main(["check", str(corpus), "--report", str(report)])

    capsys.readouterr()
    assert code == 0
    assert "stats" in json.loads(report.read_text(encoding="utf-8"))


def test_export_writes_jsonl(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    output = tmp_path / "chunks.jsonl"

    code = main(["export", str(corpus), "--output", str(output)])

    lines = output.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert code == 0
    assert records
    expected = {
        "text",
        "score",
        "tokens",
        "warnings",
        "source_document",
        "chunk_index",
        "start_offset",
        "end_offset",
        "code_language",
    }
    assert all(set(record) == expected for record in records)
    assert f"wrote {len(records)} chunks" in capsys.readouterr().err


def test_export_min_score_filters_chunks(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    (corpus / "nav.txt").write_text(BOILERPLATE, encoding="utf-8")
    all_out = tmp_path / "all.jsonl"
    filtered_out = tmp_path / "filtered.jsonl"

    assert main(["export", str(corpus), "-o", str(all_out), "--no-dedupe"]) == 0
    assert (
        main(
            [
                "export",
                str(corpus),
                "-o",
                str(filtered_out),
                "--no-dedupe",
                "--min-score",
                "0.99",
            ]
        )
        == 0
    )
    capsys.readouterr()

    all_records = [json.loads(line) for line in all_out.read_text().splitlines()]
    kept = [json.loads(line) for line in filtered_out.read_text().splitlines()]
    assert len(kept) < len(all_records)
    assert all(record["score"] >= 0.99 for record in kept)


def test_export_single_file(tmp_path, capsys):
    source = tmp_path / "doc.txt"
    source.write_text(PROSE, encoding="utf-8")
    output = tmp_path / "doc.jsonl"

    code = main(["export", str(source), "--output", str(output)])

    capsys.readouterr()
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert code == 0
    assert records[0]["source_document"] == "doc.txt"


def test_module_version_subprocess():
    completed = subprocess.run(
        [sys.executable, "-m", "preembed", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    assert __version__ in completed.stdout


def test_export_refuses_to_overwrite_source_file(tmp_path: Path) -> None:
    doc = tmp_path / "doc.txt"
    doc.write_text("important content " * 50, encoding="utf-8")
    original = doc.read_text(encoding="utf-8")

    assert main(["export", str(doc), "-o", str(doc)]) == 2
    assert doc.read_text(encoding="utf-8") == original


def test_export_refuses_to_overwrite_document_inside_source_folder(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "notes.md"
    doc.write_text("important content " * 50, encoding="utf-8")
    original = doc.read_text(encoding="utf-8")

    assert main(["export", str(tmp_path), "-o", str(doc)]) == 2
    assert doc.read_text(encoding="utf-8") == original


def test_export_allows_jsonl_inside_source_folder(tmp_path: Path) -> None:
    (tmp_path / "doc.txt").write_text("useful content here " * 50, encoding="utf-8")
    output = tmp_path / "chunks.jsonl"

    assert main(["export", str(tmp_path), "-o", str(output)]) == 0
    assert output.read_text(encoding="utf-8").strip()


def test_outputs_refuse_another_name_for_the_input_file(tmp_path: Path) -> None:
    import os

    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    alias = tmp_path / "alias.md"
    os.link(doc, alias)

    assert main(["export", str(doc), "-o", str(alias)]) == 2
    assert main(["check", str(doc), "--report", str(alias)]) == 2
    assert doc.read_text(encoding="utf-8") == PROSE


@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("check", ".preembed/report.json"),
        ("export", "chunks.jsonl"),
        ("export", "../outside.jsonl"),
    ],
)
def test_outputs_refuse_a_hardlink_to_an_input_inside_source(
    tmp_path: Path, command, name
) -> None:
    import os

    corpus = _good_corpus(tmp_path)
    doc = corpus / "doc0.md"
    original = doc.read_text(encoding="utf-8")
    output = corpus / name
    output.parent.mkdir(exist_ok=True)
    # Exempt by its folder or suffix, but the same file as an input.
    os.link(doc, output)
    flag = "--report" if command == "check" else "-o"

    assert main([command, str(corpus), flag, str(output)]) == 2
    assert doc.read_text(encoding="utf-8") == original


def test_outputs_refuse_a_path_an_input_symlink_points_at(tmp_path: Path) -> None:
    import os

    corpus = _good_corpus(tmp_path)
    (corpus / ".preembed").mkdir()
    # Dangling until the output is written; later runs would then read it.
    os.symlink(".preembed/report.json", corpus / "linked.md")
    os.symlink("chunks.jsonl", corpus / "chunks.md")
    report = corpus / ".preembed" / "report.json"

    assert main(["check", str(corpus), "--report", str(report)]) == 2
    assert main(["export", str(corpus), "-o", str(corpus / "chunks.jsonl")]) == 2
    assert not report.exists()


@pytest.mark.parametrize("suffix", [".html", ".json"])
def test_check_creates_report_folders(tmp_path, suffix):
    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    report = tmp_path / "new" / "dir" / f"report{suffix}"

    assert main(["check", str(doc), "--report", str(report)]) == 0
    assert report.read_text(encoding="utf-8")


def test_check_refuses_unwritable_report_folder_before_processing(
    tmp_path, capsys, monkeypatch
):
    import os

    from preembed import Pipeline

    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("needs POSIX permissions that bind the user")
    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    monkeypatch.setattr(Pipeline, "stream", None)
    try:
        code = main(["check", str(doc), "--report", str(locked / "report.html")])
    finally:
        locked.chmod(0o700)

    assert code == 2
    assert "cannot write" in capsys.readouterr().err


def test_streamed_html_ranks_documents_like_save_report(tmp_path):
    from collections import Counter

    import preembed.cli as cli
    from preembed import Chunk, PipelineMetrics, PipelineResult, PipelineStats

    # Equal mean scores, but ten 0.1s added one by one fall just below 0.1, which
    # sum() on Python 3.12+ would not: both reports must rank b.md the same way.
    chunks = [Chunk("a", tokens=1, score=0.1, source_document="a.md", chunk_index=0)]
    chunks += [
        Chunk("b", tokens=1, score=0.1, source_document="b.md", chunk_index=i)
        for i in range(10)
    ]
    stats = PipelineStats(2, len(chunks), 1.0, 0.0, len(chunks))
    PipelineResult(
        chunks=[c.text for c in chunks],
        scored_chunks=chunks,
        stats=stats,
        chunk_metadata=[],
        warnings=[],
        metrics=PipelineMetrics(),
    ).save_report(str(tmp_path / "full.html"))
    tally = cli._HtmlTally()
    for chunk in chunks:
        tally.add(chunk)
        tally.count(chunk, 1)
    tally.write(
        str(tmp_path / "streamed.html"),
        stats=stats,
        metrics=PipelineMetrics(),
        warnings=[],
        chunk_warnings=set(),
        duplicates=Counter(),
        superseded=0,
    )

    full = (tmp_path / "full.html").read_text(encoding="utf-8")
    assert (tmp_path / "streamed.html").read_text(encoding="utf-8") == full


def test_check_refuses_report_over_the_input_file(tmp_path, capsys):
    doc = tmp_path / "notes.md"
    doc.write_text(PROSE, encoding="utf-8")

    assert main(["check", str(doc), "--report", str(doc)]) == 2
    assert "is the input document" in capsys.readouterr().err
    assert doc.read_text(encoding="utf-8") == PROSE


@pytest.mark.parametrize("name", ["report.md", "sub/report.json", "REPORT.HTML"])
def test_check_refuses_report_that_later_runs_would_read(tmp_path, capsys, name):
    corpus = _good_corpus(tmp_path)
    report = corpus / name

    assert main(["check", str(corpus), "--report", str(report)]) == 2
    assert "inside SOURCE" in capsys.readouterr().err
    assert not report.exists()


def test_check_allows_report_in_a_hidden_folder_of_source(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    report = corpus / ".preembed" / "report.json"
    report.parent.mkdir()

    for _ in range(2):
        assert (
            main(["check", str(corpus), "--format", "json", "--report", str(report)])
            == 0
        )
        # Folder runs skip hidden folders, so the report is never read back.
        assert json.loads(capsys.readouterr().out)["documents"] == 4


def test_check_reuses_the_batch_word_counts(tmp_path, capsys, monkeypatch):
    import preembed.pipeline as pipeline_module

    corpus = _good_corpus(tmp_path)
    # Batches average the scorer's word counts; check adds them up instead of
    # splitting every chunk again.
    monkeypatch.setattr(
        pipeline_module, "_average_words", lambda chunks, words: 7.0 if chunks else 0.0
    )

    main(["check", str(corpus), "--format", "json"])

    assert json.loads(capsys.readouterr().out)["average_chunk_size"] == 7.0


@pytest.mark.parametrize("logging_disabled", [False, True])
def test_check_reads_documents_once_when_none_has_chunks(
    tmp_path, capsys, monkeypatch, caplog, logging_disabled
):
    import logging

    import preembed.pipeline as pipeline_module

    corpus = tmp_path / "empty"
    corpus.mkdir()
    for i in range(10):
        (corpus / f"d{i}.md").write_text("", encoding="utf-8")
    reads = []
    read_file = pipeline_module._read_file

    def counting_read(path, readers):
        reads.append(path.name)
        return read_file(path, readers)

    monkeypatch.setattr(pipeline_module, "_read_file", counting_read)

    # The totals must not depend on log records being created.
    logging.disable(logging.INFO if logging_disabled else logging.NOTSET)
    try:
        assert main(["check", str(corpus), "--format", "json"]) == 1
    finally:
        logging.disable(logging.NOTSET)

    summary = json.loads(capsys.readouterr().out)
    assert summary["documents"] == 10
    assert summary["metrics"]["input_documents"] == 10
    assert summary["metrics"]["wall_seconds"] > 0
    assert len(reads) == 10
    assert not [r for r in caplog.records if r.name == "preembed"]


def test_check_reports_elapsed_time_not_the_stage_sum(tmp_path, capsys, monkeypatch):
    import time

    import preembed.pipeline as pipeline_module

    corpus = _good_corpus(tmp_path)
    finish_metrics = pipeline_module._finish_metrics

    def slow_finish(*args):
        # Inside the elapsed time of each batch, outside every stage.
        time.sleep(0.3)
        finish_metrics(*args)

    monkeypatch.setattr(pipeline_module, "_finish_metrics", slow_finish)

    main(["check", str(corpus), "--format", "json"])
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    main(["check", str(corpus)])
    line = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("time:")
    )

    stages = ("load", "clean", "chunk", "dedupe", "score")
    assert metrics["wall_seconds"] >= 0.3 > sum(metrics[f"{s}_seconds"] for s in stages)
    assert float(line.split()[1].removesuffix("s")) >= 0.3


def test_check_compares_unrounded_duplicate_ratio(tmp_path: Path) -> None:
    alpha = "alpha bravo charlie delta echo foxtrot golf hotel india juliet " * 5
    (tmp_path / "a.txt").write_text(alpha, encoding="utf-8")
    (tmp_path / "b.txt").write_text(
        "kilo lima mike november oscar papa quebec romeo sierra tango " * 5,
        encoding="utf-8",
    )
    (tmp_path / "c.txt").write_text(alpha, encoding="utf-8")
    args = ["check", str(tmp_path), "--max-low-quality-ratio", "1"]

    # The duplicate ratio is exactly 1/3, which is above 0.3333.
    assert main([*args, "--max-duplicate-ratio", "0.3333"]) == 1
    assert main([*args, "--max-duplicate-ratio", "0.34"]) == 0


def test_export_records_code_language(tmp_path):
    code = "\n".join(f"value_{i} = {i}" for i in range(60))
    (tmp_path / "doc.md").write_text(f"```rust\n{code}\n```\n", encoding="utf-8")
    out = tmp_path / "chunks.jsonl"

    assert (
        main(
            [
                "export",
                str(tmp_path),
                "-o",
                str(out),
                "--chunk-size",
                "20",
                "--overlap",
                "0",
            ]
        )
        == 0
    )

    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["code_language"] for r in records[1:]} == {"rust"}


def test_score_preset_changes_scores(tmp_path, capsys):
    source = tmp_path / "notice.txt"
    source.write_text(
        "This page is for informational purposes only and is not medical advice. "
        "Consult your doctor. Provided as is, without warranty of any kind.",
        encoding="utf-8",
    )
    scores = {}
    for preset in ("default", "medical"):
        output = tmp_path / f"{preset}.jsonl"
        args = ["export", str(source), "-o", str(output), "--score-preset", preset]
        assert main(args) == 0
        scores[preset] = json.loads(output.read_text().splitlines()[0])["score"]
    capsys.readouterr()
    assert scores["medical"] < scores["default"]


def test_export_semantic_chunk_mode_splits_at_sentences(tmp_path):
    source = tmp_path / "doc.md"
    source.write_text(PROSE, encoding="utf-8")
    output = tmp_path / "chunks.jsonl"

    code = main(
        ["export", str(source), "-o", str(output), "--chunk-size", "30"]
        + ["--overlap", "0", "--chunk-mode", "semantic"]
    )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert code == 0
    assert len(records) > 1
    assert all(record["text"].endswith(".") for record in records)


def test_empty_source_is_usage_error_not_current_folder(tmp_path, capsys, monkeypatch):
    _good_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert main(["check", ""]) == 2
    assert "source path does not exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--chunk-size", "ten"], "expected an integer, got 'ten'"),
        (["--overlap", "1.5"], "expected an integer, got '1.5'"),
        (["--overlap", "-1"], "must be >= 0, got -1"),
        (["--min-score", "high"], "expected a number, got 'high'"),
    ],
)
def test_malformed_numeric_options_name_the_bad_value(tmp_path, capsys, extra, message):
    corpus = _good_corpus(tmp_path)

    assert main(["check", str(corpus), *extra]) == 2
    assert message in capsys.readouterr().err


def test_tokenizer_without_tiktoken_is_usage_error(tmp_path, capsys, monkeypatch):
    corpus = _good_corpus(tmp_path)
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    assert main(["check", str(corpus), "--tokenizer", "tiktoken:cl100k_base"]) == 2
    assert 'requires `pip install "preembed[tiktoken]"`' in capsys.readouterr().err


def test_unknown_tiktoken_encoding_is_usage_error(tmp_path, capsys):
    pytest.importorskip("tiktoken")
    corpus = _good_corpus(tmp_path)

    assert main(["check", str(corpus), "--tokenizer", "tiktoken:nope"]) == 2
    assert "cannot load tiktoken encoding 'nope'" in capsys.readouterr().err


def test_group_file_that_fails_to_import_is_usage_error(tmp_path, capsys, monkeypatch):
    corpus = _good_corpus(tmp_path)
    policy = tmp_path / "policy.py"
    policy.write_text("raise RuntimeError('broken policy')\n")
    # An earlier file-based --group load may have left its module registered.
    monkeypatch.delitem(sys.modules, "_preembed_group_policy", raising=False)
    modules = set(sys.modules)

    assert main(["check", str(corpus), "--group", f"{policy}:page"]) == 2
    assert "cannot load --group" in capsys.readouterr().err
    assert set(sys.modules) == modules


def test_group_function_missing_from_module_is_usage_error(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)

    assert main(["check", str(corpus), "--group", "json:no_such_function"]) == 2
    assert "--group" in capsys.readouterr().err


def test_export_reports_superseded_documents(tmp_path, capsys):
    docs = tmp_path / "docs"
    for version in ("v1", "v2"):
        (docs / version).mkdir(parents=True)
        (docs / version / "page.md").write_text(f"{PROSE} Release {version}.")
    policy = tmp_path / "policy.py"
    policy.write_text("def page(doc):\n    return doc.name.split('/')[-1]\n")
    output = tmp_path / "out.jsonl"

    code = main(["export", str(docs), "-o", str(output), "--group", f"{policy}:page"])

    assert code == 0
    assert "skipped 1 superseded documents (--group)" in capsys.readouterr().err
    assert len(output.read_text().splitlines()) == 1


def _mixed_corpus(root: Path) -> Path:
    import os

    corpus = root / "mixed"
    (corpus / "sub").mkdir(parents=True)
    files = {
        "a.md": "Short note.",
        "b.md": " ".join(["a"] * 34),
        "sub/c.md": f"{PROSE}\n\n{BOILERPLATE}",
        "sub/d.md": f"{PROSE}\n\n{BOILERPLATE}",
        "sub/e.md": PROSE.replace("semantic", "lexical"),
        "z.csv": 'id,body\n1,"unterminated\n',
        "notes.bin": "",
    }
    for i, (name, text) in enumerate(files.items()):
        (corpus / name).write_text(text, encoding="utf-8")
        # Newest last: keep=newest processes documents in reverse input order.
        os.utime(corpus / name, (1_000_000 + 3600 * i, 1_000_000 + 3600 * i))
    return corpus


SMALL_CHUNKS = ["--chunk-size", "20", "--overlap", "2"]


def _tie_corpus(root: Path) -> Path:
    import os

    corpus = root / "ties"
    corpus.mkdir()
    files = {
        # Oldest: warnings too_short then boilerplate in one chunk.
        "a.md": BOILERPLATE,
        "b.md": "Short note.",
        # Newest, so keep=newest processes it first: boilerplate alone.
        "c.md": f"{PROSE}\n{BOILERPLATE}",
    }
    for i, (name, text) in enumerate(files.items()):
        (corpus / name).write_text(text, encoding="utf-8")
        os.utime(corpus / name, (1_000_000 + 3600 * i, 1_000_000 + 3600 * i))
    return corpus


def _empty_corpus(root: Path) -> Path:
    corpus = root / "empty"
    corpus.mkdir()
    for name in ("a.md", "b.txt", "c.md"):
        (corpus / name).write_text("", encoding="utf-8")
    return corpus


@pytest.mark.parametrize(
    ("build", "extra", "unused"),
    [
        (_mixed_corpus, ["--keep", "first", *SMALL_CHUNKS], "run"),
        (_mixed_corpus, ["--keep", "newest", *SMALL_CHUNKS], "run"),
        # Chunks that only a later batch repeats are rescored as run() scores them.
        (_mixed_corpus, ["--keep", "first", "--no-dedupe", *SMALL_CHUNKS], "run"),
        (_mixed_corpus, ["--keep", "newest", "--no-dedupe", *SMALL_CHUNKS], "run"),
        (_tie_corpus, ["--keep", "newest"], "run"),
        # Nothing streamed: the totals the stream logs as it ends.
        (_empty_corpus, ["--keep", "first"], "run"),
    ],
    ids=[
        "mixed-first",
        "mixed-newest",
        "no-dedupe",
        "no-dedupe-newest",
        "warning-ties",
        "empty-files",
    ],
)
def test_check_streams_the_same_summary_as_a_full_run(
    tmp_path, capsys, monkeypatch, build, extra, unused
):
    import preembed.cli as cli
    from preembed import Pipeline

    corpus = build(tmp_path)
    flags = [str(corpus), *extra, "--on-error", "skip"]
    # A few detail chunks, so the HTML report's cut-off falls inside the corpus.
    monkeypatch.setattr("preembed.report._MAX_DETAIL_CHUNKS", 2)

    def summaries(fmt):
        full_html, streamed_html = tmp_path / "full.html", tmp_path / "streamed.html"
        with monkeypatch.context() as patch:
            # The HTML report of run() itself.
            patch.setattr(cli, "_is_html_report", lambda path: False)
            full_code = main(
                ["check", *flags, "--format", fmt, "--report", str(full_html)]
            )
        full = capsys.readouterr().out
        outputs = []
        for report in ([], ["--report", str(streamed_html)]):
            with monkeypatch.context() as patch:
                patch.setattr(Pipeline, unused, None)
                # One document per batch: every repeat crosses batches.
                patch.setattr(cli, "_CHECK_BATCH_SIZE", 1)
                code = main(["check", *flags, "--format", fmt, *report])
            assert code == full_code
            outputs.append(capsys.readouterr().out)

        def html(path):
            text = path.read_text(encoding="utf-8")
            return [line for line in text.splitlines() if "Processing time" not in line]

        assert html(streamed_html) == html(full_html)
        return full, *outputs

    full, *streamed = (json.loads(out) for out in summaries("json"))
    for summary in (full, *streamed):
        summary.pop("report", None)
        summary["metrics"] = {
            k: v for k, v in summary["metrics"].items() if not k.endswith("_seconds")
        }
    # Serialized, so key order (e.g. warning ranking) must match too.
    for summary in streamed:
        assert json.dumps(summary) == json.dumps(full)
    if build is _mixed_corpus:
        assert any(
            w.startswith("skipped_failed_documents") for w in full["pipeline_warnings"]
        )
        if "--no-dedupe" in extra:
            assert full["warning_counts"]["duplicate_likelihood"] >= 2
    if build is _tie_corpus:
        # Equal counts rank by first occurrence in input order, then by position in
        # that chunk's warnings, whichever order keep processes documents in.
        assert full["warning_counts"] == {"too_short": 2, "boilerplate": 2}
        assert list(full["warning_counts"]) == ["too_short", "boilerplate"]
    if build is _empty_corpus:
        assert full["documents"] == 3 and full["metrics"]["input_documents"] == 3

    full_text, *streamed_text = summaries("text")

    def lines(text):
        skip = ("time:", "report written")
        return [
            line for line in text.splitlines() if line and not line.startswith(skip)
        ]

    for text in streamed_text:
        assert lines(text) == lines(full_text)


@pytest.mark.parametrize("dedupe", [[], ["--no-dedupe"]])
def test_check_flags_wordless_repeats_across_batches_like_a_full_run(
    tmp_path, capsys, monkeypatch, dedupe
):
    import preembed.cli as cli

    corpus = tmp_path / "wordless"
    corpus.mkdir()
    for i in range(6):
        (corpus / f"d{i}.md").write_text(PROSE.replace("Vector", f"Topic{i}"))
    # Dedupe keeps chunks without words; run() flags both as duplicate_likelihood.
    (corpus / "a0.md").write_text("---\n\n***")
    (corpus / "z9.md").write_text("* * *")
    monkeypatch.setattr(cli, "_CHECK_BATCH_SIZE", 2)

    streamed = _check_json(corpus, capsys, dedupe)
    full = _check_json(corpus, capsys, [*dedupe, "--report", str(tmp_path / "r.json")])

    assert streamed == full
    assert full["warning_counts"]["duplicate_likelihood"] >= 2


def _check_json(corpus, capsys, extra):
    main(["check", str(corpus), "--format", "json", "--frontmatter", "keep", *extra])
    result = json.loads(capsys.readouterr().out)
    result.pop("report", None)
    result["metrics"] = {
        k: v for k, v in result["metrics"].items() if not k.endswith("_seconds")
    }
    return result


def test_check_ranks_warnings_of_a_rescored_wordless_chunk_like_a_full_run(
    tmp_path, monkeypatch
):
    import preembed.cli as cli
    from preembed import Pipeline, ScoreConfig

    for i in range(4):
        (tmp_path / f"d{i}.md").write_text(
            PROSE.replace("Vector", f"Topic{i}"), encoding="utf-8"
        )
    # Wordless chunks (not exact copies, which dedupe removes) in the first and last
    # batch: rescoring the first one inserts duplicate_likelihood before boilerplate,
    # which then ties with it 2-2.
    (tmp_path / "a0.md").write_text("©", encoding="utf-8")
    (tmp_path / "z9.md").write_text("© ©", encoding="utf-8")
    config = ScoreConfig(
        boilerplate_terms=("©",),
        boilerplate_min_matches=1,
        too_short_below=1,
        low_density_threshold=0.0,
    )
    pipeline = Pipeline(score_config=config)
    monkeypatch.setattr(cli, "_CHECK_BATCH_SIZE", 2)

    streamed = cli._stream_summary(pipeline, str(tmp_path), min_score=0.5)
    full = cli._summarize(pipeline.run(str(tmp_path)), min_score=0.5)

    assert list(full["warning_counts"].items()) == [
        ("duplicate_likelihood", 2),
        ("boilerplate", 2),
    ]
    assert list(streamed["warning_counts"].items()) == list(
        full["warning_counts"].items()
    )


def test_failed_export_keeps_the_existing_output(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    (corpus / "broken.json").write_text("{not json", encoding="utf-8")
    output = tmp_path / "chunks.jsonl"
    output.write_text("previous export\n", encoding="utf-8")

    code = main(["export", str(corpus), "-o", str(output)])

    capsys.readouterr()
    assert code == 2
    assert output.read_text(encoding="utf-8") == "previous export\n"
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["chunks.jsonl"]


def test_export_replaces_the_target_of_a_symlinked_output(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    target = tmp_path / "real.jsonl"
    target.write_text("old\n", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)

    assert main(["export", str(corpus), "-o", str(link)]) == 0

    capsys.readouterr()
    assert link.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8").splitlines()[0])["text"]


def test_export_dash_writes_jsonl_to_stdout(tmp_path, capsys, monkeypatch):
    corpus = _good_corpus(tmp_path)
    monkeypatch.chdir(tmp_path)

    code = main(["export", str(corpus), "-o", "-"])

    captured = capsys.readouterr()
    records = [json.loads(line) for line in captured.out.splitlines()]
    assert code == 0
    assert records
    assert f"wrote {len(records)} chunks" in captured.err
    assert not (tmp_path / "-").exists()


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
@pytest.mark.parametrize("command", ["check", "export"])
def test_outputs_refuse_to_overwrite_the_config_file(tmp_path, capsys, command, alias):
    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    config = tmp_path / "settings.json"
    config.write_text('{"chunk_size": 100}', encoding="utf-8")
    output = config
    if alias == "symlink":
        output = tmp_path / "out.json"
        output.symlink_to(config)
    elif alias == "hardlink":
        output = tmp_path / "out.json"
        output.hardlink_to(config)
    flag = "--report" if command == "check" else "-o"

    code = main([command, str(doc), "--config", str(config), flag, str(output)])

    assert code == 2
    assert "config" in capsys.readouterr().err
    assert config.read_text(encoding="utf-8") == '{"chunk_size": 100}'


def test_flags_override_config_before_it_is_validated(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(" ".join([PROSE] * 4), encoding="utf-8")
    config = tmp_path / "settings.json"
    config.write_text('{"chunk_size": 32}', encoding="utf-8")
    output = tmp_path / "out.jsonl"

    args = ["export", str(doc), "--config", str(config), "-o", str(output)]
    code = main([*args, "--overlap", "0"])

    capsys.readouterr()
    assert code == 0
    assert max(json.loads(line)["tokens"] for line in output.open()) == 32


def test_keep_flag_skips_the_configs_keep_function(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    config = tmp_path / "settings.json"
    config.write_text('{"keep": "missing.py:rank"}', encoding="utf-8")

    code = main(["check", str(doc), "--config", str(config), "--keep", "first"])

    assert code == 0, capsys.readouterr().err


def test_skip_drops_a_document_with_a_lone_surrogate_without_cleaning(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    (corpus / "bad.json").write_text('{"text": "bad \\ud800 text"}', encoding="utf-8")
    args = ["--no-clean", "--format", "json"]

    skipped = main(["check", str(corpus), "--on-error", "skip", *args])
    summary = json.loads(capsys.readouterr().out)
    raised = main(["check", str(corpus), *args])

    assert skipped == 0
    assert summary["documents"] == 4
    assert any("bad.json" in w for w in summary["pipeline_warnings"])
    assert raised == 2
    assert "surrogate" in capsys.readouterr().err


def test_export_honors_config_score_false_unless_min_score_is_given(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    config = tmp_path / "settings.json"
    config.write_text('{"score": false}', encoding="utf-8")
    output = tmp_path / "out.jsonl"
    args = ["export", str(doc), "--config", str(config), "-o", str(output)]

    assert main(args) == 0
    unscored = [json.loads(line)["score"] for line in output.open()]
    assert main([*args, "--min-score", "0.1"]) == 0
    scored = [json.loads(line)["score"] for line in output.open()]

    capsys.readouterr()
    assert unscored == [None]
    assert scored[0] is not None


def test_native_errors_are_usage_errors_not_tracebacks(tmp_path, capsys, monkeypatch):
    from preembed import Pipeline, PreembedError

    def fail(*args, **kwargs):
        raise PreembedError("dedupe_chunks: unsupported input")

    monkeypatch.setattr(Pipeline, "stream", fail)
    corpus = _good_corpus(tmp_path)

    code = main(["export", str(corpus), "-o", str(tmp_path / "out.jsonl")])

    assert code == 2
    assert "unsupported input" in capsys.readouterr().err


def test_cleaning_repairs_a_lone_surrogate_instead_of_failing(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    (corpus / "odd.json").write_text(
        '{"text": "Surrogate \\ud800 inside an otherwise normal sentence."}',
        encoding="utf-8",
    )

    code = main(["check", str(corpus), "--format", "json"])

    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary["documents"] == 5


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_export_refuses_a_non_regular_destination(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    pipe = tmp_path / "out.jsonl"
    os.mkfifo(pipe)

    code = main(["export", str(corpus), "-o", str(pipe)])

    assert code == 2
    assert "not a regular file" in capsys.readouterr().err
    assert stat.S_ISFIFO(os.lstat(pipe).st_mode)


def test_export_writes_a_destination_with_a_maximal_name(tmp_path, capsys):
    corpus = _good_corpus(tmp_path)
    output = tmp_path / ("x" * 249 + ".jsonl")

    code = main(["export", str(corpus), "-o", str(output)])

    capsys.readouterr()
    assert code == 0
    assert output.read_text(encoding="utf-8")


def test_unscored_export_counts_words_like_the_scorer(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text("one\x1ctwo three\x1ffour five", encoding="utf-8")
    config = tmp_path / "settings.json"
    config.write_text('{"score": false}', encoding="utf-8")
    output = tmp_path / "out.jsonl"
    args = [
        "export",
        str(doc),
        "--no-clean",
        "--config",
        str(config),
        "-o",
        str(output),
    ]

    assert main(args) == 0
    unscored = [json.loads(line)["tokens"] for line in output.open()]
    assert main([*args, "--min-score", "0"]) == 0
    scored = [json.loads(line)["tokens"] for line in output.open()]

    capsys.readouterr()
    assert unscored == scored == [3]


def test_export_to_stdout_reports_a_failed_flush(tmp_path, capsys, monkeypatch):
    import io

    class ClosedPipe(io.StringIO):
        def flush(self):
            raise BrokenPipeError("downstream closed")

    monkeypatch.setattr(sys, "stdout", ClosedPipe())
    corpus = _good_corpus(tmp_path)

    code = main(["export", str(corpus), "-o", "-"])

    err = capsys.readouterr().err
    assert code == 2
    assert "downstream closed" in err
    assert "wrote" not in err
