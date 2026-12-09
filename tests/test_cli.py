import json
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
    assert "requires `pip install tiktoken`" in capsys.readouterr().err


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
        # Without dedupe, streamed duplicate_likelihood differs, so check uses run().
        (_mixed_corpus, ["--keep", "first", "--no-dedupe", *SMALL_CHUNKS], "stream"),
        (_tie_corpus, ["--keep", "newest"], "run"),
        # Nothing streamed: the document count comes from run().
        (_empty_corpus, ["--keep", "first"], None),
    ],
    ids=["mixed-first", "mixed-newest", "no-dedupe", "warning-ties", "empty-files"],
)
def test_check_streams_the_same_summary_as_a_full_run(
    tmp_path, capsys, monkeypatch, build, extra, unused
):
    from preembed import Pipeline

    corpus = build(tmp_path)
    flags = [str(corpus), *extra, "--on-error", "skip"]

    def summaries(fmt):
        report = ["--report", str(tmp_path / "r.json")]
        full_code = main(["check", *flags, "--format", fmt, *report])
        full = capsys.readouterr().out
        with monkeypatch.context() as patch:
            if unused is not None:
                patch.setattr(Pipeline, unused, None)
            code = main(["check", *flags, "--format", fmt])
        assert code == full_code
        return full, capsys.readouterr().out

    full, streamed = (json.loads(out) for out in summaries("json"))
    for summary in (full, streamed):
        summary.pop("report", None)
        summary["metrics"] = {
            k: v for k, v in summary["metrics"].items() if not k.endswith("_seconds")
        }
    # Serialized, so key order (e.g. warning ranking) must match too.
    assert json.dumps(streamed) == json.dumps(full)
    if build is _mixed_corpus:
        assert any(
            w.startswith("skipped_failed_documents") for w in full["pipeline_warnings"]
        )
    if build is _tie_corpus:
        # Equal counts rank by first occurrence in input order, then by position in
        # that chunk's warnings, whichever order keep processes documents in.
        assert full["warning_counts"] == {"too_short": 2, "boilerplate": 2}
        assert list(full["warning_counts"]) == ["too_short", "boilerplate"]
    if build is _empty_corpus:
        assert full["documents"] == 3 and full["metrics"]["input_documents"] == 3

    full_text, streamed_text = summaries("text")

    def lines(text):
        skip = ("time:", "report written")
        return [
            line for line in text.splitlines() if line and not line.startswith(skip)
        ]

    assert lines(streamed_text) == lines(full_text)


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
        (tmp_path / f"d{i}.md").write_text(PROSE.replace("Vector", f"Topic{i}"))
    # Wordless chunks (not exact copies, which dedupe removes) in the first and last
    # batch: rescoring the first one inserts duplicate_likelihood before boilerplate,
    # which then ties with it 2-2.
    (tmp_path / "a0.md").write_text("©")
    (tmp_path / "z9.md").write_text("© ©")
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
