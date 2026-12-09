import json

import pytest
from preembed import Pipeline
from preembed.cli import main
from preembed.compare import Query, baseline_chunks, compare, evaluate
from preembed.readers import DEFAULT_READERS

AGENTS = "# Agents\n\n" + "Agents plan tasks and call tools to finish work. " * 40
MEMORY = "# Memory\n\n" + "Memory stores past conversations for later recall. " * 40


def _versioned_corpus(root):
    corpus = root / "docs"
    for version in ("v1", "v2", "v3"):
        (corpus / version).mkdir(parents=True)
        (corpus / version / "agents.md").write_text(AGENTS, encoding="utf-8")
    (corpus / "v3" / "memory.md").write_text(MEMORY, encoding="utf-8")
    return corpus


def _queries(root, lines):
    path = root / "queries.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def test_compare_removes_redundant_results_from_duplicated_corpus(tmp_path):
    corpus = _versioned_corpus(tmp_path)
    queries = [Query("how do agents call tools", ["agents.md"]), Query("recall")]

    result = compare(str(corpus), queries, Pipeline(chunk_size=64, overlap=8), k=5)

    base, ours = result.baseline, result.preembed
    assert base.redundant_per_query > 1
    assert ours.redundant_per_query == 0
    assert ours.chunks < base.chunks
    assert base.hit_at_k == ours.hit_at_k == 1.0


def test_evaluate_mrr_matches_hand_computed_ranks():
    chunks = [
        ("a.md", "apple apple apple"),
        ("b.md", "apple banana"),
        ("c.md", "cherry"),
    ]
    queries = [
        Query("apple", ["b.md"]),  # b ranks 2nd behind a: 1/2
        Query("cherry", ["CHERRY"]),  # text match, ranks 1st: 1
        Query("banana", ["missing"]),  # never relevant: 0
        Query("apple"),  # unlabeled: excluded from hit@k and MRR
    ]

    metrics = evaluate(chunks, queries, k=5)

    assert metrics.mrr == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert metrics.hit_at_k == pytest.approx(2 / 3)
    assert metrics.unique_sources_per_query == pytest.approx((2 + 1 + 1 + 2) / 4)


def test_baseline_chunks_are_overlapping_fixed_windows_of_raw_text(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("w0 w1 w2 w3\n\nw4 w5 w6 w7 w8 w9")

    chunks = baseline_chunks(str(doc), chunk_size=4, overlap=1)

    assert chunks == [
        ("doc.txt", "w0 w1 w2 w3"),
        ("doc.txt", "w3 w4 w5 w6"),
        ("doc.txt", "w6 w7 w8 w9"),
    ]


def test_baseline_token_windows_measure_joined_text_and_split_long_words(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("aa aa aa aa abcdefghij")

    chunks = baseline_chunks(str(doc), chunk_size=4, overlap=0, tokenizer=list)

    assert [text for _, text in chunks] == [
        "aa",
        "aa",
        "aa",
        "aa",
        "abcd",
        "efgh",
        "ij",
    ]


def test_compare_skips_documents_the_tokenizer_rejects(tmp_path, caplog):
    corpus = _versioned_corpus(tmp_path)

    def tokenizer(text):
        if "Memory" in text:
            raise ValueError("unsupported text")
        return text.split()

    pipeline = Pipeline(
        chunk_size=64, overlap=8, tokenizer=tokenizer, on_error="collect"
    )
    with caplog.at_level("INFO", logger="preembed"):
        result = compare(str(corpus), [Query("agents")], pipeline)

    assert [e.name for e in result.baseline_errors] == ["v3/memory.md"]
    sides = [
        getattr(r, "side", "preembed")
        for r in caplog.records
        if getattr(r, "event", None) == "document_error"
    ]
    assert sorted(sides) == ["baseline", "preembed"]
    assert [e.name for e in result.preembed_errors] == ["v3/memory.md"]


def test_cli_compare_prints_side_by_side_table_and_json(tmp_path, capsys):
    corpus = _versioned_corpus(tmp_path)
    queries = _queries(
        tmp_path,
        [
            {"query": "how do agents call tools", "relevant": ["agents.md"]},
            {"query": "recall", "relevant": "past conversations"},
        ],
    )
    args = [str(corpus), "--queries", str(queries), "--chunk-size", "64"]
    args += ["--overlap", "8", "--top-k", "3"]

    assert main(["compare", *args]) == 0
    out = capsys.readouterr().out
    assert "baseline  preembed" in out
    assert "MRR@3" in out
    assert "redundant in top-3" in out

    assert main(["compare", *args, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["labeled_queries"] == 2
    assert summary["preembed"]["mrr"] == 1.0
    assert summary["preembed"]["redundant_per_query"] == 0
    assert summary["baseline"]["redundant_per_query"] > 0


def test_cli_compare_without_labels_reports_redundancy_only(tmp_path, capsys):
    corpus = _versioned_corpus(tmp_path)
    queries = _queries(tmp_path, [{"query": "agents call tools"}])

    assert main(["compare", str(corpus), "--queries", str(queries), "--json"]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["preembed"]["hit_at_k"] is None
    assert summary["preembed"]["mrr"] is None
    assert summary["preembed"]["unique_sources_per_query"] == 1.0


@pytest.mark.parametrize(
    "line",
    ['{"relevant": ["a.md"]}', '{"query": "x", "relevant": [1]}', "not json"],
)
def test_cli_compare_rejects_malformed_queries(tmp_path, capsys, line):
    corpus = _versioned_corpus(tmp_path)
    queries = tmp_path / "queries.jsonl"
    queries.write_text(line + "\n")

    assert main(["compare", str(corpus), "--queries", str(queries)]) == 2
    assert "queries.jsonl:1" in capsys.readouterr().err


def test_cli_compare_on_error_skip_reports_unreadable_files(
    tmp_path, capsys, monkeypatch
):
    corpus = _versioned_corpus(tmp_path)
    queries = _queries(tmp_path, [{"query": "agents call tools"}])
    real = DEFAULT_READERS[".md"]

    def read(path):
        if path.name == "memory.md":
            raise PermissionError(13, "Permission denied")
        return real(path)

    monkeypatch.setitem(DEFAULT_READERS, ".md", read)
    args = ["compare", str(corpus), "--queries", str(queries)]

    assert main(args) == 2
    capsys.readouterr()

    assert main([*args, "--on-error", "skip"]) == 0
    err = capsys.readouterr().err
    assert "baseline skipped v3/memory.md: PermissionError" in err
    assert "preembed skipped v3/memory.md: PermissionError" in err

    assert main([*args, "--on-error", "skip", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert {(e["side"], e["name"]) for e in summary["errors"]} == {
        ("baseline", "v3/memory.md"),
        ("preembed", "v3/memory.md"),
    }
    assert any(w.startswith("skipped_failed_documents") for w in summary["warnings"])
    assert any(w.startswith("baseline skipped_failed") for w in summary["warnings"])


def test_cli_compare_shows_pipeline_warnings(tmp_path, capsys):
    corpus = _versioned_corpus(tmp_path)
    queries = _queries(tmp_path, [{"query": "agents call tools"}])
    args = ["compare", str(corpus), "--queries", str(queries), "--keep", "newest"]

    assert main(args) == 0
    assert "preembed: warning: keep_policy_unreliable" in capsys.readouterr().err

    assert main([*args, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert any(w.startswith("keep_policy_unreliable") for w in summary["warnings"])


def test_compare_baseline_uses_pipeline_readers(tmp_path):
    def read(path):
        if path.stem == "bad":
            raise RuntimeError("cannot parse")
        return "Agents plan tasks and call tools."

    (tmp_path / "good.xyz").write_text("x", encoding="utf-8")
    (tmp_path / "bad.xyz").write_text("x", encoding="utf-8")
    (tmp_path / "rows.csv").write_text("name,role\nBob,agent\n", encoding="utf-8")
    pipeline = Pipeline(readers={".xyz": read}, on_error="collect")

    result = compare(str(tmp_path), [Query("agents", ["good.xyz"])], pipeline)
    base = baseline_chunks(str(tmp_path), 64, 8, readers=pipeline._readers(), errors=[])

    assert result.baseline.hit_at_k == 1.0
    assert [(e.name, e.error_type) for e in result.baseline_errors] == [
        ("bad.xyz", "RuntimeError")
    ]
    assert ("rows.csv", "name: Bob role: agent") in base
