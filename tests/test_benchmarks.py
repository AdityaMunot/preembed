import importlib
import json
from pathlib import Path
from types import ModuleType

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    return importlib.import_module("corpus"), importlib.import_module("run_benchmarks")


def test_corpus_generator_is_deterministic(bench):
    corpus, _ = bench
    first = corpus.generate_corpus(40, seed=7, duplicate_rate=0.25)
    second = corpus.generate_corpus(40, seed=7, duplicate_rate=0.25)
    other_seed = corpus.generate_corpus(40, seed=8, duplicate_rate=0.25)

    assert first == second
    assert first != other_seed
    assert len(first) == 40
    duplicates = [doc for doc in first if doc.duplicate_of]
    assert len(duplicates) == 10
    assert {doc.duplicate_kind for doc in duplicates} == {
        "exact",
        "reformatted",
        "near",
    }
    exact = next(doc for doc in duplicates if doc.duplicate_kind == "exact")
    source = next(doc for doc in first if doc.name == exact.duplicate_of)
    assert exact.text == source.text
    html_docs = [doc for doc in first if doc.kind == "html"]
    assert html_docs
    assert all(
        marker in html_docs[0].text for marker in corpus.BOILERPLATE_MARKERS.values()
    )


def test_run_benchmarks_on_tiny_corpus_without_competitors(bench, tmp_path, capsys):
    _, run_benchmarks = bench
    results_dir = tmp_path / "results"

    exit_code = run_benchmarks.main(
        [
            "--docs",
            "12",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--chunk-size",
            "64",
            "--overlap",
            "8",
            "--skip-competitors",
            "--corpus-dir",
            str(tmp_path / "corpus"),
            "--results-dir",
            str(results_dir),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "## Cleaning" in output
    assert "preembed Pipeline.run" in output
    [results_file] = results_dir.glob("*.json")
    report = json.loads(results_file.read_text())
    sections = report["sections"]
    assert {row["name"] for row in sections["chunking"]["rows"]} == {
        "preembed.chunk_text"
    }
    assert sections["token_chunking"]["rows"] == []
    [quality] = sections["quality"]["rows"]
    assert quality["dup_exact_removed_pct"] in (None, 100.0)
    assert quality["leak_nav"] == 0.0
    assert report["environment"]["versions"]["preembed"]


def test_run_benchmarks_accepts_source_folder(bench, tmp_path, capsys):
    _, run_benchmarks = bench
    source = tmp_path / "docs"
    source.mkdir()
    (source / "a.md").write_text("# Title\n\n" + "alpha beta gamma delta " * 40)
    (source / "b.html").write_text("<p>" + "epsilon zeta eta " * 40 + "</p>")

    exit_code = run_benchmarks.main(
        [
            "--source",
            str(source),
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--chunk-size",
            "32",
            "--overlap",
            "4",
            "--skip-competitors",
            "--results-dir",
            str(tmp_path / "results"),
        ]
    )

    assert exit_code == 0
    assert "quality skipped" in capsys.readouterr().out


def test_run_benchmarks_refuses_to_delete_unrelated_corpus_dir(bench, tmp_path):
    _, run_benchmarks = bench
    precious = tmp_path / "notes.md"
    precious.write_text("keep me", encoding="utf-8")

    with pytest.raises(SystemExit, match="refusing to overwrite"):
        run_benchmarks.main(
            ["--corpus-dir", str(tmp_path), "--docs", "5", "--skip-competitors"]
        )

    assert precious.read_text(encoding="utf-8") == "keep me"


def test_run_benchmarks_validates_corpus_settings_before_touching_disk(bench, tmp_path):
    _, run_benchmarks = bench
    precious = tmp_path / "notes.md"
    precious.write_text("keep me", encoding="utf-8")

    with pytest.raises(SystemExit, match="invalid corpus settings"):
        run_benchmarks.main(["--corpus-dir", str(tmp_path), "--docs", "0"])

    assert precious.exists()


def test_token_benchmark_accepts_special_token_text(bench):
    _, run_benchmarks = bench
    comp = run_benchmarks.Competitors(enabled=True)
    if comp.tiktoken is None:
        pytest.skip("tiktoken not installed")

    rows, _ = run_benchmarks.bench_token_chunking(
        comp,
        ["Data ends with <|endoftext|> here. " * 40],
        chunk_size=32,
        overlap=4,
        repeats=1,
        warmup=0,
    )

    assert rows
    assert all(row["max_units"] <= 32 for row in rows)


def test_benchmark_loader_matches_pipeline_suffixes(bench):
    from preembed.readers import DEFAULT_READERS

    corpus, _ = bench
    assert corpus.SUPPORTED_SUFFIXES == frozenset(DEFAULT_READERS)


def test_real_docs_benchmark_dedupes_versioned_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
):
    pytest.importorskip("tiktoken")
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    real_docs = importlib.import_module("real_docs")
    body = "Agents plan work and call tools to finish <|endoftext|> tasks. " * 30
    for version in ("v1", "v2", "edge", ".drafts"):
        page = tmp_path / version / "en" / "concepts" / "agents.mdx"
        page.parent.mkdir(parents=True)
        page.write_text(
            f"---\ndescription: How agents plan and call tools\n---\n{body}",
            encoding="utf-8",
        )
    out = tmp_path / "results.json"

    assert (
        real_docs.main(
            [str(tmp_path), "--chunk-size", "64", "--overlap", "8", "--out", str(out)]
        )
        == 0
    )

    rows = {row["recipe"]: row for row in json.loads(out.read_text())["rows"]}
    preembed_row = rows["preembed Pipeline"]
    assert preembed_row["hit_at_k"] == 1.0
    assert preembed_row["distinct_pages_top_k"] == 1.0
    assert preembed_row["redundant_share_top_k"] == 0.0
    assert "3 en files, 3 versions" in capsys.readouterr().out


def test_real_docs_benchmark_rejects_missing_query_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys
):
    pytest.importorskip("tiktoken")
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    real_docs = importlib.import_module("real_docs")
    page = tmp_path / "v1" / "en" / "intro.mdx"
    page.parent.mkdir(parents=True)
    page.write_text("---\ndescription: An intro page for agents\n---\nBody.")

    assert real_docs.main([str(tmp_path), "--latest", "edge"]) == 2
    assert "no queries" in capsys.readouterr().err


def test_real_docs_redundancy_counts_only_returned_results(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    real_docs = importlib.import_module("real_docs")
    text = "alpha beta gamma delta epsilon zeta"
    chunks = [("v1/en/a.mdx", text), ("v2/en/a.mdx", text)]

    metrics = real_docs.retrieval_metrics(chunks, [("alpha beta", "a.mdx")], 5)

    assert metrics["redundant_share_top_k"] == 0.5


def test_scale_wikitext_parser_converts_padded_headings(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    scale = importlib.import_module("scale")
    raw = [
        " \n",
        " = Valkyria Chronicles = \n",
        " Intro text . \n",
        " = = Gameplay = = \n",
        " Body . \n",
        " = = = Combat = = = \n",
        " = Second = \n",
    ]

    articles = list(scale.wikitext_to_markdown(raw))

    assert [title for title, _ in articles] == ["Valkyria Chronicles", "Second"]
    assert articles[0][1] == (
        "# Valkyria Chronicles\nIntro text .\n\n## Gameplay\nBody .\n\n### Combat\n"
    )


def test_real_docs_loader_lists_folder_with_default_readers(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    real_docs = importlib.import_module("real_docs")
    page = tmp_path / "v1" / "en" / "agents.mdx"
    page.parent.mkdir(parents=True)
    page.write_text("Agents call tools.", encoding="utf-8")

    assert real_docs.load_docs(tmp_path, "en") == [
        ("v1/en/agents.mdx", "Agents call tools.")
    ]
