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
