import importlib
import json
import mmap
import sys
from pathlib import Path
from types import ModuleType

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
# benchmarks/scale.py measures memory with the POSIX-only resource module.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs resource")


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
    assert {doc.duplicate_kind for doc in duplicates} == set(corpus.DUPLICATE_KINDS)
    exact = next(doc for doc in duplicates if doc.duplicate_kind == "exact")
    source = next(doc for doc in first if doc.name == exact.duplicate_of)
    assert exact.text == source.text
    html_docs = [doc for doc in first if doc.kind == "html"]
    assert html_docs
    present = {
        category
        for category, marker in corpus.BOILERPLATE_MARKERS.items()
        if marker in html_docs[0].text
    }
    assert present >= {"nav", "footer", "script", "style"}
    assert len(present & {"cookie_banner", "cookie_banner_heldout"}) == 1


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

    metrics = real_docs.retrieval_metrics(chunks, [("alpha beta", "v2/en/a.mdx")], 5)

    assert metrics["redundant_share_top_k"] == 0.5


def test_real_docs_hit_requires_the_queried_version(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    real_docs = importlib.import_module("real_docs")
    chunks = [
        ("v1/en/a.mdx", "agents plan work and call tools"),
        ("edge/en/b.mdx", "flows route events between steps"),
    ]

    metrics = real_docs.retrieval_metrics(
        chunks, [("agents call tools", "edge/en/a.mdx")], 1
    )

    assert metrics["hit_at_k"] == 0.0
    assert metrics["hit_at_k_any_version"] == 1.0


def test_corpus_duplicate_kinds_match_their_labels(bench):
    import random

    corpus, _ = bench
    [source] = corpus.generate_corpus(1, seed=3, duplicate_rate=0)
    words = source.text.split()

    for kind, differs in corpus.DUPLICATE_KINDS.items():
        copy = corpus.make_duplicate(random.Random(0), source.text, kind)
        assert (copy.split() != words) is differs, kind

    def changed(kind: str) -> int:
        copy = corpus.make_duplicate(random.Random(0), source.text, kind).split()
        return sum(a != b for a, b in zip(copy, words, strict=True))

    assert changed("near") < changed("near_5pct") < changed("near_15pct")


def test_corpus_cookie_banner_labels_match_the_cleaner(bench):
    from preembed import clean_text

    corpus, _ = bench
    markers = corpus.BOILERPLATE_MARKERS
    banners = corpus.COOKIE_BANNERS_IN_VOCABULARY + corpus.COOKIE_BANNERS_HELD_OUT
    docs = [
        doc
        for doc in corpus.generate_corpus(200, duplicate_rate=0)
        if doc.kind == "html"
    ]
    seen = set()

    for doc in docs:
        held_out = markers["cookie_banner_heldout"] in doc.text
        seen.update(banner for banner in banners if f"<div {banner}>" in doc.text)
        cleaned = clean_text(doc.text)
        assert (markers["cookie_banner_heldout"] in cleaned) is held_out
        assert markers["cookie_banner"] not in cleaned

    assert seen == set(banners)


def test_corpus_unicode_option_adds_non_ascii_words(bench):
    corpus, _ = bench
    plain = corpus.generate_corpus(20, seed=5)
    mixed = corpus.generate_corpus(20, seed=5, unicode=True)

    assert all(doc.text.isascii() for doc in plain)
    assert [doc.name for doc in mixed] == [doc.name for doc in plain]
    text = "".join(doc.text for doc in mixed)
    assert {"é", "東", "🚀"} <= set(text)


def test_minhash_baseline_uses_preembed_shingles(bench):
    from preembed import dedupe_chunks

    _, run_benchmarks = bench
    base = [f"Word{i}, item" if i % 2 else f"term{i}" for i in range(60)]
    for edits in (1, 2, 4):
        variant = list(base)
        for position in range(edits):
            variant[10 + 15 * position] = "CHANGED"
        left, right = " ".join(base), " ".join(variant).upper()
        similarity = run_benchmarks.jaccard(
            run_benchmarks.preembed_shingles(left),
            run_benchmarks.preembed_shingles(right),
        )
        removed = len(dedupe_chunks([left, right], near_duplicate_threshold=0.9)) == 1
        assert removed is (similarity >= 0.9), (edits, similarity)


@posix_only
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


@posix_only
def test_scale_growth_fit_ignores_a_spike_at_the_end(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    scale = importlib.import_module("scale")
    # 2 MiB of RSS per input MiB, with a transient 50 MiB allocation in the last batch.
    points = [[x, 100 + 2 * x] for x in range(0, 100, 5)] + [[100, 300 + 50]]

    assert 1.9 < scale.growth_per_mb(points) < 2.6
    assert scale.growth_per_mb([[0, 10], [50, 10], [100, 10]]) == 0
    assert scale.growth_per_mb([[10, 1]]) is None


@posix_only
def test_scale_warmup_reads_utf8_like_the_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    scale = importlib.import_module("scale")
    (tmp_path / "a.md").write_bytes("Caf\u00e9 \u2014 na\u00efve".encode())
    (tmp_path / "b.md").write_bytes(b"latin-1 \xe9")

    text = scale.warmup_text([tmp_path / "a.md", tmp_path / "b.md"])

    assert text == "Caf\u00e9 \u2014 na\u00efve\n\nlatin-1 \ufffd"


@posix_only
def test_scale_current_rss_falls_when_memory_is_freed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    scale = importlib.import_module("scale")
    source, current_rss = scale.current_rss_reader()
    if source.startswith("ru_maxrss"):
        pytest.skip("no current RSS reader on this platform")

    # An anonymous mapping: unmapping returns it, unlike memory malloc may cache.
    block = mmap.mmap(-1, 128 * 1024 * 1024)
    for _ in range(128):
        block.write(b"x" * 1024 * 1024)
    held = current_rss()
    block.close()
    assert current_rss() < held - 64 * 1024 * 1024 <= scale.peak_rss_bytes()


@posix_only
def test_scale_rss_reader_falls_back_to_the_peak(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    scale = importlib.import_module("scale")
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(scale.sys, "platform", "sunos5")

    assert scale.current_rss_reader() == ("ru_maxrss (peak)", scale.peak_rss_bytes)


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


def test_generalization_counts_chunks_removed_by_dedupe(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.syspath_prepend(str(BENCH_DIR))
    generalization = importlib.import_module("generalization")
    page = "# Agents\n\n" + "Agents plan work and call tools to finish tasks. " * 20
    (tmp_path / "a.md").write_text(page, encoding="utf-8")
    (tmp_path / "copy.md").write_text(page, encoding="utf-8")
    (tmp_path / "b.md").write_text("Flows route events between steps.", "utf-8")

    row = generalization.measure(tmp_path, None)

    assert row["files"] == 3
    assert row["removed"] == row["chunks_without_dedupe"] - row["chunks_with_dedupe"]
    assert row["removed"] > 0
    assert row["removed_by_kind"] == {"exact": row["removed"]}


def _html_tag_stack_errors(text: str) -> list[str]:
    from html.parser import HTMLParser

    void = {"meta", "br", "img", "link", "hr", "input"}

    class Checker(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[str] = []
            self.errors: list[str] = []

        def handle_starttag(self, tag, attrs):
            if tag not in void:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if not self.stack or self.stack.pop() != tag:
                self.errors.append(tag)

    checker = Checker()
    checker.feed(text)
    checker.close()
    return checker.errors + checker.stack


@pytest.mark.parametrize("kind", ["sentence_edit", "reorder"])
def test_corpus_html_mutations_keep_markup_intact(bench, kind):
    import random
    import re

    corpus, _ = bench
    markers = corpus.BOILERPLATE_MARKERS
    sources = [
        doc
        for doc in corpus.generate_corpus(80, duplicate_rate=0)
        if doc.kind == "html"
    ]
    assert sources
    changed = 0
    for seed, source in enumerate(sources):
        copy = corpus.make_duplicate(random.Random(seed), source.text, kind)
        changed += copy != source.text

        assert _html_tag_stack_errors(copy) == []
        for tag, category in (
            ("nav", "nav"),
            ("footer", "footer"),
            ("style", "style"),
            ("script", "script"),
        ):
            inside = re.findall(f"<{tag}[^>]*>(.*?)</{tag}>", copy, re.S)
            assert any(markers[category] in part for part in inside), (kind, tag)
        banners = re.findall(r"<div [^>]*>We use cookies(.*?)</div>", copy, re.S)
        assert len(banners) == 1 and "bpcookie" in banners[0]
        # The skeleton outside <main> is untouched.
        outside = re.compile(r"<main>.*</main>", re.S)
        assert outside.sub("", copy) == outside.sub("", source.text)
        # Same elements, only their text or order may differ.
        tags = sorted(re.findall(r"</?\w+", copy))
        assert tags == sorted(re.findall(r"</?\w+", source.text))
    assert changed == len(sources)


def test_web_extraction_scores_rows_with_the_dataset_scorer(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    import gzip

    monkeypatch.syspath_prepend(str(BENCH_DIR))
    web = importlib.import_module("web_extraction")
    dataset = tmp_path / "dataset"
    (dataset / "html").mkdir(parents=True)
    article = "Refunds are issued within fourteen days of a return."
    pages = {
        "kept": f"<nav>Home About</nav><p>{article}</p>",
        "lost": f"<script>{article}</script><p>Menu only</p>",
    }
    for key, html in pages.items():
        with gzip.open(dataset / "html" / f"{key}.html.gz", "wt", encoding="utf8") as f:
            f.write(html)
    truth = {key: {"articleBody": article, "url": key} for key in pages}
    (dataset / "ground-truth.json").write_text(json.dumps(truth), encoding="utf8")
    # A stand-in for the dataset's evaluate.py: word overlap counts.
    (dataset / "evaluate.py").write_text(
        "def string_shingle_matching(true, pred):\n"
        "    t, p = set(true.split()), set(pred.split())\n"
        "    return len(t & p), len(p - t), len(t - p)\n"
        "def metrics_from_tp_fp_fns(counts):\n"
        "    r = sum(tp / (tp + fn) for tp, fp, fn in counts) / len(counts)\n"
        "    p = sum(tp / (tp + fp) if tp + fp else 0 for tp, fp, fn in counts) / len(counts)\n"
        "    return {'f1': 2 * p * r / (p + r), 'precision': p, 'recall': r}\n",
        encoding="utf8",
    )
    monkeypatch.setattr(
        web,
        "extractors",
        lambda: {
            "preembed `clean_text`": ("preembed", __import__("preembed").clean_text)
        },
    )
    out = tmp_path / "web.json"

    assert (
        web.main(["--dataset", str(dataset), "--repeats", "1", "--out", str(out)]) == 0
    )

    (row,) = json.loads(out.read_text())["results"]
    assert row["pages_lost"] == 1
    assert row["recall"] == pytest.approx(0.5)
