"""Main-content extraction on real web pages: preembed against common HTML tools.

Uses the Zyte (Scrapinghub) article extraction benchmark: 181 news and blog pages
with hand-labelled article text (MIT license). The repository is cloned once, at a
pinned commit, into ``~/.cache/preembed-bench/``, and outputs are scored with its
own ``evaluate.py``: precision, recall and F1 of word shingles against the labelled
article, averaged over pages. Times are the best of ``--repeats`` runs over all pages.

    python benchmarks/web_extraction.py
    python benchmarks/web_extraction.py --out benchmarks/results/web.json

Competitors are optional: install them with ``pip install -e ".[bench]"``; rows
whose package is missing are skipped with a note.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import subprocess
import sys
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType
from typing import Any

CACHE_DIR = Path.home() / ".cache" / "preembed-bench"
DATASET_URL = "https://github.com/scrapinghub/article-extraction-benchmark.git"
DATASET_COMMIT = "4a3bc979f76c0df73cb95fe272e2fc1b96f9f010"
# Page chrome dropped by the "drop tags" parser rows, the same tags for each.
CHROME_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside"]

Extractor = Callable[[str], str]


def checkout(cache_dir: Path) -> Path:
    """Clone the dataset at ``DATASET_COMMIT`` (reused if present)."""
    repo = cache_dir / "article-extraction-benchmark"
    if not repo.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", DATASET_URL, str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "checkout", "--quiet", DATASET_COMMIT], check=True
    )
    return repo


def load_dataset(repo: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """Pages by id (UTF-8 decoded, as the dataset's own extractors read them) and
    the ground truth."""
    pages = {}
    for path in sorted((repo / "html").glob("*.html.gz")):
        with gzip.open(path, "rt", encoding="utf8") as handle:
            pages[path.name.split(".")[0]] = handle.read()
    truth = json.loads((repo / "ground-truth.json").read_text(encoding="utf8"))
    return pages, truth


def load_scorer(repo: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("aeb_evaluate", repo / "evaluate.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(
    scorer: ModuleType, truth: dict[str, Any], output: dict[str, str]
) -> dict[str, float]:
    """Mean precision, recall and F1 of word shingles over all pages."""
    counts = [
        scorer.string_shingle_matching(
            true=truth[key].get("articleBody", ""), pred=output.get(key) or ""
        )
        for key in truth
    ]
    metrics: dict[str, float] = scorer.metrics_from_tp_fp_fns(counts)
    metrics["pages_lost"] = sum(
        1 for tp, _, fn in counts if tp + fn > 0 and tp / (tp + fn) < 0.5
    )
    return metrics


def extractors() -> dict[str, tuple[str, Extractor]]:
    """Row name -> (distribution whose version is reported, function)."""
    rows: dict[str, tuple[str, Extractor]] = {}

    import preembed

    rows["preembed `clean_text`"] = ("preembed", preembed.clean_text)
    from preembed.web import extract_main_content, require_html_extractor

    for name in ("trafilatura", "resiliparse"):
        try:
            require_html_extractor(name)
        except ImportError:
            continue
        rows[f"preembed + `html_extractor={name!r}`"] = (
            name,
            lambda html, name=name: preembed.clean_text(
                extract_main_content(html, name), preserve_structure=True
            ),
        )
    try:
        from bs4 import BeautifulSoup

        rows["BeautifulSoup `get_text` (html.parser)"] = (
            "beautifulsoup4",
            lambda html: BeautifulSoup(html, "html.parser").get_text(" ", strip=True),
        )

        def soup_drop_tags(html: str) -> str:
            soup = BeautifulSoup(html, "lxml")
            for tag in soup(CHROME_TAGS):
                tag.decompose()
            return soup.get_text(" ", strip=True)

        importlib.import_module("lxml")
        rows["BeautifulSoup (lxml) + drop chrome tags"] = (
            "beautifulsoup4",
            soup_drop_tags,
        )
    except ImportError:
        pass
    try:
        from selectolax.lexbor import LexborHTMLParser

        def selectolax_drop_tags(html: str) -> str:
            tree = LexborHTMLParser(html)
            tree.strip_tags(CHROME_TAGS)
            body = tree.body
            return body.text(separator=" ", strip=True) if body else ""

        rows["selectolax (Lexbor) + drop chrome tags"] = (
            "selectolax",
            selectolax_drop_tags,
        )
    except ImportError:
        pass
    try:
        from resiliparse.extract.html2text import extract_plain_text

        rows["resiliparse plain text"] = (
            "resiliparse",
            lambda html: extract_plain_text(html, main_content=False),
        )
        rows["resiliparse main content"] = (
            "resiliparse",
            lambda html: extract_plain_text(html, main_content=True),
        )
    except ImportError:
        pass
    try:
        import trafilatura

        rows["trafilatura"] = (
            "trafilatura",
            lambda html: trafilatura.extract(html, include_comments=False) or "",
        )
    except ImportError:
        pass
    try:
        import html_text
        from readability import Document

        rows["readability-lxml"] = (
            "readability-lxml",
            lambda html: html_text.extract_text(
                Document(html).summary(html_partial=True)
            ),
        )
    except ImportError:
        pass
    return rows


def measure(
    pages: dict[str, str], extract: Extractor, repeats: int
) -> tuple[float, dict[str, str]]:
    """Best time over ``repeats`` runs on all pages, and the last run's output."""
    extract(next(iter(pages.values())))  # imports and lazy setup are not timed
    best = float("inf")
    output: dict[str, str] = {}
    for _ in range(repeats):
        started = time.perf_counter()
        output = {key: extract(html) or "" for key, html in pages.items()}
        best = min(best, time.perf_counter() - started)
    return best, output


def _version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "?"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="use an existing checkout of the dataset instead of cloning",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, help="also write results as JSON")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    repo = args.dataset or checkout(args.cache_dir)
    pages, truth = load_dataset(repo)
    scorer = load_scorer(repo)
    megabytes = sum(len(html.encode()) for html in pages.values()) / 1e6

    results = []
    for name, (distribution, extract) in extractors().items():
        seconds, output = measure(pages, extract, args.repeats)
        metrics = score(scorer, truth, output)
        results.append(
            {
                "name": name,
                "version": _version(distribution),
                "seconds": seconds,
                "mb_per_s": megabytes / seconds,
                **metrics,
            }
        )
        print(f"[done] {name}", file=sys.stderr)

    print(
        f"{len(pages)} pages, {megabytes:.1f} MB; best of {args.repeats} runs; "
        "scored with the dataset's evaluate.py\n"
    )
    print(
        "| extractor | version | seconds | MB/s | F1 | precision | recall "
        "| pages with < 50% of the article |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in results:
        print(
            f"| {row['name']} | {row['version']} | {row['seconds']:.3f} "
            f"| {row['mb_per_s']:.0f} | {row['f1']:.3f} | {row['precision']:.3f} "
            f"| {row['recall']:.3f} | {row['pages_lost']} |"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(
                {"pages": len(pages), "megabytes": megabytes, "results": results},
                indent=2,
            ),
            encoding="utf8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
