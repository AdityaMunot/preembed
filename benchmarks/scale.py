"""Scale benchmark: throughput and peak memory of Pipeline.run() and Pipeline.stream().

Builds a folder corpus of ``--size-mb`` MiB (sizes are in MiB throughout), then runs each mode in a fresh
subprocess so peak RSS is measured per mode. Default corpus is WikiText-103 (raw
train split, about 511 MiB of Wikipedia articles, CC BY-SA), downloaded once over
HTTPS into ``benchmarks/.cache``. Sizes beyond one copy repeat the articles, so the
extra passes are exact duplicates. ``--synthetic`` builds realistic markdown, HTML
and log documents offline with a controlled duplicate rate instead.

    python benchmarks/scale.py --size-mb 100
    python benchmarks/scale.py --size-mb 1024 --modes stream
    python benchmarks/scale.py --synthetic --size-mb 1024 --duplicate-rate 0.15
    python benchmarks/scale.py --synthetic --size-mb 100 --workers 8

Results print as a markdown table and are written to ``benchmarks/results/``.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import random
import re
import resource
import shutil
import subprocess
import sys
import time
import tracemalloc
import urllib.request
import zipfile
from collections import deque
from collections.abc import Iterable, Iterator
from itertools import accumulate
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
CACHE_DIR = BENCH_DIR / ".cache"
RESULTS_DIR = BENCH_DIR / "results"
WIKITEXT_URL = "https://wikitext.smerity.com/wikitext-103-raw-v1.zip"
WIKITEXT_MEMBER = "wikitext-103-raw/wiki.train.raw"
MODES = ("run", "stream", "stream-nodedupe")
FILES_PER_DIR = 1000
# Score histogram bucket upper bounds; 0.5 is the pipeline's low-quality cutoff.
SCORE_BUCKETS = (0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.01)
# Synthetic duplicates copy one of this many recent originals, so generation
# memory stays bounded at any corpus size.
_RECENT_ORIGINALS = 2000
# Raw WikiText lines look like " = Title = " and " = = Section = = ", padded with spaces.
_TITLE = re.compile(r"^= ([^=].*) =$")
_HEADING = re.compile(r"^(=(?: =)+) (.+?) =(?: =)*$")

# All sizes this script reports are binary MiB (JSON keys keep the "mb" names).
MB = 1024 * 1024


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


# --- corpus ------------------------------------------------------------------


def wikitext_articles() -> Iterator[tuple[str, str]]:
    """Yield (title, markdown text) per WikiText-103 train article."""
    archive = CACHE_DIR / "wikitext-103-raw-v1.zip"
    if not archive.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading {WIKITEXT_URL} ...", file=sys.stderr)
        partial = archive.with_suffix(".part")
        request = urllib.request.Request(
            WIKITEXT_URL, headers={"User-Agent": "preembed-benchmark"}
        )
        with urllib.request.urlopen(request) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(archive)
    with zipfile.ZipFile(archive) as bundle, bundle.open(WIKITEXT_MEMBER) as raw:
        yield from wikitext_to_markdown(io.TextIOWrapper(raw, encoding="utf-8"))


def wikitext_to_markdown(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Split raw WikiText lines into (title, markdown text) articles."""
    title: str | None = None
    body: list[str] = []
    for line in lines:
        line = line.strip()
        match = _TITLE.match(line)
        if match:
            if title is not None:
                yield title, "\n".join(body) + "\n"
            title, body = match.group(1), [f"# {match.group(1)}"]
            continue
        heading = _HEADING.match(line)
        if heading:
            level = heading.group(1).count("=")
            body.append(f"{'#' * level} {heading.group(2)}")
        elif line:
            body.append(line)
            body.append("")
    if title is not None:
        yield title, "\n".join(body) + "\n"


def synthetic_documents(duplicate_rate: float, seed: int) -> Iterator[tuple[str, str]]:
    """Endless corpus.py-style documents; ``duplicate_rate`` of them are copies."""
    from corpus import (
        _html_doc,
        _log_doc,
        _markdown_doc,
        _perturb_words,
        _reformat,
    )

    rng = random.Random(seed)
    recent: deque[tuple[str, str]] = deque(maxlen=_RECENT_ORIGINALS)
    kinds = ("exact", "reformatted", "near")
    for index in range(sys.maxsize):
        if recent and rng.random() < duplicate_rate:
            suffix, text = rng.choice(recent)
            kind = kinds[index % len(kinds)]
            if kind == "reformatted":
                text = _reformat(text)
            elif kind == "near":
                text = _perturb_words(rng, text)
            yield f"dup_{kind}_{index:07d}{suffix}", text
            continue
        roll = rng.random()
        if roll < 0.4:
            suffix, text = ".md", _markdown_doc(rng)
        elif roll < 0.8:
            suffix, text = ".html", _html_doc(rng)
        else:
            suffix, text = ".log", _log_doc(rng)
        recent.append((suffix, text))
        yield f"doc_{index:07d}{suffix}", text


def build_corpus(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    """Write the corpus folder once per configuration and return it with its stats."""
    if args.synthetic:
        name = f"synthetic-{args.size_mb}mb-dup{args.duplicate_rate}-seed{args.seed}"
    else:
        name = f"wikitext103-v2-{args.size_mb}mb"
    folder = CACHE_DIR / "scale" / name
    manifest = folder / ".corpus.json"
    if manifest.exists():
        return folder, json.loads(manifest.read_text())

    target = args.size_mb * MB
    written = files = passes = 0
    started = time.perf_counter()
    while written < target:
        passes += 1
        if args.synthetic:
            docs = synthetic_documents(args.duplicate_rate, args.seed)
        else:
            docs = (
                (f"p{passes}_{i:06d}.md", text)
                for i, (_, text) in enumerate(wikitext_articles())
            )
        for doc_name, text in docs:
            data = text.encode("utf-8")[: target - written]
            # A truncated tail may split a multibyte character; drop the partial one.
            text = data.decode("utf-8", errors="ignore")
            path = folder / f"{files // FILES_PER_DIR:04d}" / doc_name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            written += len(data)
            files += 1
            if written >= target:
                break
    info = {
        "source": "synthetic" if args.synthetic else "wikitext-103-raw train",
        "bytes": written,
        "files": files,
        "passes": passes,
        "duplicate_rate": args.duplicate_rate if args.synthetic else None,
        "build_seconds": round(time.perf_counter() - started, 1),
    }
    manifest.write_text(json.dumps(info, indent=1))
    return folder, info


# --- measurement (runs in a fresh subprocess per mode) -------------------------


class _Summary:
    def __init__(self) -> None:
        self.chunks = 0
        self.words = 0
        self.duplicates = 0
        self.low_quality = 0
        self.histogram = [0] * len(SCORE_BUCKETS)

    def add(self, result: Any) -> None:
        self.chunks += result.stats.total_chunks
        self.words += round(result.stats.average_chunk_size * result.stats.total_chunks)
        self.duplicates += len(result.duplicates)
        self.low_quality += result.stats.low_quality_chunk_count
        for chunk in result.scored_chunks:
            bucket = next(i for i, top in enumerate(SCORE_BUCKETS) if chunk.score < top)
            self.histogram[bucket] += 1


def measure(
    folder: Path,
    mode: str,
    batch_size: int,
    trace: bool,
    total_bytes: int,
    workers: int = 1,
) -> dict[str, Any]:
    from preembed import Pipeline
    from preembed.pipeline import _list_folder

    # Bytes read after the first n documents, in the order the pipeline reads them.
    read_after = list(
        accumulate((path.stat().st_size for path in _list_folder(folder)[0]), initial=0)
    )
    baseline = peak_rss_bytes()
    if trace:
        tracemalloc.start()
    pipeline = Pipeline(dedupe=mode != "stream-nodedupe", max_workers=workers)
    summary = _Summary()
    # (MiB read so far, peak RSS MiB) after each stream batch.
    growth: list[tuple[float, float]] = []
    started = time.perf_counter()
    if mode == "run":
        summary.add(pipeline.run(str(folder)))
    else:
        documents = 0
        for result in pipeline.stream(str(folder), batch_size=batch_size):
            summary.add(result)
            documents += result.stats.total_documents
            growth.append((read_after[documents] / MB, peak_rss_bytes() / MB))
    seconds = time.perf_counter() - started
    traced_peak = tracemalloc.get_traced_memory()[1] if trace else None
    produced = summary.chunks + summary.duplicates
    return {
        "mode": mode if workers == 1 else f"{mode} ({workers} workers)",
        "seconds": round(seconds, 2),
        "mb_per_s": round(total_bytes / MB / seconds, 1),
        "baseline_rss_mb": round(baseline / MB),
        "peak_rss_mb": round(peak_rss_bytes() / MB),
        "python_peak_mb": round(traced_peak / MB) if traced_peak is not None else None,
        "chunks": summary.chunks,
        "duplicates_removed": summary.duplicates,
        "duplicate_ratio": round(summary.duplicates / produced, 4) if produced else 0,
        "mean_words": round(summary.words / summary.chunks, 1) if summary.chunks else 0,
        "low_quality": summary.low_quality,
        "score_histogram": dict(zip(map(str, SCORE_BUCKETS), summary.histogram)),
        "rss_growth": growth[:: max(1, len(growth) // 20)] + growth[-1:],
    }


def growth_per_mb(points: list[list[float]]) -> float | None:
    """Peak-RSS slope (MiB per input MiB) over the last three quarters of the input."""
    if len(points) < 2:
        return None
    total = points[-1][0]
    start = next((p for p in points if p[0] >= total / 4), points[0])
    end = points[-1]
    if end[0] <= start[0]:
        return None
    return round((end[1] - start[1]) / (end[0] - start[0]), 3)


# --- driver ------------------------------------------------------------------


def machine() -> dict[str, str]:
    import preembed

    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "preembed": getattr(preembed, "__version__", "unknown"),
    }
    if sys.platform == "darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("ram", "hw.memsize")):
            out = subprocess.run(
                ["sysctl", "-n", name], capture_output=True, text=True, check=False
            ).stdout.strip()
            info[key] = f"{int(out) // 1024**3} GB" if key == "ram" and out else out
    return info


def report(corpus: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        f"Corpus: {corpus['source']}, {corpus['bytes'] / MB:.0f} MiB, "
        f"{corpus['files']} files, {corpus['passes']} pass(es)",
        "",
        "| mode | seconds | MiB/s | peak RSS (MiB) | Python peak (MiB) | chunks "
        "| duplicates removed | low quality | RSS growth (MiB per input MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        slope = growth_per_mb(row["rss_growth"])
        lines.append(
            f"| {row['mode']} | {row['seconds']} | {row['mb_per_s']} "
            f"| {row['peak_rss_mb']} | {row['python_peak_mb'] or '-'} "
            f"| {row['chunks']} | {row['duplicates_removed']} "
            f"| {row['low_quality']} | {'-' if slope is None else slope} |"
        )
    lines.append("")
    lines.append("Score histogram (upper bound: chunks):")
    for row in rows:
        if any(row["score_histogram"].values()):
            lines.append(f"- {row['mode']}: {row['score_histogram']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size-mb", type=int, default=100, help="corpus size in MiB")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--duplicate-rate", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--modes", default="run,stream")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1, help="Pipeline max_workers")
    parser.add_argument(
        "--tracemalloc",
        action="store_true",
        help="also report peak Python allocations (slows the run down)",
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.size_mb <= 0:
        parser.error("--size-mb must be positive")
    if not 0 <= args.duplicate_rate < 1:
        parser.error("--duplicate-rate must be in [0, 1)")
    modes = args.modes.split(",")
    if unknown := set(modes) - set(MODES):
        parser.error(f"unknown modes {sorted(unknown)}; choose from {MODES}")

    folder, corpus = build_corpus(args)
    if args.worker:
        result = measure(
            folder,
            args.worker,
            args.batch_size,
            args.tracemalloc,
            corpus["bytes"],
            args.workers,
        )
        print(json.dumps(result))
        return 0

    rows = []
    for mode in modes:
        print(f"measuring {mode} on {folder} ...", file=sys.stderr)
        command = [sys.executable, __file__, "--worker", mode, *(argv or sys.argv[1:])]
        out = subprocess.run(command, capture_output=True, text=True, check=True)
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))

    text = report(corpus, rows)
    print(text)
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"scale-{folder.name}-{stamp}.json"
    out_path.write_text(
        json.dumps({"machine": machine(), "corpus": corpus, "rows": rows}, indent=1)
    )
    print(f"\nwrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
