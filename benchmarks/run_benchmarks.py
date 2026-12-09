"""Reproducible benchmarks for preembed against common Python alternatives.

Measures cleaning, chunking, dedupe, and end-to-end throughput on a deterministic
synthetic corpus (or any folder via --source), plus quality signals where the
synthetic ground truth is known. Competitor libraries are optional; missing ones
are skipped with a note.

Usage:
    pip install -e ".[bench]"
    python benchmarks/run_benchmarks.py --docs 2000
"""

from __future__ import annotations

import argparse
import html
import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from corpus import (
    BOILERPLATE_MARKERS,
    DEFAULT_DUPLICATE_RATE,
    DEFAULT_SEED,
    DUPLICATE_KINDS,
    MANIFEST_NAME,
    Document,
    generate_corpus,
    load_folder,
    write_corpus,
)
from preembed import Pipeline, chunk_text, clean_text, dedupe_chunks

BENCH_DIR = Path(__file__).resolve().parent
LIBRARIES = (
    "preembed",
    "beautifulsoup4",
    "langchain-text-splitters",
    "semchunk",
    "chonkie",
    "tiktoken",
    "datasketch",
)

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w]+")


class Competitors:
    """Optional third-party modules; attributes are None when unavailable."""

    def __init__(self, enabled: bool) -> None:
        self.bs4 = _optional("bs4", enabled)
        self.langchain = _optional("langchain_text_splitters", enabled)
        self.semchunk = _optional("semchunk", enabled)
        self.chonkie = _optional("chonkie", enabled)
        self.tiktoken = _optional("tiktoken", enabled)
        self.datasketch = _optional("datasketch", enabled)


def _optional(module: str, enabled: bool) -> Any:
    if not enabled:
        return None
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def measure(fn: Callable[[], Any], *, repeats: int, warmup: int) -> dict[str, Any]:
    """Run ``fn`` warmup + repeats times; return median timing and last result."""
    result = None
    for _ in range(warmup):
        result = fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "times_s": times,
        "result": result,
    }


def _row(name: str, timing: dict[str, Any], total_bytes: int, **extra: Any) -> dict:
    median = timing["median_s"]
    return {
        "name": name,
        "median_s": round(median, 6),
        "min_s": round(timing["min_s"], 6),
        "mb_per_s": round(total_bytes / 1e6 / median, 2) if median else None,
        "times_s": [round(value, 6) for value in timing["times_s"]],
        **extra,
    }


# --- Baseline implementations ---


def regex_clean(text: str) -> str:
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = html.unescape(_TAG_RE.sub(" ", text))
    return _SPACE_RE.sub(" ", text).strip()


def bs4_clean(
    bs4: Any, text: str, drop_tags: tuple[str, ...] = ("script", "style")
) -> str:
    soup = bs4.BeautifulSoup(text, "html.parser")
    for tag in soup(list(drop_tags)):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def preembed_shingles(text: str) -> set[str]:
    """3-word shingles normalized like preembed's dedupe (lowercase, \\w runs)."""
    words = _NON_WORD_RE.sub(" ", text.lower()).split()
    if len(words) < 3:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 1.0


def python_exact_dedupe(chunks: list[str]) -> list[str]:
    return list(dict.fromkeys(chunks))


def python_normalized_dedupe(chunks: list[str]) -> list[str]:
    seen: set[str] = set()
    kept = []
    for chunk in chunks:
        key = " ".join(chunk.casefold().split())
        if key not in seen:
            seen.add(key)
            kept.append(chunk)
    return kept


def minhash_dedupe(
    datasketch: Any,
    chunks: list[str],
    threshold: float,
    num_perm: int = 128,
    *,
    verify: bool = False,
) -> list[str]:
    keep = minhash_keep(datasketch, chunks, threshold, num_perm, verify=verify)
    return [chunks[index] for index in keep]


def minhash_keep(
    datasketch: Any,
    chunks: list[str],
    threshold: float,
    num_perm: int = 128,
    *,
    verify: bool = False,
) -> list[int]:
    """Indices kept by greedy MinHashLSH dedupe on preembed's 3-word shingles.

    Signatures are built with ``MinHash.bulk`` (shared permutations, one
    vectorized update per chunk). Without ``verify``, any LSH candidate removes
    the chunk (approximate); with it, a candidate must reach ``threshold`` exact
    Jaccard similarity, as in preembed.
    """
    sets = [preembed_shingles(chunk) for chunk in chunks]
    signatures = datasketch.MinHash.bulk(
        [[shingle.encode() for shingle in shingle_set] for shingle_set in sets],
        num_perm=num_perm,
    )
    lsh = datasketch.MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept: list[int] = []
    for index, signature in enumerate(signatures):
        candidates = lsh.query(signature)
        if verify:
            duplicate = any(
                jaccard(sets[index], sets[int(key)]) >= threshold for key in candidates
            )
        else:
            duplicate = bool(candidates)
        if duplicate:
            continue
        lsh.insert(str(index), signature)
        kept.append(index)
    return kept


def baseline_pipeline(
    comp: Competitors,
    source: Path,
    *,
    chunk_chars: int,
    overlap_chars: int,
    drop_tags: tuple[str, ...],
    dedupe: bool = True,
) -> list[tuple[str, str]]:
    """bs4 (HTML only) -> langchain RecursiveCharacterTextSplitter -> exact dedupe."""
    splitter = comp.langchain.RecursiveCharacterTextSplitter(
        chunk_size=chunk_chars, chunk_overlap=overlap_chars
    )
    output: list[tuple[str, str]] = []
    seen: set[str] = set()
    for document in load_folder(source):
        text = document.text
        if document.name.lower().endswith((".html", ".htm", ".xhtml")):
            text = bs4_clean(comp.bs4, text, drop_tags)
        for chunk in splitter.split_text(text):
            if dedupe:
                if chunk in seen:
                    continue
                seen.add(chunk)
            output.append((document.name, chunk))
    return output


def preembed_pipeline(
    source: Path, chunk_size: int, overlap: int, *, dedupe: bool = True
) -> list[tuple[str, str]]:
    result = Pipeline(chunk_size=chunk_size, overlap=overlap, dedupe=dedupe).run(
        str(source)
    )
    return [
        (meta.source_document, chunk)
        for meta, chunk in zip(result.chunk_metadata, result.chunks, strict=True)
    ]


# --- Sections ---


def bench_cleaning(
    comp: Competitors, docs: list[Document], repeats: int, warmup: int
) -> tuple[list[dict], list[str]]:
    texts = [document.text for document in docs]
    total_bytes = sum(len(text.encode()) for text in texts)
    candidates: list[tuple[str, Callable[[], list[str]]]] = [
        ("preembed.clean_text", lambda: [clean_text(t) for t in texts]),
        (
            "preembed.clean_text(preserve_structure=True)",
            lambda: [clean_text(t, preserve_structure=True) for t in texts],
        ),
        ("stdlib regex (script/style + tags)", lambda: [regex_clean(t) for t in texts]),
    ]
    notes = [
        "Cleaning runs every document (markdown, HTML, logs) through each cleaner.",
        "preembed additionally drops nav/footer/noscript/svg and elements marked "
        "as boilerplate by class, id, or role, and applies NFKC and HTML "
        "unescaping; the regex baseline only strips script/style and tags.",
    ]
    if comp.bs4:
        candidates.append(
            (
                "BeautifulSoup(html.parser).get_text",
                lambda: [bs4_clean(comp.bs4, t) for t in texts],
            )
        )
    else:
        notes.append("beautifulsoup4 not installed: skipped.")

    rows = []
    for name, fn in candidates:
        timing = measure(fn, repeats=repeats, warmup=warmup)
        output_bytes = sum(len(t.encode()) for t in timing["result"])
        rows.append(
            _row(name, timing, total_bytes, output_mb=round(output_bytes / 1e6, 3))
        )
    return rows, notes


def _chunk_stats(chunks: list[str], count_units: Callable[[str], int]) -> dict:
    words = [len(chunk.split()) for chunk in chunks] or [0]
    units = [count_units(chunk) for chunk in chunks] or [0]
    return {
        "chunks": len(chunks),
        "mean_words": round(statistics.mean(words), 1),
        "max_words": max(words),
        "mean_units": round(statistics.mean(units), 1),
        "max_units": max(units),
    }


def bench_chunking(
    comp: Competitors,
    texts: list[str],
    *,
    chunk_size: int,
    overlap: int,
    chars_per_word: float,
    repeats: int,
    warmup: int,
) -> tuple[list[dict], list[str]]:
    total_bytes = sum(len(text.encode()) for text in texts)
    chunk_chars = round(chunk_size * chars_per_word)
    overlap_chars = round(overlap * chars_per_word)

    def word_count(text: str) -> int:
        return len(text.split())

    def flatten(fn: Callable[[str], list[str]]) -> Callable[[], list[str]]:
        return lambda: [chunk for text in texts for chunk in fn(text)]

    candidates: list[tuple[str, str, Callable[[], list[str]], Callable]] = [
        (
            "preembed.chunk_text",
            f"{chunk_size} words",
            flatten(lambda t: chunk_text(t, chunk_size, overlap)),
            word_count,
        )
    ]
    notes = [
        f"Input: preembed-cleaned text (preserve_structure=True). Target {chunk_size} "
        f"words, overlap {overlap}. Character-based splitters get "
        f"{chunk_chars} chars (= {chunk_size} words x {chars_per_word:.2f} "
        "chars/word measured on this corpus).",
        "`mean_units`/`max_units` are in each chunker's own unit; compare "
        "`mean_words`/`max_words` (str.split) across rows.",
    ]

    if comp.langchain:

        def langchain_chunks() -> list[str]:
            splitter = comp.langchain.RecursiveCharacterTextSplitter(
                chunk_size=chunk_chars, chunk_overlap=overlap_chars
            )
            return [chunk for text in texts for chunk in splitter.split_text(text)]

        candidates.append(
            (
                "langchain RecursiveCharacterTextSplitter",
                f"{chunk_chars} chars",
                langchain_chunks,
                len,
            )
        )
    else:
        notes.append("langchain-text-splitters not installed: skipped.")

    if comp.semchunk:

        def semchunk_chunks() -> list[str]:
            # A fresh chunker per run so semchunk's memoization cache starts cold.
            chunker = comp.semchunk.chunkerify(word_count, chunk_size)
            return [chunk for text in texts for chunk in chunker(text, overlap=overlap)]

        candidates.append(
            (
                "semchunk (word counter)",
                f"{chunk_size} words",
                semchunk_chunks,
                word_count,
            )
        )
    else:
        notes.append("semchunk not installed: skipped.")

    if comp.chonkie:

        def chonkie_token_chunks() -> list[str]:
            chunker = comp.chonkie.TokenChunker(
                tokenizer="word", chunk_size=chunk_size, chunk_overlap=overlap
            )
            return [chunk.text for text in texts for chunk in chunker.chunk(text)]

        def chonkie_recursive_chunks() -> list[str]:
            chunker = comp.chonkie.RecursiveChunker(
                tokenizer="word", chunk_size=chunk_size
            )
            return [chunk.text for text in texts for chunk in chunker.chunk(text)]

        candidates.append(
            (
                "chonkie TokenChunker(word)",
                f"{chunk_size} words",
                chonkie_token_chunks,
                word_count,
            )
        )
        candidates.append(
            (
                "chonkie RecursiveChunker(word, no overlap)",
                f"{chunk_size} words",
                chonkie_recursive_chunks,
                word_count,
            )
        )
        notes.append(
            "chonkie TokenChunker uses fixed windows that ignore structure; "
            "RecursiveChunker is structure-aware but has no overlap option."
        )
    else:
        notes.append("chonkie not installed: skipped.")

    rows = []
    for name, unit, fn, counter in candidates:
        timing = measure(fn, repeats=repeats, warmup=warmup)
        rows.append(
            _row(
                name,
                timing,
                total_bytes,
                unit=unit,
                **_chunk_stats(timing["result"], counter),
            )
        )
    return rows, notes


def _ordinary_chonkie_tokenizer(chonkie: Any, encoding: Any) -> Any:
    """Chonkie tokenizer over tiktoken that treats special-token text as plain text."""
    base = chonkie.tokenizer.Tokenizer

    class OrdinaryTiktoken(base):  # type: ignore[misc,valid-type]
        def __repr__(self) -> str:
            return f"OrdinaryTiktoken({encoding.name})"

        def encode(self, text: str) -> list[int]:
            return encoding.encode_ordinary(text)

        def decode(self, tokens: list[int]) -> str:
            return encoding.decode(tokens)

        def tokenize(self, text: str) -> list[int]:
            return encoding.encode_ordinary(text)

        def count_tokens(self, text: str) -> int:
            return len(encoding.encode_ordinary(text))

    return OrdinaryTiktoken()


def bench_token_chunking(
    comp: Competitors,
    texts: list[str],
    *,
    chunk_size: int,
    overlap: int,
    repeats: int,
    warmup: int,
) -> tuple[list[dict], list[str]]:
    if not comp.tiktoken:
        return [], ["tiktoken not installed: token-mode chunking skipped."]
    try:
        encoding = comp.tiktoken.get_encoding("cl100k_base")
    except Exception as error:
        return [], [f"tiktoken cl100k_base unavailable ({error}): skipped."]

    total_bytes = sum(len(text.encode()) for text in texts)

    # encode_ordinary treats special-token spellings such as "<|endoftext|>" as plain
    # text, so documents containing them do not abort the run; competitors are
    # configured the same way below.
    def token_count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    candidates: list[tuple[str, Callable[[], list[str]]]] = [
        (
            "preembed.chunk_text(mode='token')",
            lambda: [
                chunk
                for text in texts
                for chunk in chunk_text(
                    text,
                    chunk_size,
                    overlap,
                    mode="token",
                    tokenizer=encoding.encode_ordinary,
                )
            ],
        )
    ]
    notes = [
        f"Token mode on the first {len(texts)} documents, cl100k_base, "
        f"{chunk_size} tokens, overlap {overlap}. preembed tokenizes each document "
        "once (tiktoken offsets) and re-tokenizes each emitted chunk once to guarantee "
        "the budget; the other libraries do not re-verify chunks."
    ]
    if comp.langchain:

        def langchain_chunks() -> list[str]:
            splitter = (
                comp.langchain.RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    encoding_name="cl100k_base",
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                    disallowed_special=(),
                )
            )
            return [chunk for text in texts for chunk in splitter.split_text(text)]

        candidates.append(("langchain Recursive (tiktoken)", langchain_chunks))
    if comp.semchunk:

        def semchunk_chunks() -> list[str]:
            chunker = comp.semchunk.chunkerify(token_count, chunk_size)
            return [chunk for text in texts for chunk in chunker(text, overlap=overlap)]

        candidates.append(("semchunk (tiktoken)", semchunk_chunks))
    if comp.chonkie:

        def chonkie_chunks() -> list[str]:
            chunker = comp.chonkie.TokenChunker(
                tokenizer=_ordinary_chonkie_tokenizer(comp.chonkie, encoding),
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )
            return [chunk.text for text in texts for chunk in chunker.chunk(text)]

        candidates.append(("chonkie TokenChunker (tiktoken)", chonkie_chunks))

    rows = []
    for name, fn in candidates:
        timing = measure(fn, repeats=repeats, warmup=warmup)
        rows.append(
            _row(
                name,
                timing,
                total_bytes,
                unit=f"{chunk_size} tokens",
                **_chunk_stats(timing["result"], token_count),
            )
        )
    return rows, notes


def bench_dedupe(
    comp: Competitors,
    chunks: list[str],
    *,
    threshold: float,
    repeats: int,
    warmup: int,
) -> tuple[list[dict], list[str]]:
    total_bytes = sum(len(chunk.encode()) for chunk in chunks)
    candidates: list[tuple[str, Callable[[], list[str]]]] = [
        (
            f"preembed.dedupe_chunks (exact+normalized+near@{threshold})",
            lambda: dedupe_chunks(chunks, near_duplicate_threshold=threshold),
        ),
        (
            "preembed.dedupe_chunks (exact only)",
            lambda: dedupe_chunks(chunks, normalized=False, near_duplicates=False),
        ),
        ("Python dict.fromkeys (exact)", lambda: python_exact_dedupe(chunks)),
        (
            "Python set (casefold + whitespace normalized)",
            lambda: python_normalized_dedupe(chunks),
        ),
    ]
    notes = [
        f"Input: {len(chunks)} preembed chunks from the whole corpus (including "
        "injected duplicate documents).",
        "Python str objects cache their hash, so after the warmup run the "
        "dict/set baselines skip hashing; their timings are a lower bound.",
    ]
    if comp.datasketch:
        candidates.append(
            (
                f"datasketch MinHashLSH (3-word shingles, 128 perm, {threshold})",
                lambda: minhash_dedupe(comp.datasketch, chunks, threshold),
            )
        )
        candidates.append(
            (
                f"datasketch MinHashLSH + exact Jaccard check ({threshold})",
                lambda: minhash_dedupe(comp.datasketch, chunks, threshold, verify=True),
            )
        )
        notes.append(
            "datasketch rows use the same normalized 3-word shingles as preembed and "
            "build signatures with MinHash.bulk. The first accepts every LSH "
            "candidate (approximate); the second keeps a chunk unless a candidate "
            "reaches the threshold in exact Jaccard, which is what preembed "
            "computes. Neither datasketch row removes exact or normalized copies "
            "separately; they fall out of the Jaccard check."
        )
    else:
        notes.append("datasketch not installed: MinHash baseline skipped.")

    rows = []
    for name, fn in candidates:
        timing = measure(fn, repeats=repeats, warmup=warmup)
        kept = timing["result"]
        rows.append(
            _row(
                name,
                timing,
                total_bytes,
                input_chunks=len(chunks),
                kept=len(kept),
                removed=len(chunks) - len(kept),
            )
        )
    return rows, notes


def bench_end_to_end(
    comp: Competitors,
    source: Path,
    total_bytes: int,
    num_docs: int,
    *,
    chunk_size: int,
    overlap: int,
    chars_per_word: float,
    repeats: int,
    warmup: int,
) -> tuple[list[dict], list[str], dict[str, list[tuple[str, str]]]]:
    chunk_chars = round(chunk_size * chars_per_word)
    overlap_chars = round(overlap * chars_per_word)
    candidates: list[tuple[str, Callable[[], list[tuple[str, str]]]]] = [
        (
            "preembed Pipeline.run (clean+chunk+dedupe+score)",
            lambda: preembed_pipeline(source, chunk_size, overlap),
        )
    ]
    notes = [
        "All rows read files from disk. preembed also scores every chunk; the "
        "baselines do not score.",
    ]
    if comp.bs4 and comp.langchain:
        candidates.append(
            (
                "bs4 + langchain + exact dedupe",
                lambda: baseline_pipeline(
                    comp,
                    source,
                    chunk_chars=chunk_chars,
                    overlap_chars=overlap_chars,
                    drop_tags=("script", "style"),
                ),
            )
        )
        candidates.append(
            (
                "bs4 (also drops nav/footer) + langchain + exact dedupe",
                lambda: baseline_pipeline(
                    comp,
                    source,
                    chunk_chars=chunk_chars,
                    overlap_chars=overlap_chars,
                    drop_tags=("script", "style", "noscript", "nav", "footer"),
                ),
            )
        )
    else:
        notes.append("bs4/langchain not installed: baseline pipelines skipped.")

    rows = []
    outputs: dict[str, list[tuple[str, str]]] = {}
    for name, fn in candidates:
        timing = measure(fn, repeats=repeats, warmup=warmup)
        outputs[name] = timing["result"]
        median = timing["median_s"]
        rows.append(
            _row(
                name,
                timing,
                total_bytes,
                docs_per_s=round(num_docs / median, 1) if median else None,
                output_chunks=len(timing["result"]),
            )
        )
    return rows, notes, outputs


def quality_metrics(
    outputs: dict[str, list[tuple[str, str]]],
    before_dedupe: dict[str, list[tuple[str, str]]],
    manifest: list[dict],
) -> tuple[list[dict], list[str]]:
    kind_of = {entry["name"]: entry.get("duplicate_kind") for entry in manifest}
    injected = Counter(kind for kind in kind_of.values() if kind)
    rows = []
    for name, chunks in outputs.items():
        total = len(chunks) or 1
        leakage = {
            category: sum(marker in chunk for _, chunk in chunks) / total
            for category, marker in BOILERPLATE_MARKERS.items()
        }
        any_leak = sum(
            any(marker in chunk for marker in BOILERPLATE_MARKERS.values())
            for _, chunk in chunks
        )
        before = Counter(
            kind_of.get(source) or "original" for source, _ in before_dedupe[name]
        )
        after = Counter(kind_of.get(source) or "original" for source, _ in chunks)
        row: dict[str, Any] = {
            "name": name,
            "output_chunks": len(chunks),
            "leak_any": round(any_leak / total, 4),
            **{f"leak_{key}": round(value, 4) for key, value in leakage.items()},
            "original_chunks_removed": before["original"] - after["original"],
        }
        for kind in DUPLICATE_KINDS:
            produced = before[kind]
            row[f"dup_{kind}_chunks_before"] = produced
            row[f"dup_{kind}_removed_pct"] = (
                round(100 * (produced - after[kind]) / produced, 1)
                if produced
                else None
            )
        rows.append(row)
    notes = [
        f"Injected duplicate documents: {dict(injected)}. 'removed %' is the share of "
        "chunks produced from injected duplicate documents that the pipeline "
        "dropped. 'original chunks removed' counts chunks dropped from original "
        "documents (repeated log lines, shared titles, etc.).",
        "Kinds whose text is unchanged apart from whitespace: "
        + ", ".join(kind for kind, differs in DUPLICATE_KINDS.items() if not differs)
        + ". Kinds whose chunk text differs from the source: "
        + ", ".join(kind for kind, differs in DUPLICATE_KINDS.items() if differs)
        + " (near = 1% of words substituted; sentence_edit inserts or deletes "
        "sentences in prose; reorder shuffles HTML sections, markdown blocks or log lines). A Jaccard threshold of 0.9 is "
        "expected to miss many of the harder kinds; whether they should be "
        "removed at all depends on the corpus.",
        "Leakage is the share of output chunks containing a marker string planted "
        "only inside that boilerplate region (lower is better). cookie_banner uses "
        "class/id names that contain a token from preembed's boilerplate list; "
        "cookie_banner_heldout uses real-world names that do not (cc-window, "
        "onetrust-banner-sdk, CybotCookiebotDialog, qc-cmp2-container, "
        "truste_overlay).",
    ]
    return rows, notes


# --- Environment & reporting ---


def _cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def environment_info() -> dict[str, Any]:
    versions = {}
    for library in LIBRARIES:
        try:
            versions[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            versions[library] = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "versions": versions,
    }


_COLUMNS = {
    "cleaning": ("name", "median_s", "mb_per_s", "output_mb"),
    "chunking": (
        "name",
        "unit",
        "median_s",
        "mb_per_s",
        "chunks",
        "mean_words",
        "max_words",
    ),
    "token_chunking": (
        "name",
        "unit",
        "median_s",
        "mb_per_s",
        "chunks",
        "mean_units",
        "max_units",
    ),
    "dedupe": ("name", "median_s", "mb_per_s", "input_chunks", "kept", "removed"),
    "end_to_end": ("name", "median_s", "mb_per_s", "docs_per_s", "output_chunks"),
    "quality": (
        "name",
        "output_chunks",
        *(f"dup_{kind}_removed_pct" for kind in DUPLICATE_KINDS),
        "original_chunks_removed",
        "leak_any",
        "leak_nav",
        "leak_footer",
        "leak_script",
        "leak_style",
        "leak_cookie_banner",
        "leak_cookie_banner_heldout",
    ),
}

_TITLES = {
    "cleaning": "Cleaning",
    "chunking": "Chunking (word units)",
    "token_chunking": "Chunking (token units)",
    "dedupe": "Dedupe",
    "end_to_end": "End-to-end",
    "quality": "Quality (synthetic ground truth)",
}


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    corpus = report["corpus"]
    config = report["config"]
    versions = ", ".join(
        f"{name} {version}" for name, version in env["versions"].items() if version
    )
    lines = [
        "# preembed benchmark",
        "",
        f"- Machine: {env['cpu']} ({env['cpu_count']} logical CPUs), {env['platform']}",
        f"- Python: {env['implementation']} {env['python']}",
        f"- Libraries: {versions}",
        f"- Corpus: {corpus['description']}: {corpus['documents']} documents, "
        f"{corpus['megabytes']} MB",
        f"- Timing: median of {config['repeats']} runs after {config['warmup']} "
        "warmup run(s), single process, time.perf_counter",
    ]
    for section, title in _TITLES.items():
        data = report["sections"].get(section)
        if not data or not data["rows"]:
            for note in (data or {}).get("notes", []):
                lines.extend(["", f"_{title}: {note}_"])
            continue
        columns = _COLUMNS[section]
        lines.extend(["", f"## {title}", ""])
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "|".join("---" for _ in columns) + "|")
        for row in data["rows"]:
            cells = [
                "" if row.get(column) is None else str(row.get(column))
                for column in columns
            ]
            lines.append("| " + " | ".join(cells) + " |")
        if data["notes"]:
            lines.append("")
            lines.extend(f"- {note}" for note in data["notes"])
    return "\n".join(lines) + "\n"


def _prepare_source(args: argparse.Namespace) -> tuple[Path, str, list[dict] | None]:
    if args.source:
        source = args.source.resolve()
        if not source.exists():
            raise SystemExit(f"--source does not exist: {source}")
        return source, f"user folder {source}", None

    corpus_dir = args.corpus_dir or (
        BENCH_DIR
        / ".corpus"
        / f"docs{args.docs}_seed{args.seed}_dup{args.duplicate_rate}"
        f"{'_unicode' if args.unicode else ''}"
    )
    # Generate first so invalid arguments fail before anything on disk is touched.
    try:
        documents = generate_corpus(
            args.docs,
            seed=args.seed,
            duplicate_rate=args.duplicate_rate,
            unicode=args.unicode,
        )
    except ValueError as error:
        raise SystemExit(f"invalid corpus settings: {error}") from error
    if corpus_dir.exists():
        # Only ever replace a corpus this tool generated (it carries the manifest).
        if any(corpus_dir.iterdir()) and not (corpus_dir / MANIFEST_NAME).is_file():
            raise SystemExit(
                f"refusing to overwrite {corpus_dir}: it is not a generated benchmark "
                "corpus. Pick an empty or new --corpus-dir, or use --source to "
                "benchmark existing documents."
            )
        shutil.rmtree(corpus_dir)
    write_corpus(documents, corpus_dir)
    manifest = json.loads((corpus_dir / MANIFEST_NAME).read_text())
    description = (
        f"synthetic (seed={args.seed}, duplicate_rate={args.duplicate_rate}"
        f"{', unicode' if args.unicode else ''})"
    )
    return corpus_dir, description, manifest


def run(args: argparse.Namespace) -> dict[str, Any]:
    comp = Competitors(enabled=not args.skip_competitors)
    source, description, manifest = _prepare_source(args)
    docs = load_folder(source)
    if not docs:
        raise SystemExit(f"no supported text files found in {source}")
    total_bytes = sum(len(document.text.encode()) for document in docs)
    timing = {"repeats": args.repeats, "warmup": args.warmup}

    cleaned = [clean_text(document.text, preserve_structure=True) for document in docs]
    total_words = sum(len(text.split()) for text in cleaned)
    total_chars = sum(len(text) for text in cleaned)
    chars_per_word = total_chars / total_words if total_words else 6.0

    sections: dict[str, dict[str, Any]] = {}

    def record(name: str, rows: list[dict], notes: list[str]) -> None:
        sections[name] = {"rows": rows, "notes": notes}
        print(f"[done] {_TITLES[name]}", file=sys.stderr)

    record("cleaning", *bench_cleaning(comp, docs, **timing))
    chunk_args = {"chunk_size": args.chunk_size, "overlap": args.overlap}
    record(
        "chunking",
        *bench_chunking(
            comp, cleaned, chars_per_word=chars_per_word, **chunk_args, **timing
        ),
    )
    record(
        "token_chunking",
        *bench_token_chunking(comp, cleaned[: args.token_docs], **chunk_args, **timing),
    )
    all_chunks = [
        chunk
        for text in cleaned
        for chunk in chunk_text(text, args.chunk_size, args.overlap)
    ]
    record(
        "dedupe",
        *bench_dedupe(comp, all_chunks, threshold=args.near_threshold, **timing),
    )
    e2e_rows, e2e_notes, outputs = bench_end_to_end(
        comp,
        source,
        total_bytes,
        len(docs),
        chars_per_word=chars_per_word,
        **chunk_args,
        **timing,
    )
    record("end_to_end", e2e_rows, e2e_notes)

    if manifest is not None:
        before = {}
        for name in outputs:
            if name.startswith("preembed"):
                before[name] = preembed_pipeline(
                    source, args.chunk_size, args.overlap, dedupe=False
                )
            else:
                drop_tags = (
                    ("script", "style", "noscript", "nav", "footer")
                    if "nav/footer" in name
                    else ("script", "style")
                )
                before[name] = baseline_pipeline(
                    comp,
                    source,
                    chunk_chars=round(args.chunk_size * chars_per_word),
                    overlap_chars=round(args.overlap * chars_per_word),
                    drop_tags=drop_tags,
                    dedupe=False,
                )
        record("quality", *quality_metrics(outputs, before, manifest))
    else:
        sections["quality"] = {
            "rows": [],
            "notes": ["no ground truth for --source folders: quality skipped."],
        }

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "config": {
            **timing,
            **chunk_args,
            "near_threshold": args.near_threshold,
            "token_docs": args.token_docs,
            "unicode": args.unicode,
            "skip_competitors": args.skip_competitors,
        },
        "corpus": {
            "description": description,
            "source": str(source),
            "documents": len(docs),
            "megabytes": round(total_bytes / 1e6, 2),
            "words_after_cleaning": total_words,
            "chars_per_word": round(chars_per_word, 3),
        },
        "sections": sections,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark preembed against common Python alternatives."
    )
    parser.add_argument("--docs", type=int, default=500, help="synthetic documents")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--duplicate-rate", type=float, default=DEFAULT_DUPLICATE_RATE)
    parser.add_argument(
        "--unicode",
        action="store_true",
        help="mix accented, CJK and emoji words into the synthetic documents",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="benchmark a file or folder instead of the synthetic corpus",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        help="where to write the synthetic corpus (default: benchmarks/.corpus/...)",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=256, help="words")
    parser.add_argument("--overlap", type=int, default=32, help="words")
    parser.add_argument("--near-threshold", type=float, default=0.9)
    parser.add_argument(
        "--token-docs",
        type=int,
        default=100,
        help="documents used for the (slower) token-mode chunking comparison",
    )
    parser.add_argument(
        "--skip-competitors",
        action="store_true",
        help="benchmark preembed and stdlib baselines only",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=BENCH_DIR / "results",
        help="directory for the JSON results file",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats < 1 or args.warmup < 0:
        raise SystemExit("--repeats must be >= 1 and --warmup >= 0")
    report = run(args)
    print(render_markdown(report))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    path = args.results_dir / f"{stamp}.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"results written to {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
