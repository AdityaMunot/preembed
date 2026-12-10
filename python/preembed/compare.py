"""Before/after retrieval comparison with a dependency-free BM25 retriever.

Used by ``preembed compare`` and ``benchmarks/real_docs.py``. Retrieval is lexical
(BM25) only: no embedder, vector store, or network access is involved.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .pipeline import (
    _DOCUMENT_ERRORS,
    Pipeline,
    _failed_warning,
    _load_documents,
    _logger,
)
from .readers import DEFAULT_READERS, Reader
from .text import _token_count
from .types import DocumentError, Tokenizer

# (source document, chunk text)
SourcedChunk = tuple[str, str]

_WORD = re.compile(r"\w+")
# Results whose 5-word shingle Jaccard similarity reaches this are redundant.
REDUNDANT_JACCARD = 0.8


@dataclass(slots=True)
class Query:
    """A retrieval query and, optionally, what counts as a relevant result.

    A retrieved chunk is relevant when any ``relevant`` entry is its source path
    (relative to the corpus folder, as in ``Chunk.source_document``, or a trailing
    part of it such as ``"agents.md"`` for ``"v2/agents.md"``) or occurs in its
    text, ignoring case and whitespace differences.
    ``relevant=None`` makes the query redundancy-only.
    """

    text: str
    relevant: list[str] | None = None


@dataclass(slots=True)
class RetrievalMetrics:
    """Top-k BM25 retrieval quality of one set of chunks."""

    chunks: int
    # Share of labeled queries with a relevant chunk in the top k; None if unlabeled.
    hit_at_k: float | None
    # Mean reciprocal rank of the first relevant chunk within the top k (0 if none).
    mrr: float | None
    # Average number of top-k results that duplicate an earlier result.
    redundant_per_query: float
    # Redundant results as a share of all returned results.
    redundant_share: float
    # Average number of distinct source documents in the top k.
    unique_sources_per_query: float


class BM25:
    """Okapi BM25 over chunk texts, tokenized as lowercase ``\\w+`` words."""

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            counts = Counter(_WORD.findall(text.lower()))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.lengths = lengths
        self.avg = (sum(lengths) / len(lengths) if lengths else 0.0) or 1.0
        self.n, self.k1, self.b = len(texts), k1, b

    def top(self, query: str, k: int) -> list[int]:
        """Indices of the ``k`` best-scoring texts; ties go to the lower index."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(_WORD.findall(query.lower())):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def shingles(text: str, n: int = 5) -> set[str]:
    """Lowercase ``n``-word shingles of ``text``."""
    words = text.lower().split()
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def redundant_flags(texts: Sequence[str]) -> list[bool]:
    """For each ranked result, whether it near-duplicates an earlier one."""
    seen: list[set[str]] = []
    flags = []
    for text in texts:
        sh = shingles(text)
        flags.append(
            any(
                len(sh & other) / len(sh | other) >= REDUNDANT_JACCARD for other in seen
            )
        )
        seen.append(sh)
    return flags


def reciprocal_rank(relevant: Sequence[bool]) -> float:
    """``1 / rank`` of the first relevant result, or 0.0 when none is relevant."""
    for rank, hit in enumerate(relevant, start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def is_relevant(query: Query, source: str, text: str) -> bool:
    """Whether a retrieved chunk matches one of the query's ``relevant`` entries."""
    if not query.relevant:
        return False
    flat = _normalize(text)
    return any(
        entry == source or source.endswith("/" + entry) or _normalize(entry) in flat
        for entry in query.relevant
    )


def evaluate(
    chunks: Sequence[SourcedChunk],
    queries: Sequence[Query],
    k: int = 5,
    relevant: Callable[[Query, str, str], bool] = is_relevant,
) -> RetrievalMetrics:
    """Retrieve the top ``k`` chunks per query with BM25 and score the results."""
    _validate_k(k)
    index = BM25([text for _, text in chunks])
    hits = labeled = redundant = returned = sources = 0
    rr = 0.0
    for query in queries:
        top = [chunks[i] for i in index.top(query.text, k)]
        returned += len(top)
        redundant += sum(redundant_flags([text for _, text in top]))
        sources += len({source for source, _ in top})
        if query.relevant:
            labeled += 1
            matches = [relevant(query, source, text) for source, text in top]
            hits += any(matches)
            rr += reciprocal_rank(matches)
    n = max(1, len(queries))
    return RetrievalMetrics(
        chunks=len(chunks),
        hit_at_k=hits / labeled if labeled else None,
        mrr=rr / labeled if labeled else None,
        redundant_per_query=redundant / n,
        redundant_share=redundant / max(1, returned),
        unique_sources_per_query=sources / n,
    )


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if k <= 0:
        raise ValueError("k must be greater than 0.")


def load_queries(path: str | Path) -> list[Query]:
    """Read JSONL lines ``{"query": str, "relevant": [str, ...]}``; relevant is optional."""
    queries = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{where}: expected a JSON object")
            text = record.get("query")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'{where}: "query" must be a non-empty string')
            relevant = record.get("relevant")
            if isinstance(relevant, str):
                relevant = [relevant]
            if relevant is not None and not (
                isinstance(relevant, list)
                and all(isinstance(r, str) and r.strip() for r in relevant)
            ):
                raise ValueError(
                    f'{where}: "relevant" must be a string or a list of non-empty strings'
                )
            queries.append(Query(text, relevant or None))
    if not queries:
        raise ValueError(f"no queries in {path}")
    return queries


def baseline_chunks(
    source: str,
    chunk_size: int,
    overlap: int,
    tokenizer: Tokenizer | None = None,
    errors: list[DocumentError] | None = None,
    readers: Mapping[str, Reader] | None = None,
) -> list[SourcedChunk]:
    """Naive fixed-size windows over each raw document: no cleaning or dedupe.

    Windows hold ``chunk_size`` whitespace words with ``overlap`` words shared
    between neighbors. With a tokenizer, each window is the most words whose
    joined text fits in ``chunk_size`` tokens; a word longer than that is split.
    Files are read with ``readers`` (default: the built-in readers), as the
    pipeline reads them. A document that fails raises, or is skipped and
    appended to ``errors``.
    """
    readers = DEFAULT_READERS if readers is None else readers
    documents, _ = _load_documents(source, readers)
    chunks: list[SourcedChunk] = []
    for document in documents:
        try:
            text = document.read(readers)[0]
        except Exception as exc:
            # Readers may be user code, so any failure is confined to its document.
            if errors is None:
                raise
            _skip_baseline_document(document.name, exc, errors)
            continue
        try:
            windows = _windows(text, chunk_size, overlap, tokenizer)
        except _DOCUMENT_ERRORS as exc:
            if errors is None:
                raise
            _skip_baseline_document(document.name, exc, errors)
            continue
        chunks.extend((document.name, window) for window in windows)
    return chunks


def _skip_baseline_document(
    name: str, exc: Exception, errors: list[DocumentError]
) -> None:
    errors.append(DocumentError(name, type(exc).__name__, str(exc)))
    # Same event as Pipeline's skipped documents, tagged with the side.
    _logger.info(
        "baseline skipped document %s: %s: %s",
        name,
        type(exc).__name__,
        exc,
        extra={
            "event": "document_error",
            "side": "baseline",
            "document": name,
            "error_type": type(exc).__name__,
            "error": str(exc),
        },
    )


def _windows(
    text: str, chunk_size: int, overlap: int, tokenizer: Tokenizer | None
) -> list[str]:
    def count(piece: str) -> int:
        return _token_count(piece, tokenizer) if tokenizer else len(piece.split())

    words = text.split()
    if tokenizer:
        words = [
            part for word in words for part in _split_word(word, chunk_size, count)
        ]
    # Per-word costs only estimate a window; the joined text is measured below.
    costs = [count(w) if tokenizer else 1 for w in words]
    windows = []
    start = 0
    while start < len(words):
        end, used = start, 0
        while end < len(words) and (end == start or used + costs[end] <= chunk_size):
            used += costs[end]
            end += 1
        while (
            tokenizer
            and end - start > 1
            and count(" ".join(words[start:end])) > chunk_size
        ):
            end -= 1
        windows.append(" ".join(words[start:end]))
        if end == len(words):
            break
        # Step back so about `overlap` units repeat, always moving forward.
        back, shared = end, 0
        while back - 1 > start and shared + costs[back - 1] <= overlap:
            back -= 1
            shared += costs[back]
        start = back
    return windows


def _split_word(word: str, chunk_size: int, count: Callable[[str], int]) -> list[str]:
    """Split ``word`` into the longest prefixes that fit in ``chunk_size`` tokens."""
    parts = []
    while count(word) > chunk_size:
        low, high = 1, len(word) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if count(word[:middle]) <= chunk_size:
                low = middle
            else:
                high = middle - 1
        # Same rule as the pipeline: a character is never split below its own tokens.
        if count(word[:low]) > chunk_size:
            raise ValueError(
                f"chunk_size={chunk_size} is smaller than the token count of a single "
                f"character ({word[:low]!r}); increase chunk_size."
            )
        parts.append(word[:low])
        word = word[low:]
    parts.append(word)
    return parts


@dataclass(slots=True)
class Comparison:
    """Retrieval metrics for both chunk sets, plus run diagnostics."""

    baseline: RetrievalMetrics
    preembed: RetrievalMetrics
    # Pipeline warnings (e.g. keep_policy_unreliable) and baseline skip summaries.
    warnings: list[str]
    # Documents skipped by the baseline loader and by the pipeline, per side.
    baseline_errors: list[DocumentError]
    preembed_errors: list[DocumentError]


def compare(
    source: str,
    queries: Sequence[Query],
    pipeline: Pipeline,
    k: int = 5,
) -> Comparison:
    """Metrics for naive baseline chunks and for ``pipeline``'s chunks of ``source``.

    With ``pipeline.on_error`` other than ``"raise"``, unreadable documents are
    skipped on both sides and reported instead of aborting.
    """
    _validate_k(k)
    pipeline._validate_config()
    baseline_errors: list[DocumentError] = []
    base = baseline_chunks(
        source,
        pipeline.chunk_size,
        pipeline.overlap,
        pipeline.tokenizer,
        errors=None if pipeline.on_error == "raise" else baseline_errors,
        readers=pipeline._readers(),
    )
    result = pipeline.run(source)
    ours = [
        (meta.source_document, text)
        for meta, text in zip(result.chunk_metadata, result.chunks, strict=True)
    ]
    warnings = list(result.warnings)
    if baseline_errors:
        warnings.append(f"baseline {_failed_warning(baseline_errors)}")
    return Comparison(
        baseline=evaluate(base, queries, k),
        preembed=evaluate(ours, queries, k),
        warnings=warnings,
        baseline_errors=baseline_errors,
        preembed_errors=list(result.errors),
    )
