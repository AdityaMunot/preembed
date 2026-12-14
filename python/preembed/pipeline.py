"""Pipeline orchestration for preembed."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import inspect
import logging
import math
import os
import re
import threading
import time
import warnings
from array import array
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import (
    AsyncIterator,
    Callable,
    Generator,
    Hashable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, fields
from functools import partial
from pathlib import Path, PurePath
from typing import Any, Protocol, cast

from . import preembed_core as _core
from ._config import VERSION_KEY, load_function, read_config, write_config
from .web import HTML_EXTRACTORS, HTML_SUFFIXES, main_content_reader
from .frontmatter import (
    HEAD_CHARS,
    MAX_HEADER_CHARS,
    frontmatter_is_open,
    frontmatter_time,
    split_frontmatter,
)
from .readers import (
    DEFAULT_READERS,
    RECORD_READERS,
    Reader,
    _escape_fence,
    read_text,
)
from .text import (
    PreembedError,
    _active_registrations,
    _native_call,
    _native_text_call,
    _score,
    _token_count,
    _validate_chunk_size_limit,
    _validate_threshold,
    chunk_spans,
    clean_text,
)
from .types import (
    Chunk,
    ChunkMetadata,
    DocumentError,
    DocumentInfo,
    DuplicateInfo,
    PipelineMetrics,
    PipelineResult,
    PipelineStats,
    ScoreConfig,
    Tokenizer,
)


class EtaProgressCallback(Protocol):
    """Progress callback that also takes elapsed seconds and estimated seconds left."""

    def __call__(
        self,
        stage: str,
        current: int,
        total: int,
        /,
        *,
        elapsed: float,
        remaining: float | None,
    ) -> None: ...


# (stage, current, total). Callbacks that can also be called with keyword arguments
# `elapsed` and `remaining` (or **kwargs) get seconds since the run started and an
# estimate of the seconds left (None while unknown).
ProgressCallback = Callable[[str, int, int], None] | EtaProgressCallback
# "first", "newest", "oldest", or a function DocumentInfo -> sort key (highest wins).
KeepPolicy = str | Callable[[DocumentInfo], Any]
KEEP_POLICIES = ("first", "newest", "oldest")
ON_ERROR_MODES = ("raise", "skip", "collect")
# Failures confined to one document: reading it, or cleaning and chunking it.
_DOCUMENT_ERRORS = (OSError, PreembedError, ValueError)
_FAILED_NAME_EXAMPLES = 3
FRONTMATTER_MODES = ("text", "strip", "keep")
# Frontmatter values kept as text by frontmatter="text": they describe the page.
_FRONTMATTER_TEXT_KEYS = ("title", "description", "summary")
CHUNK_MODES = ("word", "semantic")
# DocumentInfo -> key; documents sharing a non-None key are versions of one document.
GroupFunction = Callable[[DocumentInfo], Hashable | None]

_MAX_FOLDER_DEPTH = 8
# Chunks passed per native DedupeIndex.add call in run(), keeping FFI buffers small.
_DEDUPE_BATCH = 512
# With max_workers, consecutive documents are processed as one job up to this many
# bytes or documents.
_GROUP_BYTES = 64 * 1024
_GROUP_DOCUMENTS = 8
_SKIPPED_SUFFIX_EXAMPLES = 5
# Files written within this many seconds of each other were likely checked out or
# copied together, so their modification times say nothing about real edits.
_MEANINGFUL_MTIME_SPAN = 60.0

# Silent unless the application configures logging (the CLI does with --verbose).
_logger = logging.getLogger("preembed")
_logger.addHandler(logging.NullHandler())


@dataclass(slots=True)
class Pipeline:
    """Configure and run the document preparation pipeline."""

    clean: bool = True
    chunk_size: int = 512
    overlap: int = 64
    dedupe: bool = True
    score: bool = True
    # When set, chunk_size/overlap are measured in this tokenizer's tokens and
    # Chunk.tokens reports real token counts; otherwise both use whitespace words.
    tokenizer: Tokenizer | None = None
    # Which copy dedupe keeps when chunks from different documents duplicate each
    # other: "first" (input order), "newest" / "oldest" (file modification time),
    # or a function DocumentInfo -> sort key where the highest key wins. Ties keep
    # input order.
    keep: KeepPolicy = "first"
    # Optional: documents with the same group key are versions of one document
    # (e.g. one page across release folders). Only the version `keep` prefers is
    # processed; the others are skipped whole and listed in result.superseded.
    group: GroupFunction | None = None
    # What a failing document (unreadable file, native core error) does: "raise"
    # aborts the run, "skip" drops it with a warning, "collect" also records it in
    # result.errors.
    on_error: str = "raise"
    # Tunes the built-in chunk scorer; None keeps the default scores.
    score_config: ScoreConfig | None = None
    # A leading YAML (---) or TOML (+++) frontmatter block: "text" replaces it with its
    # title, description, and summary as plain paragraphs (they help retrieval);
    # "strip" removes it; "keep" leaves it as is. Parsed values reach keep/group
    # functions as DocumentInfo.frontmatter in every mode.
    frontmatter: str = "text"
    # "word" packs words (or tokens, with a tokenizer) up to chunk_size; "semantic"
    # splits paragraphs, then sentences, then words only as needed (word budget only).
    chunk_mode: str = "word"
    # Extra or replacement file readers by suffix (".ext" -> function Path -> str),
    # merged over the defaults. Folder runs skip files whose suffix has no reader.
    readers: Mapping[str, Reader] | None = None
    # Threads that read, clean, and chunk documents concurrently; None or 1 processes
    # them one at a time. Output, warnings, errors, logs, and progress calls (made from
    # the calling thread, in document order) are the same either way. With more than
    # one, readers and the tokenizer must be thread-safe, and the per-document stage
    # times in metrics (load, clean, chunk) are summed across threads, so they can
    # exceed the wall-clock time.
    max_workers: int | None = None
    # Experimental. With dedupe on, exact and normalized copies are always removed;
    # near_duplicates also removes chunks whose word-shingle Jaccard similarity to a
    # kept chunk is at least near_duplicate_threshold (in (0, 1]). Turning it off
    # keeps no shingles, so the dedupe index uses far less memory.
    near_duplicate_threshold: float = 0.9
    near_duplicates: bool = True
    # Experimental. "trafilatura" or "resiliparse" keeps only the main content of
    # .html/.htm/.xhtml files (optional extras of the same names) before cleaning; None
    # cleans the whole page. Raw text passed to run() is not affected.
    html_extractor: str | None = None

    def to_config(self, *, strict: bool = True) -> dict[str, Any]:
        """Return the settings as a plain dict that from_config() accepts.

        Includes a ``preembed_version`` key. Fields holding functions or objects
        (a tokenizer, keep/group functions, readers) cannot be saved: they raise
        ValueError naming the field, or with ``strict=False`` are left out and
        listed in a UserWarning. Rules and scorers from the process-wide
        ``register_cleaner``, ``register_score_rule`` and ``register_scorer`` are not
        saved either, so the same applies while any that affect this pipeline exist.
        """
        from . import __version__

        self._validate_config()
        config: dict[str, Any] = {VERSION_KEY: __version__}
        omitted: list[str] = []
        for setting in fields(self):
            value = getattr(self, setting.name)
            if isinstance(value, ScoreConfig):
                value = {
                    key: list(item) if isinstance(item, tuple) else item
                    for key, item in asdict(value).items()
                }
            elif value is not None and not isinstance(value, (bool, int, float, str)):
                if strict:
                    raise ValueError(
                        f"Pipeline.{setting.name} ({type(value).__name__}) cannot be "
                        "saved in a config; pass strict=False to leave it out"
                    )
                omitted.append(setting.name)
                continue
            config[setting.name] = value
        registered = _active_registrations(clean=self.clean, score=self.score)
        if registered:
            if strict:
                raise ValueError(
                    f"rules or scorers from {', '.join(registered)} are process-wide "
                    "and cannot be saved in a config; pass strict=False to leave "
                    "them out"
                )
            omitted.extend(registered)
        if omitted:
            warnings.warn(
                "pipeline config leaves out fields that cannot be saved: "
                + ", ".join(omitted),
                UserWarning,
                stacklevel=2,
            )
        return config

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | str | Path) -> Pipeline:
        """Build a pipeline from a to_config() dict or a .json/.yaml/.toml file.

        Unknown keys raise ValueError; a different ``preembed_version`` only warns.
        ``keep`` and ``group`` also accept "FILE.py:FUNCTION" or "MODULE:FUNCTION",
        which imports and runs that code, so only load configs you trust.
        """
        from . import __version__

        if isinstance(config, (str, Path)):
            data = read_config(Path(config))
        elif isinstance(config, Mapping):
            data = dict(config)
        else:
            raise TypeError("from_config() expects a mapping or a config file path")
        version = data.pop(VERSION_KEY, None)
        if version is not None and version != __version__:
            warnings.warn(
                f"pipeline config was saved by preembed {version}; running "
                f"{__version__}, so output may differ",
                UserWarning,
                stacklevel=2,
            )
        _reject_unknown(data, cls, "pipeline config")
        score_config = data.get("score_config")
        if isinstance(score_config, Mapping):
            _reject_unknown(score_config, ScoreConfig, "score_config")
            data["score_config"] = ScoreConfig(**score_config)
        keep = data.get("keep")
        if isinstance(keep, str) and keep not in KEEP_POLICIES and ":" in keep:
            data["keep"] = load_function(keep, "keep", f"{', '.join(KEEP_POLICIES)}, ")
        if isinstance(data.get("group"), str):
            data["group"] = load_function(data["group"], "group")
        pipeline = cls(**data)
        pipeline._validate_config()
        return pipeline

    def save_config(self, path: str | Path, *, strict: bool = True) -> None:
        """Write to_config() to a .json or .yaml file (YAML needs PyYAML)."""
        write_config(Path(path), self.to_config(strict=strict))

    def run(
        self,
        source: str,
        *,
        progress: ProgressCallback | None = None,
    ) -> PipelineResult:
        """Run the pipeline on raw text, a file path, or a folder path."""
        if not isinstance(source, str):
            raise TypeError("Pipeline.run() expects raw text or a path string.")
        self._validate_config()
        readers = self._content_readers()

        report = _Progress(progress)
        metrics = PipelineMetrics()
        started = run_started = time.perf_counter()
        documents, skipped = _load_documents(source, readers)
        warnings: list[str] = _skipped_warnings(skipped)
        with_meta = self._needs_frontmatter()
        ranks, superseded, selected = self._apply_keep(
            len(documents),
            lambda: [document.info(readers, with_meta) for document in documents],
            warnings,
        )
        metrics.input_documents = len(documents)
        documents = [documents[i] for i in selected]
        report.total = len(documents)
        metrics.load_seconds = time.perf_counter() - started
        if ranks is not None:
            ranks = [ranks[i] for i in selected]
        all_chunks: list[str] = []
        all_metadata: list[ChunkMetadata] = []
        # Each chunk's document, only needed to order chunks by keep rank.
        chunk_document: list[int] = []
        failures: list[DocumentError] = []

        sized = self._parallel(len(documents))
        jobs = [
            (doc.name, partial(doc.read, readers), doc.size() if sized else 0)
            for doc in documents
        ]
        with contextlib.closing(self._process_all(jobs)) as outcomes:
            for doc_index, (name, outcome) in enumerate(outcomes):
                chunks, metadata = self._record(name, outcome, metrics, failures)
                report("clean", doc_index + 1, len(documents), doc_index + 1)
                all_chunks.extend(chunks)
                all_metadata.extend(metadata)
                if ranks is not None:
                    chunk_document.extend([doc_index] * len(chunks))

        produced_count = len(all_chunks)
        duplicate_ratio = 0.0
        duplicates: list[DuplicateInfo] = []
        if self.dedupe:
            report("dedupe", 0, 1, len(documents))
            started = time.perf_counter()
            # Dedupe keeps the earliest copy, so with a keep policy feed preferred
            # documents first and restore input order afterwards.
            order: Sequence[int]
            if ranks is None:
                order = range(len(all_chunks))
            else:
                document_ranks = ranks
                order = sorted(
                    range(len(all_chunks)),
                    key=lambda i: document_ranks[chunk_document[i]],
                )
            chunk_document = []
            # Feed the native index in small batches so neither Python nor Rust holds a
            # second full copy of the corpus or the full match list at once.
            dedupe_index = self._dedupe_index()
            # Input position of each retained chunk, indexed by its retained id.
            retained: list[int] = []
            for start in range(0, len(order), _DEDUPE_BATCH):
                batch_positions = order[start : start + _DEDUPE_BATCH]
                batch_chunks = (
                    all_chunks[start : start + _DEDUPE_BATCH]
                    if ranks is None
                    else [all_chunks[i] for i in batch_positions]
                )
                matches = _native_call(
                    dedupe_index.add, batch_chunks, context="dedupe_chunks"
                )
                for position, match in zip(batch_positions, matches):
                    if match is None:
                        retained.append(position)
                        continue
                    kept_id, kind, similarity = match
                    duplicates.append(
                        DuplicateInfo(
                            kind=kind,
                            similarity=similarity,
                            removed=all_metadata[position],
                            kept=all_metadata[retained[kept_id]],
                        )
                    )
            # Free the native index before scoring; it can outweigh the chunks.
            del dedupe_index
            if order:
                del batch_positions, batch_chunks, matches
            if all_chunks:
                duplicate_ratio = len(duplicates) / len(all_chunks)
            # Input order: retained ids follow `order`, which only a keep policy changes.
            kept = retained if ranks is None else sorted(retained)
            if duplicates:
                all_metadata = [all_metadata[i] for i in kept]
                all_chunks = [all_chunks[i] for i in kept]
            # Release dedupe temporaries (one entry per chunk) before scoring.
            del order, retained, kept
            metrics.dedupe_seconds = time.perf_counter() - started
            _log_duplicates(duplicates)

        report("score", 0, 1, len(documents))
        started = time.perf_counter()
        # After dedupe, only chunks that normalize to empty text can repeat.
        scored_chunks, words = self._score(
            all_chunks, all_metadata, _core.DuplicateCounts(self.dedupe)
        )
        metrics.score_seconds = time.perf_counter() - started
        report("score", 1, 1, len(documents), finished=True)
        low_quality_count = sum(
            1
            for chunk in scored_chunks
            if chunk.score is not None and chunk.score < 0.5
        )
        average_chunk_size = _average_words(all_chunks, words)

        stats = PipelineStats(
            total_documents=len(documents) - len(failures),
            total_chunks=len(all_chunks),
            average_chunk_size=average_chunk_size,
            duplicate_ratio=duplicate_ratio,
            low_quality_chunk_count=low_quality_count,
        )

        if failures:
            warnings.append(_failed_warning(failures))
        if not all_chunks:
            warnings.append("no_chunks_created")
        _finish_metrics(metrics, all_chunks, produced_count)
        metrics.wall_seconds = time.perf_counter() - run_started
        _log_finished("pipeline_finished", metrics)

        return PipelineResult(
            chunks=all_chunks,
            scored_chunks=scored_chunks,
            stats=stats,
            chunk_metadata=all_metadata,
            warnings=warnings,
            duplicates=duplicates,
            superseded=superseded,
            errors=failures if self.on_error == "collect" else [],
            metrics=metrics,
        )

    def stream(
        self,
        source: str,
        *,
        batch_size: int = 50,
        progress: ProgressCallback | None = None,
    ) -> Iterator[PipelineResult]:
        """Yield PipelineResult per document batch. Memory-efficient for large corpora.

        The ``duplicate_likelihood`` score warning counts chunks of earlier batches, but a
        batch is yielded before later ones are read: a chunk is flagged when it repeats an
        earlier chunk, not when only a later batch repeats it (``run()`` flags every copy).
        """
        yield from self._totaled_stream(source, batch_size, progress, PipelineMetrics())

    def _totaled_stream(
        self,
        source: str,
        batch_size: int,
        progress: ProgressCallback | None,
        totals: PipelineMetrics,
    ) -> Iterator[PipelineResult]:
        """stream(), adding the whole stream's metrics to ``totals`` as it ends.

        Sizes (``chunk_chars_*``) are left out: per-batch values cannot be combined.
        """
        pools: list[ThreadPoolExecutor] = []
        try:
            yield from self._stream(source, batch_size, progress, pools, totals)
        finally:
            # Also on close() or garbage collection of a partly consumed stream.
            for pool in pools:
                pool.shutdown(wait=True, cancel_futures=True)

    def _stream(
        self,
        source: str,
        batch_size: int,
        progress: ProgressCallback | None,
        pools: list[ThreadPoolExecutor],
        totals: PipelineMetrics,
    ) -> Iterator[PipelineResult]:
        """stream(), adding the thread pool it creates, if any, to ``pools``."""
        if not isinstance(source, str):
            raise TypeError("Pipeline.stream() expects a path string")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        self._validate_config()
        readers = self._content_readers()

        report = _Progress(progress)
        # Carried to the next yielded result, like pending warnings.
        metrics = PipelineMetrics()
        total_produced = 0
        # Start of the current result's work; reset when the caller resumes the stream.
        clock = time.perf_counter()
        # Path("") means the current directory; an empty source names no path.
        if not source:
            raise ValueError("Pipeline.stream() requires a file or directory path")
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"source path does not exist: {source}")
        skipped: Counter[str] = Counter()
        if path.is_file():
            file_list = [(str(path), path.name)]
        elif path.is_dir():
            file_list, skipped = _list_documents(path, readers)
        else:
            raise ValueError("Pipeline.stream() requires a file or directory path")

        # Reported on the first yielded batch, or alone if no batch produces chunks.
        pending_warnings = _skipped_warnings(skipped)
        pending_failures: list[DocumentError] = []
        # Processed documents from batches without chunks, counted on a later result.
        pending_documents = 0
        ranks, pending_superseded, selected = self._apply_keep(
            len(file_list),
            lambda: [
                _file_info(name, Path(file), self._needs_frontmatter(), readers)
                for file, name in file_list
            ],
            pending_warnings,
        )
        if ranks is not None:
            # Batches are deduped against earlier batches, so process preferred
            # files first. Output then follows the keep policy's order.
            selected.sort(key=ranks.__getitem__)
        metrics.input_documents = len(file_list) - len(selected)
        file_list = [file_list[i] for i in selected]

        total_files = len(file_list)
        total_batches = -(-total_files // batch_size)
        report.total = total_files
        metrics.load_seconds = time.perf_counter() - report.start
        # Persistent native index: every chunk is checked against all chunks retained in
        # earlier batches as well as earlier in its own batch, like run() does. Retained
        # chunks get consecutive ids, so kept_metadata[id] is the chunk a duplicate matched.
        dedupe_index = self._dedupe_index() if self.dedupe else None
        kept_metadata = _RetainedMetadata()
        finished = False
        # duplicate_likelihood counts carried across batches: a chunk repeating one of an
        # earlier batch is flagged, but the earlier, already yielded copy is not.
        duplicate_counts = _core.DuplicateCounts(self.dedupe)
        # One thread pool serves every batch; stream() shuts it down when the stream
        # ends, fails, or is closed early.
        executor = (
            ThreadPoolExecutor(
                max_workers=min(self.max_workers or 1, total_files),
                thread_name_prefix="preembed",
            )
            if self._parallel(total_files)
            else None
        )
        if executor is not None:
            pools.append(executor)

        for batch_start in range(0, total_files, batch_size):
            batch_files = file_list[batch_start : batch_start + batch_size]
            batch_chunks: list[str] = []
            batch_metadata: list[ChunkMetadata] = []
            batch_duplicates: list[DuplicateInfo] = []
            batch_failures: list[DocumentError] = []

            metrics.input_documents += len(batch_files)
            jobs = [
                (
                    name,
                    partial(_read_path, file, readers),
                    _file_size(file) if executor is not None else 0,
                )
                for file, name in batch_files
            ]
            with contextlib.closing(self._process_all(jobs, executor)) as outcomes:
                for i, (name, outcome) in enumerate(outcomes):
                    chunks, metadata = self._record(
                        name, outcome, metrics, batch_failures
                    )
                    done = batch_start + i + 1
                    report("clean", done, total_files, done)
                    batch_chunks.extend(chunks)
                    batch_metadata.extend(metadata)

            produced_count = len(batch_chunks)
            total_produced += produced_count
            batch_num = batch_start // batch_size + 1
            batch_done = batch_start + len(batch_files)

            if dedupe_index is not None and batch_chunks:
                report("dedupe", batch_num, total_batches, batch_done)
                started = time.perf_counter()
                matches = _native_call(
                    dedupe_index.add, batch_chunks, context="dedupe_chunks"
                )
                retained_chunks: list[str] = []
                retained_metadata: list[ChunkMetadata] = []
                for chunk, meta, match in zip(batch_chunks, batch_metadata, matches):
                    if match is None:
                        retained_chunks.append(chunk)
                        retained_metadata.append(meta)
                        kept_metadata.append(meta)
                    else:
                        kept_id, kind, similarity = match
                        batch_duplicates.append(
                            DuplicateInfo(
                                kind, similarity, meta, kept_metadata[kept_id]
                            )
                        )
                batch_chunks = retained_chunks
                batch_metadata = retained_metadata
                metrics.dedupe_seconds += time.perf_counter() - started
                _log_duplicates(batch_duplicates)

            if produced_count == 0:
                # Nothing to yield here, so the failures ride on a later result.
                pending_failures.extend(batch_failures)
                pending_documents += len(batch_files) - len(batch_failures)
                continue
            batch_documents = pending_documents + len(batch_files) - len(batch_failures)
            pending_documents = 0
            batch_failures = pending_failures + batch_failures
            pending_failures = []

            # Ratio covers both cross-batch and within-batch removals.
            duplicate_ratio = (produced_count - len(batch_chunks)) / produced_count
            batch_warnings = [] if batch_chunks else ["all_chunks_duplicate"]
            batch_warnings = pending_warnings + batch_warnings
            if batch_failures:
                batch_warnings.append(_failed_warning(batch_failures))
            pending_warnings = []
            batch_superseded, pending_superseded = pending_superseded, {}

            report("score", batch_num, total_batches, batch_done)
            started = time.perf_counter()
            scored_chunks, words = self._score(
                batch_chunks, batch_metadata, duplicate_counts
            )
            metrics.score_seconds += time.perf_counter() - started
            if batch_done == total_files:
                # Report completion before the last yield so its callback time counts
                # in this batch's wall_seconds.
                report(
                    "score", total_batches, total_batches, total_files, finished=True
                )
                finished = True
            _finish_metrics(metrics, batch_chunks, produced_count)
            low_quality_count = sum(
                1 for c in scored_chunks if c.score is not None and c.score < 0.5
            )
            average_chunk_size = _average_words(batch_chunks, words)
            result = PipelineResult(
                chunks=batch_chunks,
                scored_chunks=scored_chunks,
                stats=PipelineStats(
                    total_documents=batch_documents,
                    total_chunks=len(batch_chunks),
                    average_chunk_size=average_chunk_size,
                    duplicate_ratio=duplicate_ratio,
                    low_quality_chunk_count=low_quality_count,
                ),
                chunk_metadata=batch_metadata,
                warnings=batch_warnings,
                duplicates=batch_duplicates,
                superseded=batch_superseded,
                errors=batch_failures if self.on_error == "collect" else [],
                metrics=metrics,
            )
            # Taken last, so the batch's stats and result count in its wall time.
            metrics.wall_seconds = time.perf_counter() - clock
            _log_finished("batch_finished", metrics)
            yield result
            del result
            _add_metrics(totals, metrics)
            metrics = PipelineMetrics()
            clock = time.perf_counter()

        trailing_documents = metrics.input_documents > 0 and totals.input_documents > 0
        if not finished:
            report("score", total_batches, total_batches, total_files, finished=True)
        metrics.wall_seconds = time.perf_counter() - clock
        _add_metrics(totals, metrics)
        totals.dedupe_removal_rate = (
            (total_produced - totals.output_chunks) / total_produced
            if total_produced
            else 0.0
        )
        _log_finished("pipeline_finished", totals, sizes=False)
        if pending_failures:
            pending_warnings.append(_failed_warning(pending_failures))
        # Documents in trailing batches that produced no chunks still count; a
        # stream that yielded nothing (all documents empty) stays empty.
        if pending_warnings or pending_superseded or trailing_documents:
            yield PipelineResult(
                chunks=[],
                scored_chunks=[],
                stats=PipelineStats(
                    total_documents=pending_documents,
                    total_chunks=0,
                    average_chunk_size=0.0,
                    duplicate_ratio=0.0,
                    low_quality_chunk_count=0,
                ),
                chunk_metadata=[],
                warnings=pending_warnings,
                superseded=pending_superseded,
                errors=pending_failures if self.on_error == "collect" else [],
                metrics=metrics,
            )

    async def arun(
        self,
        source: str,
        *,
        progress: ProgressCallback | None = None,
    ) -> PipelineResult:
        """Like ``run()``, in a worker thread so the event loop keeps running.

        ``progress`` is called from that worker thread.
        """
        return await asyncio.to_thread(self.run, source, progress=progress)

    async def astream(
        self,
        source: str,
        *,
        batch_size: int = 50,
        progress: ProgressCallback | None = None,
    ) -> AsyncIterator[PipelineResult]:
        """Like ``stream()``, computing each batch in a worker thread.

        ``progress`` is called from that worker thread. To stop early, close the
        iterator (``async with contextlib.aclosing(pipeline.astream(...)) as batches:``
        or ``await batches.aclose()``) so the stream shuts down at once; after a bare
        ``break`` that is left to garbage collection.
        """
        results = cast(
            Generator[PipelineResult, None, None],
            self.stream(source, batch_size=batch_size, progress=progress),
        )
        # A cancelled consumer leaves its batch running in the worker thread; the lock
        # makes close() wait for it instead of failing on a running generator.
        lock = threading.Lock()

        def advance() -> PipelineResult | None:
            with lock:
                # A default instead of StopIteration, which cannot cross a Future.
                return next(results, None)

        def close() -> None:
            with lock:
                results.close()

        try:
            while True:
                result = await asyncio.to_thread(advance)
                if result is None:
                    return
                yield result
        finally:
            # Closing shuts down the stream's thread pool and waits for it, so it runs
            # in a worker thread too, and before the consumer's cancellation completes.
            await asyncio.to_thread(close)

    def _process_all(
        self,
        jobs: Sequence[tuple[str, Callable[[], tuple[str, bool]], int]],
        executor: ThreadPoolExecutor | None = None,
    ) -> Generator[tuple[str, _Outcome], None, None]:
        """Process ``(name, read, size)`` documents, concurrently with ``max_workers``,
        yielding in order. ``executor`` is reused if given, else made for this call."""
        workers = self.max_workers or 1
        groups = _job_groups(jobs, workers) if workers > 1 else []
        if len(groups) < 2:
            for name, read, _ in jobs:
                yield name, self._process(name, read)
            return
        own_executor = executor is None
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=min(workers, len(groups)), thread_name_prefix="preembed"
            )
        # Bounded read-ahead keeps at most this many groups of processed documents in
        # memory.
        window = 2 * workers
        pending: deque[Future[list[tuple[str, _Outcome]]]] = deque()
        try:
            for group in groups:
                pending.append(executor.submit(self._process_group, group))
                if len(pending) >= window:
                    yield from pending.popleft().result()
            while pending:
                yield from pending.popleft().result()
        finally:
            # On an early exit (on_error="raise"), drop documents not yet started.
            if own_executor:
                executor.shutdown(wait=True, cancel_futures=True)
            else:
                for future in pending:
                    future.cancel()
                wait(pending)

    def _process_group(
        self, group: Sequence[tuple[str, Callable[[], tuple[str, bool]], int]]
    ) -> list[tuple[str, _Outcome]]:
        outcomes = []
        for name, read, _ in group:
            outcome = self._process(name, read)
            outcomes.append((name, outcome))
            if outcome.error is not None and self.on_error == "raise":
                # The run stops at this document, so the rest of the group is moot.
                break
        return outcomes

    def _record(
        self,
        name: str,
        outcome: _Outcome,
        metrics: PipelineMetrics,
        failures: list[DocumentError],
    ) -> tuple[list[str], list[ChunkMetadata]]:
        """Add a document's stage times to metrics and handle its failure, if any."""
        metrics.load_seconds += outcome.load_seconds
        metrics.clean_seconds += outcome.clean_seconds
        metrics.chunk_seconds += outcome.chunk_seconds
        if outcome.error is not None:
            self._handle_failure(name, outcome.error, failures)
        return outcome.chunks, outcome.metadata

    def _handle_failure(
        self, name: str, exc: Exception, failures: list[DocumentError]
    ) -> None:
        if self.on_error == "raise":
            raise exc
        failures.append(DocumentError(name, type(exc).__name__, str(exc)))
        _logger.info(
            "skipped document %s: %s: %s",
            name,
            type(exc).__name__,
            exc,
            extra={
                "event": "document_error",
                "document": name,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )

    def _process(self, name: str, read: Callable[[], tuple[str, bool]]) -> _Outcome:
        """Read, clean, and chunk one document, timing each stage.

        A document error is returned in the outcome, with no chunks, so the caller
        can handle it per ``on_error`` in document order. Safe to run in a thread.
        """
        outcome = _Outcome()
        # try/finally so time spent on a document that fails still counts.
        started = time.perf_counter()
        try:
            text, records = read()
        except Exception as exc:
            # Readers may be user code, so any failure is confined to its document.
            outcome.error = exc
            return outcome
        finally:
            now = time.perf_counter()
            outcome.load_seconds = now - started
            started = now
        try:
            try:
                text = self._prepare(text, records)
                if not text.isascii():
                    # The native core needs UTF-8. Cleaning replaces lone surrogates;
                    # uncleaned, one (an escaped "\ud800" in JSON) fails this
                    # document, not the batch.
                    text.encode("utf-8")
            finally:
                now = time.perf_counter()
                outcome.clean_seconds = now - started
                started = now
            try:
                outcome.chunks, outcome.metadata = self._chunk(name, text, records)
            finally:
                outcome.chunk_seconds = time.perf_counter() - started
        except _DOCUMENT_ERRORS as exc:
            outcome.error = exc
        return outcome

    def _parallel(self, documents: int) -> bool:
        return (self.max_workers or 1) > 1 and documents > 1

    def _readers(self) -> dict[str, Reader]:
        readers = dict(DEFAULT_READERS)
        for suffix, reader in (self.readers or {}).items():
            readers[suffix.lower()] = reader
        return readers

    def _content_readers(self) -> dict[str, Reader]:
        """Readers for document content: ``_readers()`` with HTML main-content
        extraction applied when ``html_extractor`` is set."""
        readers = self._readers()
        if self.html_extractor is not None:
            for suffix in HTML_SUFFIXES:
                if suffix in readers:
                    readers[suffix] = main_content_reader(
                        readers[suffix], self.html_extractor
                    )
        return readers

    def _needs_frontmatter(self) -> bool:
        # Only ranking and grouping read frontmatter before a document is processed.
        return self.group is not None or self.keep != "first"

    def _prepare(self, text: str, records: bool = False) -> str:
        # Record readers emit data; a leading "---" record is not frontmatter.
        if self.frontmatter != "keep" and not records:
            values, body = split_frontmatter(text)
            head = _frontmatter_text(values) if self.frontmatter == "text" else ""
            text = f"{head}\n\n{body}" if head and body.strip() else head or body
        if not self.clean:
            return text
        if records:
            return _clean_records(text)
        # Keep line structure so chunk_text can split on headings, paragraphs, and code fences.
        return clean_text(text, preserve_structure=True)

    def _chunk(
        self, source_document: str, text: str, records: bool = False
    ) -> tuple[list[str], list[ChunkMetadata]]:
        # Offsets come straight from the chunker, so they are exact by construction.
        spans = chunk_spans(
            text,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
            # A "#" at the start of a record line is data, not a Markdown heading.
            preserve_headings=not records,
            mode=self.chunk_mode if self.tokenizer is None else "token",
            tokenizer=self.tokenizer,
        )
        if records and self.overlap:
            spans = _whole_record_overlap(text, spans, self._token_limits())
        chunks = [text[start:end] for start, end in spans]
        blocks = _code_blocks(text)
        block_starts = [content_start for content_start, _, _ in blocks]
        metadata = []
        for index, (start, end) in enumerate(spans):
            language = None
            position = bisect_right(block_starts, start) - 1
            if position >= 0 and start < blocks[position][1]:
                language = blocks[position][2]
            metadata.append(ChunkMetadata(source_document, index, start, end, language))
        return chunks, metadata

    def _token_limits(self) -> Callable[[str, str], bool] | None:
        """In token mode, whether a chunk and its overlap fit their token budgets."""
        tokenizer = self.tokenizer
        if tokenizer is None:
            return None

        def fits(chunk: str, overlap: str) -> bool:
            return (
                _token_count(chunk, tokenizer) <= self.chunk_size
                and _token_count(overlap, tokenizer) <= self.overlap
            )

        return fits

    def _score(
        self,
        chunks: list[str],
        metadata: list[ChunkMetadata],
        duplicates: _core.DuplicateCounts,
    ) -> tuple[list[Chunk], list[int] | None]:
        """Scored chunks with metadata, and each chunk's word count if scored."""
        if not self.score:
            return [], None
        scored, words = _score(chunks, self.tokenizer, self.score_config, duplicates)
        return _attach_metadata(scored, metadata), words

    def _dedupe_index(self) -> _core.DedupeIndex:
        return _core.DedupeIndex(
            float(self.near_duplicate_threshold), True, True, self.near_duplicates
        )

    def _validate_config(self) -> None:
        if self.tokenizer is not None and not callable(self.tokenizer):
            raise TypeError("tokenizer must be callable")
        for name in ("clean", "dedupe", "score", "near_duplicates"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        for name in ("chunk_size", "overlap"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        _validate_threshold(self.near_duplicate_threshold)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        _validate_chunk_size_limit(self.chunk_size)
        if self.overlap < 0:
            raise ValueError("overlap must be greater than or equal to 0")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.chunk_mode not in CHUNK_MODES:
            raise ValueError(
                f"chunk_mode must be one of {', '.join(CHUNK_MODES)}, "
                f"got {self.chunk_mode!r}"
            )
        if self.chunk_mode == "semantic" and self.tokenizer is not None:
            raise ValueError("chunk_mode='semantic' does not support a tokenizer")
        if self.html_extractor is not None:
            if self.html_extractor not in HTML_EXTRACTORS:
                raise ValueError(
                    f"html_extractor must be one of {', '.join(HTML_EXTRACTORS)} "
                    f"or None, got {self.html_extractor!r}"
                )
            if not self.clean:
                # Extracted text reaches the cleaner escaped; only cleaning decodes it.
                raise ValueError("html_extractor requires clean=True")
        if self.frontmatter not in FRONTMATTER_MODES:
            raise ValueError(
                f"frontmatter must be one of {', '.join(FRONTMATTER_MODES)}, "
                f"got {self.frontmatter!r}"
            )
        if isinstance(self.keep, str):
            if self.keep not in KEEP_POLICIES:
                raise ValueError(
                    f"keep must be one of {', '.join(KEEP_POLICIES)} or a function, "
                    f"got {self.keep!r}"
                )
        elif not callable(self.keep):
            raise TypeError("keep must be a policy name or a callable")
        if self.group is not None and not callable(self.group):
            raise TypeError("group must be a callable or None")
        if self.max_workers is not None:
            if isinstance(self.max_workers, bool) or not isinstance(
                self.max_workers, int
            ):
                raise TypeError("max_workers must be an integer or None")
            if self.max_workers < 1:
                raise ValueError("max_workers must be at least 1")
        if self.on_error not in ON_ERROR_MODES:
            raise ValueError(
                f"on_error must be one of {', '.join(ON_ERROR_MODES)}, "
                f"got {self.on_error!r}"
            )
        if self.score_config is not None and not isinstance(
            self.score_config, ScoreConfig
        ):
            raise TypeError("score_config must be a ScoreConfig or None")
        if self.readers is not None:
            if not isinstance(self.readers, Mapping):
                raise TypeError("readers must be a mapping of suffix to reader")
            for suffix, reader in self.readers.items():
                if not isinstance(suffix, str):
                    raise TypeError("reader suffixes must be strings")
                if (
                    len(suffix) < 2
                    or suffix[0] != "."
                    or any(c in suffix[1:] for c in "./\\")
                    or suffix != suffix.strip()
                ):
                    raise ValueError(
                        f"reader suffix must look like '.ext', got {suffix!r}"
                    )
                if not callable(reader):
                    raise TypeError(f"reader for {suffix!r} must be callable")

    def _apply_keep(
        self,
        count: int,
        document_infos: Callable[[], list[DocumentInfo]],
        warnings: list[str],
    ) -> tuple[list[int] | None, dict[str, str], list[int]]:
        """Rank documents and drop superseded versions.

        Returns per-document ranks (None for input order), superseded names
        mapped to the version kept, and the indices of documents to process.
        ``document_infos`` is only called (stat and frontmatter of every document)
        when a keep policy or group function needs it.
        """
        if self.keep == "first" and self.group is None:
            return None, {}, list(range(count))
        infos = document_infos()
        ranks: list[int] | None = None
        if self.dedupe or self.group is not None:
            ranks, keep_warnings = self._keep_ranks(infos)
            warnings.extend(keep_warnings)
        if self.group is None:
            return ranks, {}, list(range(len(infos)))

        def rank(i: int) -> int:
            return i if ranks is None else ranks[i]

        keys: list[Hashable | None] = []
        best: dict[Hashable, int] = {}
        for i, info in enumerate(infos):
            try:
                key = self.group(info)
                if key is not None and (key not in best or rank(i) < rank(best[key])):
                    best[key] = i
            except Exception as exc:
                raise ValueError(
                    f"group function failed for {info.name!r}: {exc}"
                ) from exc
            keys.append(key)
        selected: list[int] = []
        superseded: dict[str, str] = {}
        for i, key in enumerate(keys):
            if key is None or best[key] == i:
                selected.append(i)
            else:
                superseded[infos[i].name] = infos[best[key]].name
                _logger.info(
                    "superseded document %s by %s",
                    infos[i].name,
                    infos[best[key]].name,
                    extra={
                        "event": "document_superseded",
                        "document": infos[i].name,
                        "kept_document": infos[best[key]].name,
                    },
                )
        return ranks, superseded, selected

    def _keep_ranks(
        self, infos: list[DocumentInfo]
    ) -> tuple[list[int] | None, list[str]]:
        """Preference rank per document (0 = kept first), or None for input order."""
        if self.keep == "first" or len(infos) < 2:
            return None, []
        warnings: list[str] = []
        if isinstance(self.keep, str):
            # A date in the frontmatter beats the file time, which git clones flatten.
            times = [_effective_time(info.frontmatter, info.modified) for info in infos]
            known = [t for t in times if t is not None]
            if not known or max(known) - min(known) < _MEANINGFUL_MTIME_SPAN:
                warnings.append(
                    f"keep_policy_unreliable: dates and modification times of all "
                    f"{len(infos)} files fall within a minute (typical of a git "
                    "clone or copy), "
                    f"so keep={self.keep!r} falls back to input order; use a "
                    "custom keep function instead"
                )
                return None, warnings
            sign = 1.0 if self.keep == "newest" else -1.0
            # Documents without a time rank last under both policies.
            keys: list[Any] = [(t is not None, sign * (t or 0.0)) for t in times]
        else:
            keys = []
            for info in infos:
                try:
                    keys.append(self.keep(info))
                except Exception as exc:
                    raise ValueError(
                        f"keep function failed for {info.name!r}: {exc}"
                    ) from exc
        try:
            # sorted() is stable with reverse=True, so ties keep input order.
            order = sorted(range(len(infos)), key=keys.__getitem__, reverse=True)
        except TypeError as exc:
            raise ValueError(
                f"keep function returned incomparable keys: {exc}"
            ) from exc
        ranks = [0] * len(infos)
        for position, index in enumerate(order):
            ranks[index] = position
        return ranks, warnings


class _RetainedMetadata:
    """The ChunkMetadata of every retained chunk, by dedupe id, stored compactly.

    stream() keeps one entry per retained chunk for the whole run, so it stores
    integers and rebuilds a ChunkMetadata only when a duplicate refers to it.
    """

    __slots__ = ("_names", "_fields", "_languages")

    def __init__(self) -> None:
        self._names: list[str] = []
        # Per id: index into _names, chunk_index, start_offset, end_offset.
        self._fields = array("q")
        # Sparse: most chunks are not code.
        self._languages: dict[int, str] = {}

    def append(self, meta: ChunkMetadata) -> None:
        # A document's chunks arrive together, so its name is stored once.
        if not self._names or self._names[-1] != meta.source_document:
            self._names.append(meta.source_document)
        if meta.code_language is not None:
            self._languages[len(self._fields) // 4] = meta.code_language
        self._fields.extend(
            (
                len(self._names) - 1,
                meta.chunk_index,
                meta.start_offset,
                meta.end_offset,
            )
        )

    def __getitem__(self, chunk_id: int) -> ChunkMetadata:
        document, index, start, end = self._fields[4 * chunk_id : 4 * chunk_id + 4]
        return ChunkMetadata(
            self._names[document], index, start, end, self._languages.get(chunk_id)
        )


@dataclass(slots=True)
class _Outcome:
    """One document's chunks, stage times, and the error that stopped it, if any."""

    chunks: list[str] = field(default_factory=list)
    metadata: list[ChunkMetadata] = field(default_factory=list)
    load_seconds: float = 0.0
    clean_seconds: float = 0.0
    chunk_seconds: float = 0.0
    error: Exception | None = None


@dataclass(slots=True)
class _Document:
    name: str
    # None for files; read on demand so superseded versions are never loaded.
    text: str | None = None
    # A str, not a Path: a folder run holds one per file, and Path objects are larger.
    path: str | None = None

    def read(self, readers: Mapping[str, Reader]) -> tuple[str, bool]:
        if self.text is not None:
            return self.text, False
        assert self.path is not None
        return _read_path(self.path, readers)

    def info(
        self, readers: Mapping[str, Reader], with_frontmatter: bool = True
    ) -> DocumentInfo:
        if self.path is None:
            values = split_frontmatter(self.text or "")[0] if with_frontmatter else {}
            return DocumentInfo(name=self.name, frontmatter=values)
        return _file_info(self.name, Path(self.path), with_frontmatter, readers)

    def size(self) -> int:
        return len(self.text) if self.text is not None else _file_size(self.path)


def _file_info(
    name: str,
    path: Path,
    with_frontmatter: bool = True,
    readers: Mapping[str, Reader] = DEFAULT_READERS,
) -> DocumentInfo:
    try:
        modified: float | None = path.stat().st_mtime
    except OSError:
        modified = None
    with_frontmatter = with_frontmatter and not _is_record_reader(
        _reader_for(path, readers)
    )
    values = _read_frontmatter(path) if with_frontmatter else {}
    return DocumentInfo(
        name=name, path=str(path), modified=modified, frontmatter=values
    )


def _read_frontmatter(path: Path) -> dict[str, Any]:
    """Frontmatter values of a file, reading only as far as its header goes, so
    superseded versions are never loaded in full."""
    try:
        # Text mode translates \r\n and \r like read_text, so ranking parses the same
        # header the document read does.
        with path.open(encoding="utf-8", errors="replace") as handle:
            head = handle.read(HEAD_CHARS)
            # An open block is read on to its closing delimiter, up to a cap.
            while frontmatter_is_open(head):
                if len(head) >= MAX_HEADER_CHARS:
                    warnings.warn(
                        f"frontmatter of {path} is not closed within "
                        f"{MAX_HEADER_CHARS} characters; ranking ignores it",
                        UserWarning,
                        stacklevel=2,
                    )
                    return {}
                more = handle.read(min(len(head), MAX_HEADER_CHARS - len(head)))
                if not more:
                    break
                head += more
    except OSError:
        return {}
    # A block that never closes yields no values, like the full parser.
    return split_frontmatter(head)[0]


def _effective_time(
    frontmatter: dict[str, Any], modified: float | None
) -> float | None:
    dated = frontmatter_time(frontmatter)
    return dated if dated is not None else modified


def _load_documents(
    source: str, readers: Mapping[str, Reader]
) -> tuple[list[_Document], Counter[str]]:
    path = Path(source)
    try:
        # Path("") means the current directory; an empty source is empty text.
        exists = bool(source) and path.exists()
    except OSError as error:
        # Raw text longer than the OS path limit cannot be a path; other errors are real.
        if error.errno != errno.ENAMETOOLONG:
            raise
        exists = False

    if exists and path.is_file():
        return [_Document(name=path.name, path=str(path))], Counter()

    if exists and path.is_dir():
        files, skipped = _list_documents(path, readers)
        documents = [_Document(name=name, path=file) for file, name in files]
        return documents, skipped

    return [_Document(name="<text>", text=source)], Counter()


def _reject_unknown(data: Mapping[str, Any], cls: type, what: str) -> None:
    unknown = sorted(str(key) for key in set(data) - {f.name for f in fields(cls)})
    if unknown:
        raise ValueError(f"unknown {what} keys: {', '.join(unknown)}")


def _list_documents(
    root: Path, readers: Mapping[str, Reader] | None = None
) -> tuple[list[tuple[str, str]], Counter[str]]:
    """Supported files under root as ``(path, root-relative POSIX name)``, in path
    order, plus a count of skipped files by suffix.

    Paths are strings: a large folder holds one per file, and Path objects are several
    times larger. Build a Path only to read a file."""
    if readers is None:
        readers = DEFAULT_READERS
    files: list[tuple[str, str]] = []
    skipped: Counter[str] = Counter()
    for file, name in _iter_files(root, max_depth=_MAX_FOLDER_DEPTH):
        suffix = PurePath(name).suffix.lower()
        if suffix in readers:
            files.append((file, name))
        else:
            skipped[suffix] += 1
            _logger.debug(
                "skipped unsupported file %s",
                file,
                extra={"event": "document_unsupported", "document": str(file)},
            )
    # Sorted like the paths themselves: component by component (case-folded where
    # the OS folds case).
    files.sort(key=lambda item: os.path.normcase(item[1]).split(os.sep))
    return files, skipped


def _file_size(path: str | Path | None) -> int:
    # Only a hint for grouping documents into jobs; a failing stat fails the read.
    try:
        return os.stat(path).st_size if path is not None else 0
    except OSError:
        return 0


def _job_groups(
    jobs: Sequence[tuple[str, Callable[[], tuple[str, bool]], int]], workers: int
) -> list[list[tuple[str, Callable[[], tuple[str, bool]], int]]]:
    """Consecutive documents bundled into jobs of about _GROUP_BYTES, so small files
    do not each pay a thread handoff; capped so every worker still gets jobs."""
    limit = max(1, min(_GROUP_DOCUMENTS, len(jobs) // (2 * workers)))
    groups: list[list[tuple[str, Callable[[], tuple[str, bool]], int]]] = []
    group: list[tuple[str, Callable[[], tuple[str, bool]], int]] = []
    size = 0
    for job in jobs:
        if group and size + job[2] > _GROUP_BYTES:
            groups.append(group)
            group, size = [], 0
        group.append(job)
        size += job[2]
        if len(group) >= limit or size >= _GROUP_BYTES:
            groups.append(group)
            group, size = [], 0
    if group:
        groups.append(group)
    return groups


class _Progress:
    """Forwards progress to a callback, with elapsed/remaining when it accepts them."""

    __slots__ = ("callback", "with_eta", "start", "total")

    def __init__(self, callback: ProgressCallback | None) -> None:
        # Called with or without the ETA keywords, as the callback accepts.
        self.callback: Callable[..., None] | None = callback
        self.with_eta = callback is not None and _accepts_eta(callback)
        self.start = time.perf_counter()
        # Documents to process; set once they are known.
        self.total = 0

    def __call__(
        self, stage: str, current: int, total: int, done: int, finished: bool = False
    ) -> None:
        """Report a stage step after ``done`` of ``self.total`` documents were chunked.

        ``remaining`` is 0 only once ``finished``; while dedupe and score of the last
        documents are pending it is unknown (None).
        """
        if self.callback is None:
            return
        if not self.with_eta:
            self.callback(stage, current, total)
            return
        elapsed = time.perf_counter() - self.start
        remaining: float | None = None
        if finished:
            remaining = 0.0
        elif 0 < done < self.total:
            remaining = elapsed * (self.total - done) / done
        self.callback(stage, current, total, elapsed=elapsed, remaining=remaining)


def _accepts_eta(callback: Callable[..., Any]) -> bool:
    # Binding the full call, not matching names, so a legacy callback whose third
    # positional parameter happens to be called `remaining` stays legacy.
    try:
        inspect.signature(callback).bind("clean", 1, 1, elapsed=0.0, remaining=None)
    except (TypeError, ValueError):
        return False
    return True


def _finish_metrics(
    metrics: PipelineMetrics, chunks: list[str], produced_count: int
) -> None:
    metrics.output_chunks = len(chunks)
    metrics.dedupe_removal_rate = (
        (produced_count - len(chunks)) / produced_count if produced_count else 0.0
    )
    if not chunks:
        return
    sizes = sorted(len(chunk) for chunk in chunks)
    metrics.chunk_chars_min = sizes[0]
    metrics.chunk_chars_max = sizes[-1]
    metrics.chunk_chars_mean = sum(sizes) / len(sizes)
    # Nearest-rank percentiles: always the size of an actual chunk.
    metrics.chunk_chars_p50 = sizes[math.ceil(0.50 * len(sizes)) - 1]
    metrics.chunk_chars_p95 = sizes[math.ceil(0.95 * len(sizes)) - 1]


def _add_metrics(totals: PipelineMetrics, metrics: PipelineMetrics) -> None:
    for name in (
        "load_seconds",
        "clean_seconds",
        "chunk_seconds",
        "dedupe_seconds",
        "score_seconds",
        "input_documents",
        "output_chunks",
        "wall_seconds",
    ):
        setattr(totals, name, getattr(totals, name) + getattr(metrics, name))


def _log_finished(event: str, metrics: PipelineMetrics, sizes: bool = True) -> None:
    if not _logger.isEnabledFor(logging.INFO):
        return
    fields = asdict(metrics)
    if not sizes:
        # Size percentiles cannot be combined from per-batch values.
        fields = {k: v for k, v in fields.items() if not k.startswith("chunk_chars")}
    _logger.info(
        "processed %d documents into %d chunks in %.2fs%s",
        metrics.input_documents,
        metrics.output_chunks,
        metrics.wall_seconds,
        "" if event == "pipeline_finished" else " (batch)",
        extra={"event": event, **fields},
    )


def _log_duplicates(duplicates: list[DuplicateInfo]) -> None:
    if not _logger.isEnabledFor(logging.DEBUG):
        return
    for duplicate in duplicates:
        removed, kept = duplicate.removed, duplicate.kept
        _logger.debug(
            "removed %s duplicate %s#%d (kept %s#%d, similarity %.3f)",
            duplicate.kind,
            removed.source_document,
            removed.chunk_index,
            kept.source_document,
            kept.chunk_index,
            duplicate.similarity,
            extra={
                "event": "duplicate_removed",
                "kind": duplicate.kind,
                "similarity": duplicate.similarity,
                "document": removed.source_document,
                "chunk_index": removed.chunk_index,
                "kept_document": kept.source_document,
                "kept_chunk_index": kept.chunk_index,
            },
        )


def _skipped_warnings(skipped: Counter[str]) -> list[str]:
    if not skipped:
        return []
    examples = ", ".join(
        f"{suffix}={count}"
        for suffix, count in skipped.most_common(_SKIPPED_SUFFIX_EXAMPLES)
    )
    return [f"skipped_unsupported_files: {skipped.total()} ({examples})"]


def _failed_warning(failures: list[DocumentError]) -> str:
    examples = ", ".join(
        f"{failure.name}: {failure.error_type}"
        for failure in failures[:_FAILED_NAME_EXAMPLES]
    )
    more = ", ..." if len(failures) > _FAILED_NAME_EXAMPLES else ""
    return f"skipped_failed_documents: {len(failures)} ({examples}{more})"


def _iter_files(root: Path, *, max_depth: int) -> Iterator[tuple[str, str]]:
    """``(path, root-relative POSIX name)`` of each file under root, unordered."""
    # Bounded DFS that skips hidden files/dirs to avoid scanning caches and dotfolders.
    # Symlinked directories are not followed (no loops or escapes), and symlinked files
    # are read only if they resolve inside root, so a corpus cannot pull in e.g. ~/.ssh.
    # Directory entries carry their type, so plain files and folders need no stat.
    real_root = root.resolve()
    stack: list[tuple[str, str, int]] = [(str(root), "", 0)]
    while stack:
        current, prefix, depth = stack.pop()
        try:
            with os.scandir(current) as scan:
                entries = list(scan)
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                is_link = entry.is_symlink()
                # Follows links; a link loop raises OSError (ELOOP) here.
                is_dir = entry.is_dir()
                is_file = not is_dir and entry.is_file()
            except OSError:
                # A looping or otherwise unreadable link is skipped like any rejected
                # link; any other entry whose type cannot be read is skipped.
                if _is_link(entry):
                    _log_skipped_symlink(Path(entry.path))
                continue
            if is_link and (is_dir or not _inside(Path(entry.path), real_root)):
                _log_skipped_symlink(Path(entry.path))
                continue
            if is_dir:
                if depth < max_depth:
                    stack.append((entry.path, f"{prefix}{entry.name}/", depth + 1))
            elif is_file:
                yield entry.path, prefix + entry.name


def _log_skipped_symlink(link: Path) -> None:
    _logger.debug(
        "skipped symlink %s",
        link,
        extra={"event": "document_symlink", "document": str(link)},
    )


def _is_link(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_symlink()
    except OSError:
        return False


def _inside(path: Path, real_root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(real_root)
    except (OSError, RuntimeError):
        return False


def _read_path(path: str, readers: Mapping[str, Reader]) -> tuple[str, bool]:
    return _read_file(Path(path), readers)


def _read_file(path: Path, readers: Mapping[str, Reader]) -> tuple[str, bool]:
    """The file's text, and whether it holds one record per paragraph."""
    reader = _reader_for(path, readers)
    text = reader(path)
    if not isinstance(text, str):
        raise TypeError(
            f"reader for {path.suffix!r} returned {type(text).__name__}, expected str"
        )
    return text, _is_record_reader(reader)


def _reader_for(path: Path, readers: Mapping[str, Reader]) -> Reader:
    # A single file is read even without a registered reader, as plain text.
    return readers.get(path.suffix.lower(), read_text)


def _is_record_reader(reader: Reader) -> bool:
    # Identity, not hashing: custom readers may be unhashable callables.
    return any(reader is record_reader for record_reader in RECORD_READERS)


_RECORD_BREAK = re.compile(r"\n[^\S\n]*\n\s*")
_NON_SPACE = re.compile(r"\S")


def _clean_records(text: str) -> str:
    """Clean each ``key: value`` line on its own so markup in a value (e.g. ``<p>``)
    cannot turn into a paragraph break that splits its record."""
    records = []
    for record in _RECORD_BREAK.split(text):
        # Cleaning can expose a fence marker (e.g. "<b></b>```"), so escape after it.
        cleaned = map(clean_text, record.split("\n"))
        lines = [_escape_fence(line) for line in cleaned if line]
        if lines:
            records.append("\n".join(lines))
    return "\n\n".join(records)


def _whole_record_overlap(
    text: str,
    spans: list[tuple[int, int]],
    fits: Callable[[str, str], bool] | None = None,
) -> list[tuple[int, int]]:
    """Trim overlap that starts inside an earlier record forward to a record start.

    Overlap within one record (split because it exceeds chunk_size) is kept. With
    ``fits`` (token mode), a trimmed start that tokenizes over budget moves on to
    later record starts, then to no overlap; if none fits, the chunker's original
    span (already within budget) is kept.
    """
    starts = [0] + [match.end() for match in _RECORD_BREAK.finditer(text)]
    result = [spans[0]] if spans else []
    for (_, previous_end), (start, end) in zip(spans, spans[1:]):
        record = bisect_right(starts, start) - 1
        # New content begins at the first word after the previous chunk.
        word = _NON_SPACE.search(text, previous_end)
        content = word.start() if word else len(text)
        following = bisect_right(starts, content)
        # following - 1 == record: overlap and new content share one oversized record.
        if start < previous_end and starts[record] != start and following - 1 != record:
            candidates = [*starts[record + 1 : following], content]
            if fits is None:
                start = candidates[0]
            else:
                start = next(
                    (
                        candidate
                        for candidate in candidates
                        if fits(text[candidate:end], text[candidate:previous_end])
                    ),
                    start,
                )
        result.append((start, end))
    return result


def _frontmatter_text(values: dict[str, Any]) -> str:
    parts = []
    for key in _FRONTMATTER_TEXT_KEYS:
        value = values.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n\n".join(parts)


def _code_blocks(text: str) -> list[tuple[int, int, str]]:
    """``(content start, content end, language)`` of each fenced code block."""
    return _native_text_call(_core.code_blocks, text, context="code_blocks")


def _average_words(chunks: list[str], words: list[int] | None) -> float:
    """Mean ``str.split()`` word count, reusing the scorer's counts when available."""
    if not chunks:
        return 0.0
    if words is None:
        words = [len(chunk.split()) for chunk in chunks]
    return sum(words) / len(chunks)


def _attach_metadata(
    scored_chunks: list[Chunk], metadata: list[ChunkMetadata]
) -> list[Chunk]:
    if len(scored_chunks) != len(metadata):
        raise RuntimeError(
            f"scored chunk count ({len(scored_chunks)}) does not match metadata count ({len(metadata)})"
        )
    for chunk, chunk_metadata in zip(scored_chunks, metadata, strict=True):
        chunk.source_document = chunk_metadata.source_document
        chunk.chunk_index = chunk_metadata.chunk_index
        chunk.start_offset = chunk_metadata.start_offset
        chunk.end_offset = chunk_metadata.end_offset
        chunk.code_language = chunk_metadata.code_language

    return scored_chunks
