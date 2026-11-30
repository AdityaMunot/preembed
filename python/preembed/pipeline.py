"""Pipeline orchestration for preembed."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .text import chunk_spans, clean_text, dedupe_chunks, score_chunks
from .types import Chunk, ChunkMetadata, PipelineResult, PipelineStats, Tokenizer

ProgressCallback = Callable[[str, int, int], None]  # (stage, current, total)

_MAX_FOLDER_DEPTH = 8
_SUPPORTED_SUFFIXES = frozenset(
    {
        "",
        ".txt",
        ".text",
        ".md",
        ".markdown",
        ".mdx",
        ".rst",
        ".adoc",
        ".asciidoc",
        ".org",
        ".tex",
        ".html",
        ".htm",
        ".xhtml",
        ".log",
        ".json",
        ".csv",
        ".tsv",
    }
)
_SKIPPED_SUFFIX_EXAMPLES = 5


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

        documents, skipped = _load_documents(source)
        warnings: list[str] = _skipped_warnings(skipped)
        all_chunks: list[str] = []
        all_metadata: list[ChunkMetadata] = []

        for doc_index, document in enumerate(documents):
            if progress:
                progress("clean", doc_index + 1, len(documents))
            chunks, metadata = self._chunk(document.name, self._prepare(document.text))
            all_chunks.extend(chunks)
            all_metadata.extend(metadata)

        duplicate_ratio = 0.0
        if self.dedupe:
            if progress:
                progress("dedupe", 0, 1)
            dedupe_result = dedupe_chunks(all_chunks, return_stats=True)
            all_metadata = [all_metadata[i] for i in dedupe_result.retained_indices]
            all_chunks = dedupe_result.retained_chunks
            duplicate_ratio = dedupe_result.duplicate_ratio

        if progress:
            progress("score", 0, 1)
        scored_chunks = (
            _attach_metadata(self._score(all_chunks), all_metadata)
            if self.score
            else []
        )
        low_quality_count = sum(
            1
            for chunk in scored_chunks
            if chunk.score is not None and chunk.score < 0.5
        )
        average_chunk_size = (
            sum(len(chunk.split()) for chunk in all_chunks) / len(all_chunks)
            if all_chunks
            else 0.0
        )

        stats = PipelineStats(
            total_documents=len(documents),
            total_chunks=len(all_chunks),
            average_chunk_size=average_chunk_size,
            duplicate_ratio=duplicate_ratio,
            low_quality_chunk_count=low_quality_count,
        )

        if not all_chunks:
            warnings.append("no_chunks_created")

        return PipelineResult(
            chunks=all_chunks,
            scored_chunks=scored_chunks,
            stats=stats,
            chunk_metadata=all_metadata,
            warnings=warnings,
        )

    def stream(
        self,
        source: str,
        *,
        batch_size: int = 50,
        progress: ProgressCallback | None = None,
    ) -> Iterator[PipelineResult]:
        """Yield PipelineResult per document batch. Memory-efficient for large corpora."""
        if not isinstance(source, str):
            raise TypeError("Pipeline.stream() expects a path string")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        self._validate_config()

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"source path does not exist: {source}")
        skipped: Counter[str] = Counter()
        if path.is_file():
            file_list = [path]
        elif path.is_dir():
            file_list, skipped = _list_folder(path)
        else:
            raise ValueError("Pipeline.stream() requires a file or directory path")

        total_files = len(file_list)
        seen_raw: set[bytes] = set()
        seen_norm: set[bytes] = set()
        # Reported on the first yielded batch, or alone if no batch produces chunks.
        pending_warnings = _skipped_warnings(skipped)

        for batch_start in range(0, total_files, batch_size):
            batch_files = file_list[batch_start : batch_start + batch_size]
            batch_chunks: list[str] = []
            batch_metadata: list[ChunkMetadata] = []

            for i, file_path in enumerate(batch_files):
                if progress:
                    progress("clean", batch_start + i + 1, total_files)
                doc_name = (
                    file_path.relative_to(path).as_posix()
                    if path.is_dir()
                    else file_path.name
                )
                text = _read_text_file(file_path)
                chunks, metadata = self._chunk(doc_name, self._prepare(text))
                batch_chunks.extend(chunks)
                batch_metadata.extend(metadata)

            produced_count = len(batch_chunks)

            # Cross-batch dedupe: filter exact and normalized duplicates from prior batches.
            if self.dedupe and (seen_raw or seen_norm):
                filtered_chunks = []
                filtered_metadata = []
                for chunk, meta in zip(batch_chunks, batch_metadata):
                    raw_h = _content_hash(chunk)
                    norm_h = _normalized_hash(chunk)
                    if raw_h not in seen_raw and norm_h not in seen_norm:
                        filtered_chunks.append(chunk)
                        filtered_metadata.append(meta)
                batch_chunks = filtered_chunks
                batch_metadata = filtered_metadata

            # Record ALL batch chunks before within-batch dedupe so removed duplicates
            # are also tracked for cross-batch filtering in subsequent batches.
            if self.dedupe:
                for chunk in batch_chunks:
                    seen_raw.add(_content_hash(chunk))
                    seen_norm.add(_normalized_hash(chunk))

            # Within-batch dedupe via Rust.
            if self.dedupe and batch_chunks:
                batch_num = batch_start // batch_size + 1
                total_batches = -(-total_files // batch_size)
                if progress:
                    progress("dedupe", batch_num, total_batches)
                dedupe_result = dedupe_chunks(batch_chunks, return_stats=True)
                batch_metadata = [
                    batch_metadata[i] for i in dedupe_result.retained_indices
                ]
                batch_chunks = dedupe_result.retained_chunks

            if produced_count == 0:
                continue

            # Ratio covers both cross-batch and within-batch removals.
            duplicate_ratio = (produced_count - len(batch_chunks)) / produced_count
            batch_warnings = [] if batch_chunks else ["all_chunks_duplicate"]
            batch_warnings = pending_warnings + batch_warnings
            pending_warnings = []

            batch_num = batch_start // batch_size + 1
            total_batches = -(-total_files // batch_size)
            if progress:
                progress("score", batch_num, total_batches)
            scored_chunks = (
                _attach_metadata(self._score(batch_chunks), batch_metadata)
                if self.score
                else []
            )
            low_quality_count = sum(
                1 for c in scored_chunks if c.score is not None and c.score < 0.5
            )
            average_chunk_size = (
                sum(len(c.split()) for c in batch_chunks) / len(batch_chunks)
                if batch_chunks
                else 0.0
            )

            yield PipelineResult(
                chunks=batch_chunks,
                scored_chunks=scored_chunks,
                stats=PipelineStats(
                    total_documents=len(batch_files),
                    total_chunks=len(batch_chunks),
                    average_chunk_size=average_chunk_size,
                    duplicate_ratio=duplicate_ratio,
                    low_quality_chunk_count=low_quality_count,
                ),
                chunk_metadata=batch_metadata,
                warnings=batch_warnings,
            )

        if pending_warnings:
            yield PipelineResult(
                chunks=[],
                scored_chunks=[],
                stats=PipelineStats(
                    total_documents=0,
                    total_chunks=0,
                    average_chunk_size=0.0,
                    duplicate_ratio=0.0,
                    low_quality_chunk_count=0,
                ),
                chunk_metadata=[],
                warnings=pending_warnings,
            )

    def _prepare(self, text: str) -> str:
        # Keep line structure so chunk_text can split on headings, paragraphs, and code fences.
        return clean_text(text, preserve_structure=True) if self.clean else text

    def _chunk(
        self, source_document: str, text: str
    ) -> tuple[list[str], list[ChunkMetadata]]:
        # Offsets come straight from the chunker, so they are exact by construction.
        spans = chunk_spans(
            text,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
            mode="word" if self.tokenizer is None else "token",
            tokenizer=self.tokenizer,
        )
        chunks = [text[start:end] for start, end in spans]
        metadata = [
            ChunkMetadata(source_document, index, start, end)
            for index, (start, end) in enumerate(spans)
        ]
        return chunks, metadata

    def _score(self, chunks: list[str]) -> list[Chunk]:
        return score_chunks(chunks, tokenizer=self.tokenizer)

    def _validate_config(self) -> None:
        if self.tokenizer is not None and not callable(self.tokenizer):
            raise TypeError("tokenizer must be callable")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if self.overlap < 0:
            raise ValueError("overlap must be greater than or equal to 0")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")


@dataclass(slots=True)
class _Document:
    name: str
    text: str


def _load_documents(source: str) -> tuple[list[_Document], Counter[str]]:
    path = Path(source)

    if path.exists() and path.is_file():
        return [_Document(name=path.name, text=_read_text_file(path))], Counter()

    if path.exists() and path.is_dir():
        files, skipped = _list_folder(path)
        documents = [
            _Document(
                name=file.relative_to(path).as_posix(), text=_read_text_file(file)
            )
            for file in files
        ]
        return documents, skipped

    return [_Document(name="<text>", text=source)], Counter()


def _list_folder(root: Path) -> tuple[list[Path], Counter[str]]:
    """Supported files under root, plus a count of skipped files by suffix."""
    files: list[Path] = []
    skipped: Counter[str] = Counter()
    for file in _iter_files(root, max_depth=_MAX_FOLDER_DEPTH):
        if _is_supported_text_file(file):
            files.append(file)
        else:
            skipped[file.suffix.lower()] += 1
    return sorted(files), skipped


def _skipped_warnings(skipped: Counter[str]) -> list[str]:
    if not skipped:
        return []
    examples = ", ".join(
        f"{suffix}={count}"
        for suffix, count in skipped.most_common(_SKIPPED_SUFFIX_EXAMPLES)
    )
    return [f"skipped_unsupported_files: {skipped.total()} ({examples})"]


def _iter_files(root: Path, *, max_depth: int):
    # Bounded BFS that skips hidden files/dirs to avoid scanning caches and dotfolders.
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(current.iterdir())
        except (PermissionError, OSError):
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if depth < max_depth:
                    stack.append((entry, depth + 1))
            elif entry.is_file():
                yield entry


def _read_text_file(path: Path) -> str:
    # Fall back to lossy UTF-8 decoding so a single non-UTF-8 file does not fail a folder run.
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")


def _is_supported_text_file(path: Path) -> bool:
    return path.suffix.lower() in _SUPPORTED_SUFFIXES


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

    return scored_chunks


def _content_hash(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _normalized_hash(text: str) -> bytes:
    normalized = " ".join(text.casefold().split())
    return hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).digest()
