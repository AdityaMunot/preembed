"""Tests for Pipeline.stream() batched iteration."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from preembed import Pipeline

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"


def test_stream_yields_all_documents(tmp_path: Path):
    for i in range(7):
        (tmp_path / f"doc{i}.txt").write_text(
            f"Document {i} content " * 30, encoding="utf-8"
        )

    batches = list(
        Pipeline(chunk_size=64, overlap=8).stream(str(tmp_path), batch_size=3)
    )

    assert len(batches) == 3  # 3 + 3 + 1
    total_docs = sum(b.stats.total_documents for b in batches)
    assert total_docs == 7


def test_stream_cross_batch_dedupe(tmp_path: Path):
    content = "Identical content across all files for dedup testing " * 20
    for i in range(4):
        (tmp_path / f"dup{i}.txt").write_text(content, encoding="utf-8")

    batches = list(
        Pipeline(chunk_size=64, overlap=8).stream(str(tmp_path), batch_size=2)
    )

    assert len(batches) >= 1
    first_chunks = batches[0].stats.total_chunks
    assert first_chunks > 0
    total_chunks = sum(b.stats.total_chunks for b in batches)
    assert total_chunks == first_chunks  # second batch fully deduped


def test_stream_cross_batch_normalized_dedupe(tmp_path: Path):
    for i in range(4):
        text = (
            ("Hello  World  Test  Content " * 20)
            if i % 2 == 0
            else ("hello world test content " * 20)
        )
        (tmp_path / f"norm{i}.txt").write_text(text, encoding="utf-8")

    batches = list(
        Pipeline(chunk_size=64, overlap=8).stream(str(tmp_path), batch_size=2)
    )

    first_chunks = batches[0].stats.total_chunks
    total_chunks = sum(b.stats.total_chunks for b in batches)
    assert total_chunks == first_chunks


def test_stream_with_progress(tmp_path: Path):
    for i in range(3):
        (tmp_path / f"doc{i}.txt").write_text(
            f"Content for doc {i} " * 20, encoding="utf-8"
        )

    stages = []
    for _ in Pipeline().stream(
        str(tmp_path), batch_size=2, progress=lambda s, c, t: stages.append(s)
    ):
        pass

    assert "clean" in stages
    assert "dedupe" in stages
    assert "score" in stages


def test_stream_single_batch_matches_run(tmp_path: Path):
    for i in range(3):
        (tmp_path / f"doc{i}.txt").write_text(
            f"Unique content {i} for comparison " * 20, encoding="utf-8"
        )

    pipe = Pipeline(chunk_size=128, overlap=16)
    run_result = pipe.run(str(tmp_path))
    stream_batches = list(pipe.stream(str(tmp_path), batch_size=100))

    assert len(stream_batches) == 1
    assert stream_batches[0].stats.total_chunks == run_result.stats.total_chunks
    assert stream_batches[0].chunks == run_result.chunks


def test_stream_batch_size_validation():
    with pytest.raises(ValueError):
        list(Pipeline().stream("test", batch_size=0))


def test_stream_empty_dir(tmp_path: Path):
    batches = list(Pipeline().stream(str(tmp_path)))
    assert batches == []


def test_stream_nonexistent_path():
    with pytest.raises(FileNotFoundError):
        list(Pipeline().stream("/nonexistent/path/that/does/not/exist"))


def test_stream_rejects_empty_path_instead_of_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "doc.md").write_text("A document in the working directory.")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="requires a file or directory path"):
        list(Pipeline().stream(""))


def test_stream_single_file(tmp_path: Path):
    f = tmp_path / "single.txt"
    f.write_text("Single file content for streaming " * 20, encoding="utf-8")

    batches = list(Pipeline(chunk_size=64, overlap=8).stream(str(f)))
    assert len(batches) == 1
    assert batches[0].stats.total_documents == 1
    assert batches[0].stats.total_chunks > 0


def test_stream_all_empty_files(tmp_path: Path):
    for i in range(3):
        (tmp_path / f"empty{i}.txt").write_text("", encoding="utf-8")

    batches = list(Pipeline().stream(str(tmp_path), batch_size=2))
    assert batches == []


def test_stream_reports_batches_removed_by_cross_batch_dedupe(tmp_path: Path):
    content = "identical content for every file in the corpus " * 40
    for i in range(4):
        (tmp_path / f"dup{i}.txt").write_text(content, encoding="utf-8")

    batches = list(
        Pipeline(chunk_size=64, overlap=8).stream(str(tmp_path), batch_size=2)
    )

    assert sum(b.stats.total_documents for b in batches) == 4
    assert batches[1].chunks == []
    assert batches[1].stats.duplicate_ratio == 1.0
    assert batches[1].warnings == ["all_chunks_duplicate"]


def test_stream_removes_near_duplicates_across_batches(tmp_path: Path):
    words = [f"word{i}" for i in range(60)]
    original = " ".join(words)
    perturbed = " ".join(words[:-1] + ["changed"])
    (tmp_path / "a.txt").write_text(original, encoding="utf-8")
    (tmp_path / "b.txt").write_text(perturbed, encoding="utf-8")

    batches = list(Pipeline(chunk_size=200).stream(str(tmp_path), batch_size=1))

    assert [b.stats.total_chunks for b in batches] == [1, 0]
    (duplicate,) = batches[1].duplicates
    assert duplicate.kind == "near_duplicate"
    assert 0.9 <= duplicate.similarity < 1.0
    assert duplicate.removed.source_document == "b.txt"
    assert duplicate.kept.source_document == "a.txt"
    assert batches[1].warnings == ["all_chunks_duplicate"]


@pytest.mark.parametrize("batch_size", [1, 3, 7, 50])
def test_stream_matches_run_on_corpus_with_duplicates(tmp_path: Path, batch_size: int):
    sys.path.insert(0, str(BENCH_DIR))
    try:
        corpus = importlib.import_module("corpus")
    finally:
        sys.path.remove(str(BENCH_DIR))
    corpus.write_corpus(corpus.generate_corpus(60, duplicate_rate=0.4), tmp_path)
    note = "Rotate the signing keys every quarter and record each rotation."
    (tmp_path / "zz_note.txt").write_text(note, encoding="utf-8")
    (tmp_path / "zz_note_shouted.txt").write_text(note.upper(), encoding="utf-8")
    pipeline = Pipeline(chunk_size=96, overlap=16)

    expected = pipeline.run(str(tmp_path))
    batches = list(pipeline.stream(str(tmp_path), batch_size=batch_size))

    def describe(result):
        return [(d.kind, d.similarity, d.removed, d.kept) for d in result.duplicates]

    assert {d.kind for d in expected.duplicates} == {
        "exact",
        "normalized",
        "near_duplicate",
    }
    assert [c for b in batches for c in b.chunks] == expected.chunks
    assert [m for b in batches for m in b.chunk_metadata] == expected.chunk_metadata
    assert [d for b in batches for d in describe(b)] == describe(expected)


# The empty file sorts first (counted on a later batch) or last (trailing result).
@pytest.mark.parametrize("empty", ["a.txt", "z.txt"])
def test_stream_counts_empty_documents_like_run(tmp_path: Path, empty: str):
    (tmp_path / "m.txt").write_text("Real content here. " * 20, encoding="utf-8")
    (tmp_path / empty).write_text("", encoding="utf-8")
    pipeline = Pipeline(chunk_size=64, overlap=8)
    batches = list(pipeline.stream(str(tmp_path), batch_size=1))
    assert pipeline.run(str(tmp_path)).stats.total_documents == 2
    assert sum(b.stats.total_documents for b in batches) == 2


def _flagged(chunks) -> list[bool]:
    return ["duplicate_likelihood" in chunk.warnings for chunk in chunks]


def test_stream_without_dedupe_flags_repeats_of_earlier_batches(tmp_path: Path):
    text = "Shared paragraph that two files repeat word for word. " * 10
    (tmp_path / "a.txt").write_text(text, encoding="utf-8")
    (tmp_path / "b.txt").write_text(text, encoding="utf-8")
    pipeline = Pipeline(dedupe=False)

    batches = list(pipeline.stream(str(tmp_path), batch_size=1))
    streamed = [chunk for batch in batches for chunk in batch.scored_chunks]

    assert _flagged(pipeline.run(str(tmp_path)).scored_chunks) == [True, True]
    # The first copy was yielded before the second was read, so only the repeat is flagged.
    assert _flagged(streamed) == [False, True]


@pytest.mark.parametrize(
    ("stream", "expected"), [(False, [True, True]), (True, [False, True])]
)
def test_chunks_without_words_are_still_flagged_after_dedupe(
    tmp_path: Path, stream: bool, expected: list[bool]
):
    # Dedupe does not key chunks that normalize to empty text, so both stay and repeat.
    (tmp_path / "a.txt").write_text("* * *", encoding="utf-8")
    (tmp_path / "b.txt").write_text("- - -", encoding="utf-8")
    pipeline = Pipeline()

    if stream:
        batches = pipeline.stream(str(tmp_path), batch_size=1)
        scored = [chunk for batch in batches for chunk in batch.scored_chunks]
    else:
        scored = pipeline.run(str(tmp_path)).scored_chunks

    assert _flagged(scored) == expected


def test_stream_reports_kept_chunk_metadata_of_earlier_batches(tmp_path: Path):
    prose = " ".join(f"Prose word{i} about vectors." for i in range(40))
    code = "\n".join(f"value_{i} = compute({i})" for i in range(40))
    text = f"Setup notes.\n\n```python\n{code}\n```\n\nClosing remarks here."
    (tmp_path / "a.md").write_text(prose, encoding="utf-8")
    for name in ("b.md", "c.md"):
        (tmp_path / name).write_text(text, encoding="utf-8")

    batches = list(
        Pipeline(chunk_size=64, overlap=0).stream(str(tmp_path), batch_size=1)
    )

    retained = [m for b in batches for m in b.chunk_metadata]
    assert {m.source_document for m in retained} == {"a.md", "b.md"}
    assert any(m.code_language == "python" for m in retained)
    duplicates = batches[2].duplicates
    assert [d.removed.source_document for d in duplicates] == ["c.md"] * len(
        batches[1].chunk_metadata
    )
    assert [d.kept for d in duplicates] == batches[1].chunk_metadata
