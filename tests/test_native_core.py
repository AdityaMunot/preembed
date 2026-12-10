from __future__ import annotations

import time

from preembed import Pipeline, chunk_text, dedupe_chunks, score_chunks
from preembed import preembed_core


def test_word_chunking_of_fence_runs_is_linear():
    # Each chunk used to rescan every remaining word for "all fences", quadratic in a
    # run of fence tokens. Compare growth, not a fixed limit: 4x the input costs about
    # 4x when linear, 16x when quadratic.
    def best_time(n: int) -> float:
        text = "code " + "``` " * n
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            chunks = chunk_text(text, chunk_size=16, overlap=0)
            best = min(best, time.perf_counter() - started)
        assert chunks[0].startswith("code")
        return best

    small, large = best_time(20_000), best_time(80_000)
    assert large < 8 * small + 0.05


def test_dedupe_returns_the_callers_string_objects():
    first = "".join(["alpha beta gamma ", "delta"])
    duplicate = "".join(["alpha beta gamma ", "delta"])
    other = "".join(["epsilon ", "zeta"])

    result = dedupe_chunks([first, duplicate, other], return_stats=True)

    assert result.retained_chunks == [first, other]
    assert result.retained_chunks[0] is first
    assert result.retained_chunks[1] is other
    assert result.removed_chunks[0] is duplicate
    assert result.duplicate_metadata[0]["retained_chunk"] is first


def test_clean_rules_return_unchanged_text_itself():
    rules = preembed_core.CleanRuleSet([(r"Page \d+", "")])
    text = "".join(["no page ", "numbers here"])

    assert rules.apply(text) is text
    assert rules.apply("Page 2 of the book") == " of the book"


def test_score_chunks_batched_detects_cross_batch_duplicates():
    # Exceeds the 512-chunk native FFI batch size so pass 1 and pass 2 span multiple batches.
    chunks = [f"unique chunk number {i} with distinct words" for i in range(600)]
    chunks[599] = chunks[0]

    scored = score_chunks(chunks)

    assert len(scored) == 600
    assert "duplicate_likelihood" in scored[0].warnings
    assert "duplicate_likelihood" in scored[599].warnings
    assert all("duplicate_likelihood" not in c.warnings for c in scored[1:599])


def test_score_chunks_batched_only_empty_counts_cross_batch_punctuation():
    chunks = [f"unique chunk number {i} with distinct words" for i in range(600)]
    chunks[0] = "!!!"
    chunks[599] = "???"

    counts = preembed_core.DuplicateCounts(only_empty=True)
    rows = preembed_core.score_chunks(chunks, None, counts)

    assert len(rows) == 600
    assert "duplicate_likelihood" in rows[0][2]
    assert "duplicate_likelihood" in rows[599][2]
    assert all("duplicate_likelihood" not in row[2] for row in rows[1:599])


def test_pipeline_run_batched_dedupe_matches_across_batches(tmp_path):
    # > 512 chunks so Pipeline.run() spans multiple DedupeIndex.add batches.
    for i in range(550):
        (tmp_path / f"doc_{i:04d}.txt").write_text(f"unique document body {i} alpha")
    # Duplicate doc_0000 after the 512-chunk boundary.
    (tmp_path / "doc_0550.txt").write_text("unique document body 0 alpha")

    result = Pipeline(chunk_size=16, overlap=0).run(str(tmp_path))

    assert len(result.chunks) == 550
    assert len(result.duplicates) == 1
    assert result.duplicates[0].removed.source_document == "doc_0550.txt"
    assert result.duplicates[0].kept.source_document == "doc_0000.txt"
