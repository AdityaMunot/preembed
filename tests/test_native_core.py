from __future__ import annotations

import time

from preembed import chunk_text, dedupe_chunks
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
