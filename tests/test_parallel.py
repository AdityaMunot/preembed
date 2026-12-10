import asyncio
import contextlib
import logging
import threading
import time
from dataclasses import replace

import pytest
from preembed import Pipeline, PipelineResult, clear_score_rules, register_score_rule
from preembed.cli import main

TEXT = "Vector databases store embeddings for semantic search. " * 30
BAD = "d3.md"


def _corpus(root):
    root.mkdir(exist_ok=True)
    for i in range(8):
        words = " ".join(f"topic{i}word{j}" for j in range(120))
        (root / f"d{i}.md").write_text(f"Document {i}. {words}")
    # Exact copies of d1 in later documents, so dedupe crosses documents and batches.
    (root / "d5.md").write_text((root / "d1.md").read_text())
    (root / "d7.md").write_text((root / "d1.md").read_text())
    (root / "notes.bin").write_bytes(b"\x00")
    return str(root)


def _slow_reader(path):
    # Later documents finish first, so completion order differs from input order.
    time.sleep(0.002 * (9 - int(path.stem[1:])))
    if path.name == BAD:
        raise PermissionError(13, "Permission denied")
    return path.read_text()


def _pipeline(**kwargs):
    return Pipeline(
        chunk_size=40,
        overlap=5,
        on_error="collect",
        readers={".md": _slow_reader},
        **kwargs,
    )


def _comparable(result: PipelineResult) -> PipelineResult:
    # Timings vary run to run; everything else must match exactly.
    metrics = replace(
        result.metrics,
        load_seconds=0.0,
        clean_seconds=0.0,
        chunk_seconds=0.0,
        dedupe_seconds=0.0,
        score_seconds=0.0,
        wall_seconds=0.0,
    )
    return replace(result, metrics=metrics)


def _log_lines(caplog):
    # The summary record reports timings, which vary run to run.
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if getattr(r, "event", None) != "pipeline_finished"
    ]


def test_parallel_run_matches_sequential(tmp_path, caplog):
    source = _corpus(tmp_path)
    caplog.set_level(logging.DEBUG, logger="preembed")
    expected = _comparable(_pipeline().run(source))
    sequential_logs = _log_lines(caplog)

    for _ in range(3):
        caplog.clear()
        assert _comparable(_pipeline(max_workers=4).run(source)) == expected
        assert _log_lines(caplog) == sequential_logs
    assert expected.duplicates and expected.errors
    assert any(w.startswith("skipped_unsupported_files") for w in expected.warnings)
    assert any(w.startswith("skipped_failed_documents") for w in expected.warnings)


def test_parallel_stream_matches_sequential(tmp_path):
    source = _corpus(tmp_path)
    expected = [_comparable(r) for r in _pipeline().stream(source, batch_size=3)]

    for _ in range(3):
        results = _pipeline(max_workers=3).stream(source, batch_size=3)
        assert [_comparable(r) for r in results] == expected
    removed = {d.removed.source_document for r in expected for d in r.duplicates}
    assert removed == {"d5.md", "d7.md"}
    assert [e.name for r in expected for e in r.errors] == [BAD]


def test_parallel_progress_is_ordered_on_calling_thread(tmp_path):
    source = _corpus(tmp_path)
    calls = []

    def progress(stage, current, total):
        calls.append((threading.current_thread(), stage, current, total))

    _pipeline().run(source, progress=progress)
    sequential = [call[1:] for call in calls]
    calls.clear()
    _pipeline(max_workers=4).run(source, progress=progress)

    assert [call[1:] for call in calls] == sequential
    assert {call[0] for call in calls} == {threading.current_thread()}


def test_parallel_raise_reports_first_failing_document(tmp_path):
    source = _corpus(tmp_path)
    with pytest.raises(PermissionError):
        Pipeline(readers={".md": _slow_reader}, max_workers=4).run(source)


def test_workers_process_documents_concurrently(tmp_path):
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(f"{name} {TEXT}")
    # Both reads must be in flight at once to pass the barrier.
    barrier = threading.Barrier(2, timeout=5)

    def read(path):
        barrier.wait()
        return path.read_text()

    result = Pipeline(readers={".md": read}, max_workers=2).run(str(tmp_path))
    assert {m.source_document for m in result.chunk_metadata} == {"a.md", "b.md"}


@pytest.mark.parametrize(
    ("value", "error"),
    [(0, ValueError), (-2, ValueError), (2.0, TypeError), (True, TypeError)],
)
def test_invalid_max_workers_is_rejected(value, error):
    with pytest.raises(error, match="max_workers"):
        Pipeline(max_workers=value).run("text")


def test_cli_workers_flag(tmp_path):
    source = _corpus(tmp_path / "docs")
    outputs = [tmp_path / "one.jsonl", tmp_path / "four.jsonl"]
    assert main(["export", source, "--output", str(outputs[0])]) == 0
    assert main(["export", source, "--output", str(outputs[1]), "--workers", "4"]) == 0
    assert outputs[0].read_text() == outputs[1].read_text()
    assert main(["export", source, "--workers", "0"]) == 2


def test_arun_does_not_block_event_loop(tmp_path):
    (tmp_path / "a.md").write_text(TEXT)
    ticked = threading.Event()

    def read(path):
        # Only an event loop that keeps running while arun works can set this.
        assert ticked.wait(5)
        return path.read_text()

    pipeline = Pipeline(readers={".md": read})

    async def tick():
        await asyncio.sleep(0)
        ticked.set()

    async def main_coroutine():
        return await asyncio.gather(pipeline.arun(str(tmp_path)), tick())

    result, _ = asyncio.run(main_coroutine())
    assert _comparable(result) == _comparable(pipeline.run(str(tmp_path)))


def test_astream_matches_stream(tmp_path):
    source = _corpus(tmp_path)
    pipeline = _pipeline(max_workers=2)

    async def collect():
        return [r async for r in pipeline.astream(source, batch_size=3)]

    results = asyncio.run(collect())
    expected = list(pipeline.stream(source, batch_size=3))
    assert [_comparable(r) for r in results] == [_comparable(r) for r in expected]


def test_arun_keeps_event_loop_responsive_during_score_rules():
    # Unicode classes across many patterns make the native RegexSet scan slow.
    for letter in "abcdefghijklmnopqrstuvwxyz":
        register_score_rule(rf"\b\w*{letter}\w*\d{{3}}\b", -0.01)
    words = " ".join(f"w{i % 5000}" for i in range(40_000))
    pipeline = Pipeline(clean=False, dedupe=False, chunk_size=500, overlap=0)

    async def measure():
        gaps: list[float] = []
        task = asyncio.create_task(pipeline.arun(words))
        last = time.perf_counter()
        while not task.done():
            await asyncio.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
        return await task, max(gaps)

    try:
        result, longest_gap = asyncio.run(measure())
    finally:
        clear_score_rules()
    # Holding the GIL for the scan would stall the loop for about the whole scoring.
    assert result.metrics.score_seconds > 0.05
    assert longest_gap < result.metrics.score_seconds / 2


def test_small_documents_are_processed_in_groups(tmp_path):
    for i in range(32):
        (tmp_path / f"d{i:02}.md").write_text(f"Document {i}. {TEXT}")
    threads = {}

    def read(path):
        threads[path.name] = threading.current_thread()
        time.sleep(0.001)
        return path.read_text()

    result = Pipeline(readers={".md": read}, max_workers=2).run(str(tmp_path))

    # 32 tiny documents over 2 workers: jobs of 8 consecutive documents, one thread
    # each, still spread over every worker.
    names = sorted(threads)
    groups = [{threads[n] for n in names[i : i + 8]} for i in range(0, 32, 8)]
    assert all(len(group) == 1 for group in groups)
    assert len(set().union(*groups)) == 2
    assert result.stats.total_documents == 32


@pytest.fixture
def stream_pools(monkeypatch):
    """Every thread pool the pipeline creates, in creation order."""
    import concurrent.futures

    import preembed.pipeline as pipeline_module

    # Strong references: shutdown must not depend on the pool being collected.
    pools = []

    class RecordingPool(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pools.append(self)

    monkeypatch.setattr(pipeline_module, "ThreadPoolExecutor", RecordingPool)
    return pools


def test_stream_reuses_one_thread_pool_and_shuts_it_down(tmp_path, stream_pools):
    source = _corpus(tmp_path)
    pools = stream_pools
    results = list(_pipeline(max_workers=2).stream(source, batch_size=3))
    assert len(results) == 3
    assert len(pools) == 1 and pools[0]._shutdown

    batches = _pipeline(max_workers=2).stream(source, batch_size=3)
    next(batches)
    assert not pools[1]._shutdown
    batches.close()

    assert pools[1]._shutdown
    assert not any(thread.is_alive() for thread in pools[1]._threads)


def test_astream_closes_the_stream_when_the_consumer_breaks(tmp_path, stream_pools):
    source = _corpus(tmp_path)

    async def first_batch():
        stream = _pipeline(max_workers=2).astream(source, batch_size=3)
        async with contextlib.aclosing(stream) as batches:
            async for _ in batches:
                break
        return stream_pools[0]._shutdown

    assert asyncio.run(first_batch())


def test_astream_closes_the_stream_when_cancelled_mid_batch(tmp_path, stream_pools):
    source = _corpus(tmp_path)
    reading, release = threading.Event(), threading.Event()

    def reader(path):
        if path.name == "d4.md":
            reading.set()
            release.wait(10)
        return path.read_text()

    pipeline = Pipeline(
        chunk_size=40, overlap=5, readers={".md": reader}, max_workers=2
    )

    async def consume():
        async for _ in pipeline.astream(source, batch_size=3):
            pass

    async def cancel_during_second_batch():
        task = asyncio.create_task(consume())
        while not reading.is_set():
            await asyncio.sleep(0.001)
        task.cancel()
        # The batch finishes after the cancellation; the stream must still close.
        asyncio.get_running_loop().call_later(0.05, release.set)
        with pytest.raises(asyncio.CancelledError):
            await task
        return stream_pools[0]._shutdown

    assert asyncio.run(cancel_during_second_batch())


def test_raise_stops_the_failing_group_at_the_failure(tmp_path):
    for i in range(32):
        (tmp_path / f"d{i:02}.md").write_text(f"Document {i}. {TEXT}")
    read = []

    def reader(path):
        read.append(path.name)
        if path.name == "d00.md":
            raise PermissionError(13, "Permission denied")
        return path.read_text()

    with pytest.raises(PermissionError):
        Pipeline(readers={".md": reader}, max_workers=2).run(str(tmp_path))

    # d00-d07 form one job; the documents after the failure in it are not read.
    assert not set(read) & {f"d{i:02}.md" for i in range(1, 8)}
