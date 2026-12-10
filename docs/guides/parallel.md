---
description: Process documents on several threads and run preembed pipelines from async code.
---

# Parallel and async

## Parallel documents

`Pipeline(max_workers=N)` (`--workers N` on the CLI) reads, cleans, and chunks up to `N` documents at a time in a thread pool, in both `run()` and `stream()`. The native clean and chunk calls release the GIL, so threads overlap. Dedupe and scoring stay sequential.

```python
from preembed import Pipeline

result = Pipeline(chunk_size=512, overlap=64, max_workers=4).run("docs/")
```

```bash
preembed check docs/ --workers 4
preembed export docs/ -o chunks.jsonl --workers 4
```

- Output is identical for every worker count: the same chunks, duplicates, warnings, `on_error` handling, and logs. Documents are handed back in document order, so progress callbacks are still called from the calling thread, in order.
- Small documents are grouped into jobs of up to eight documents (or about 64 KiB). At most `2 * max_workers` jobs are in flight at once, so memory for processed documents waiting to be consumed stays bounded.
- `max_workers=None` (the default) or `1` processes one document at a time. Other values must be a positive integer (`ValueError` below 1, `TypeError` for a non-integer).
- With more than one worker, custom `readers` and the `tokenizer` are called from several threads at once and must be thread-safe.
- `result.metrics.load_seconds`, `clean_seconds`, and `chunk_seconds` are summed over documents processed in parallel, so they can exceed the elapsed time.
- `max_workers` is saved by `to_config()` and `preembed config dump --workers N`.

### How much faster

On the 100 MiB synthetic corpus of the [scale benchmark](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#scale-and-memory) (one run each):

| workers | `run` seconds | `stream` seconds |
|---:|---:|---:|
| 1 | 1.76 | 1.97 |
| 2 | 1.42 | 1.56 |
| 4 | 1.40 | 1.42 |
| 8 | 1.59 | 1.61 |

Small documents are grouped into jobs, so two to four workers save about 20% end to end. Dedupe and scoring stay sequential, and Python-side work per document still holds the GIL, so more than 4 threads do not help. Measure on your own corpus with `result.metrics` before raising the count.

## Async

`Pipeline.arun()` and `Pipeline.astream()` are async versions of `run()` and `stream()`. They do the work in a worker thread (`asyncio.to_thread`), so the event loop keeps running; they take the same arguments and return the same results.

```python
import asyncio

from preembed import Pipeline


async def main() -> None:
    pipeline = Pipeline(chunk_size=128, overlap=16)

    result = await pipeline.arun("docs/")
    print(result.stats.total_chunks)

    async for batch in pipeline.astream("docs/", batch_size=2):
        print(len(batch.chunks), batch.warnings)


asyncio.run(main())
```

- `astream()` computes each batch in a worker thread and yields it to the event loop.
- To stop an `astream()` early, close it so its thread pool shuts down right away: wrap it in `contextlib.aclosing()` (`async with aclosing(pipeline.astream("docs/")) as batches:`) or `await batches.aclose()`. A bare `break` leaves cleanup to garbage collection.
- A `progress` callback passed to `arun()` or `astream()` is called from the worker thread, not the event loop thread. To update loop-bound state from it, use `loop.call_soon_threadsafe`.
- `max_workers` combines with both: the worker thread then uses its own thread pool for documents.
