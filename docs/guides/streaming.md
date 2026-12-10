---
description: Process corpora larger than memory batch by batch with Pipeline.stream while removing duplicates across batches.
---

# Large corpora

`Pipeline.run()` holds the whole corpus in memory. For large folders, `Pipeline.stream(source, batch_size=50)` yields one `PipelineResult` per batch of documents:

```python
import json
from preembed import Pipeline

with open("chunks.jsonl", "w", encoding="utf-8") as out:
    for batch in Pipeline(chunk_size=512, overlap=64).stream("docs/", batch_size=100):
        for chunk in batch.scored_chunks:
            out.write(json.dumps({"text": chunk.text, "source": chunk.source_document, "score": chunk.score}) + "\n")
```

- `source` must be an existing file or folder path (`FileNotFoundError` if it does not exist, `ValueError` for `""`); `batch_size` must be positive.
- Exact, formatting-only, and near duplicates are removed across batches as well as within one, so a stream keeps exactly the chunks `run()` keeps. A batch whose chunks were all duplicates is yielded empty with the warning `all_chunks_duplicate`.
- With a `keep` policy, preferred files are processed first, so batches follow the policy's order rather than path order.
- Each result's `stats`, `metrics`, `duplicates`, `superseded`, and `errors` cover its batch. Warnings about the whole run (such as `skipped_unsupported_files`) come with the first batch.
- Memory is not flat: with dedupe on, the native dedupe index grows with the unique content kept (about 16.5 bytes per retained shingle, roughly one per word, including posting lists, frequency counters and hash tables), while duplicates add almost nothing. Each file is also read whole. In [the scale benchmark](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#scale-and-memory), peak RSS for a 1,024 MiB synthetic corpus was 1,612 MiB for `stream()` against 2,958 MiB for `run()`. With `near_duplicates=False` (`--no-near-dupes`) or `dedupe=False` (`--no-dedupe`), `stream()` stays near flat: about 40 to 48 MiB at 100 MiB, against 226 MiB with near-duplicates on.

To speed up reading, cleaning, and chunking, combine `stream()` with `max_workers`, or use `astream()` from async code; see [Parallel and async](parallel.md).

`preembed export` streams the same way, so it is the simplest way to process a large corpus from the command line:

```bash
preembed export docs/ -o chunks.jsonl --min-score 0.5
```
