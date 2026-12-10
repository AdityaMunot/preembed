---
description: Inspect a preembed run with stats, warnings, JSON, Markdown and HTML reports, stage metrics, progress callbacks and logs.
---

# Observability

## Stats and warnings

`PipelineResult.stats` (`PipelineStats`) has `total_documents`, `total_chunks`, `average_chunk_size` (words), `duplicate_ratio`, and `low_quality_chunk_count` (score below 0.5). `PipelineResult.warnings` lists run-level warnings such as `skipped_unsupported_files`, `skipped_failed_documents`, `keep_policy_unreliable`, and `no_chunks_created`.

## Reports

```python
result.save_report("report.html")  # also .json (default) or .md
```

The HTML report is a standalone dashboard with score and chunk size histograms, a duplicate-removal breakdown, and a per-document table, with no JavaScript or external assets. On the CLI: `preembed check docs/ --report report.html`; `--format json` prints the summary as JSON.

## Metrics

`result.metrics` (`PipelineMetrics`) reports where the run spent its time and the shape of its output:

| Field | Meaning |
|---|---|
| `load_seconds`, `clean_seconds`, `chunk_seconds`, `dedupe_seconds`, `score_seconds` | seconds per stage; load, clean, and chunk are summed per document, so with `max_workers` they can exceed elapsed time; `total_seconds` sums the stages |
| `wall_seconds` | elapsed seconds end to end (per batch for `stream()`), including work outside the stages; used by the log summary and `preembed check` |
| `input_documents` | documents found, including superseded and failed ones |
| `output_chunks` | chunks kept |
| `dedupe_removal_rate` | share of produced chunks that dedupe removed |
| `chunk_chars_min`, `chunk_chars_p50`, `chunk_chars_p95`, `chunk_chars_max`, `chunk_chars_mean` | kept chunk sizes in characters |

For `Pipeline.stream()`, each result's metrics cover its own batch. With `max_workers` above 1, load, clean, and chunk seconds are summed over documents processed in parallel, so they can exceed the elapsed time. `preembed check` prints the timings and size distribution.

## Progress

`run()` and `stream()` take a `progress` callback, called as `progress(stage, current, total)` with stages `"clean"`, `"dedupe"`, and `"score"`. If the callback also accepts the keyword arguments `elapsed` and `remaining`, it gets seconds since the start and an estimate of the seconds left (`None` while unknown, `0.0` at the end). Callbacks are called from the calling thread, even with `max_workers`; with `arun()` and `astream()` they are called from the worker thread:

```python
from preembed import Pipeline


def report(stage: str, current: int, total: int, *, elapsed: float, remaining: float | None) -> None:
    print(f"{stage} {current}/{total} after {elapsed:.1f}s, eta {remaining}")

Pipeline().run("docs/", progress=report)
```

For a progress bar, install the extra (`pip install "preembed[progress]"`) and use `tqdm_progress()`, which forwards its keyword arguments to `tqdm.tqdm`:

```python
from preembed import Pipeline
from preembed.progress import tqdm_progress

with tqdm_progress(leave=False) as bar:
    result = Pipeline().run("docs/", progress=bar)
```

## Logging

preembed logs to the `preembed` logger with structured `extra` fields; nothing is printed unless your application configures logging.

| `event` | Level | Fields |
|---|---|---|
| `document_unsupported` | DEBUG | `document` |
| `document_symlink` | DEBUG | `document` (a symlinked folder, or a symlinked file outside the corpus, was skipped) |
| `document_superseded` | INFO | `document`, `kept_document` |
| `document_error` | INFO | `document`, `error_type`, `error` |
| `duplicate_removed` | DEBUG | `kind`, `similarity`, `document`, `chunk_index`, `kept_document`, `kept_chunk_index` |
| `batch_finished` | INFO | the `PipelineMetrics` fields of one streamed batch |
| `pipeline_finished` | INFO | the `PipelineMetrics` fields of the run or stream |
| `chunk_below_threshold` | DEBUG | `document`, `chunk_index`, `score`, `min_score` (only `preembed export --min-score`) |

```python
import logging

logging.basicConfig(level=logging.INFO)
```

On the CLI, `-v` logs INFO records to stderr and `-vv` also logs DEBUG records, such as each removed duplicate.
