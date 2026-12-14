---
description: "Reference for the preembed Python API: Pipeline, result types, scoring configuration, text functions and extension hooks."
---

# Python API

Everything below except the progress helpers is importable from the package root (`from preembed import ...`) and listed in `preembed.__all__`. The progress helpers live in `preembed.progress` (`from preembed.progress import tqdm_progress`). Which names are stable or experimental is in [API stability](../API_STABILITY.md).

## Pipeline

| Field | Default | Meaning |
|---|---|---|
| `clean` | `True` | clean text before chunking ([Cleaning](../guides/cleaning.md)) |
| `chunk_size` | `512` | maximum words, or tokens with `tokenizer`, per chunk |
| `overlap` | `64` | overlap between neighboring chunks; smaller than `chunk_size` |
| `dedupe` | `True` | remove exact, formatting-only, and near-duplicate chunks ([Deduplication](../guides/dedupe.md)) |
| `score` | `True` | score chunks into `result.scored_chunks` ([Scoring](../guides/scoring.md)) |
| `tokenizer` | `None` | callable `str -> tokens`; measures `chunk_size` and `Chunk.tokens` in tokens |
| `keep` | `"first"` | which duplicate copy survives: `"first"` (input order), `"newest"` or `"oldest"` (frontmatter `updated`, `lastmod`, `last_modified`, or `date`, otherwise file modification time), or `DocumentInfo -> sort key` (highest wins) |
| `group` | `None` | `DocumentInfo -> key`; documents sharing a non-`None` key are versions, only the preferred one is processed |
| `on_error` | `"raise"` | `"raise"`, `"skip"`, or `"collect"` for failing documents ([File readers and errors](../guides/readers.md)) |
| `score_config` | `None` | a `ScoreConfig`; `None` keeps the default scores |
| `frontmatter` | `"text"` | leading YAML/TOML frontmatter: `"text"` keeps title, description, and summary as text; `"strip"` removes it; `"keep"` leaves it |
| `chunk_mode` | `"word"` | `"word"` or `"semantic"` ([Chunking](../guides/chunking.md)) |
| `readers` | `None` | `{".ext": Path -> str}` merged over the built-in readers |
| `max_workers` | `None` | threads that read, clean, and chunk documents in parallel; `None` or `1` is sequential ([Parallel and async](../guides/parallel.md)) |
| `near_duplicate_threshold` | `0.9` | shingle similarity in (0, 1] at which a chunk counts as a near-duplicate ([Deduplication](../guides/dedupe.md#tuning)) |
| `near_duplicates` | `True` | also remove near-duplicates; `False` keeps exact and formatting-only dedupe and uses far less memory |

Invalid values raise `ValueError` (or `TypeError` for wrong types) when `run()`, `stream()`, or `to_config()` is called. `to_config()`, `from_config()`, and `save_config()` save and load these settings; see [Configuration](../guides/configuration.md). `arun()` and `astream()` are async versions of `run()` and `stream()`; see [Parallel and async](../guides/parallel.md).

::: preembed.Pipeline

## Results

::: preembed.PipelineResult

::: preembed.PipelineStats

::: preembed.PipelineMetrics

::: preembed.Chunk

::: preembed.ChunkMetadata

::: preembed.DuplicateInfo

::: preembed.DocumentInfo

::: preembed.DocumentError

::: preembed.DedupeResult

## Scoring configuration

::: preembed.ScoreConfig

## Text functions

::: preembed.clean_text

::: preembed.chunk_text

::: preembed.chunk_spans

::: preembed.dedupe_chunks

::: preembed.score_chunks

## Extension hooks

::: preembed.register_cleaner

::: preembed.clear_cleaners

::: preembed.register_score_rule

::: preembed.clear_score_rules

::: preembed.register_scorer

::: preembed.clear_scorers

## Protocols and errors

::: preembed.Tokenizer

::: preembed.OffsetTokenizer

::: preembed.Scorer

::: preembed.PreembedError

## Progress helpers

Import these from `preembed.progress`, not the package root:

```python
from preembed.progress import TqdmProgress, tqdm_progress
```

::: preembed.progress.tqdm_progress

::: preembed.progress.TqdmProgress

## Web page extraction

Import these from `preembed.web`, not the package root. See [Web pages](../guides/web-pages.md).

```python
from preembed.web import clean_main_content, extract_main_content
```

::: preembed.web.clean_main_content

::: preembed.web.extract_main_content
