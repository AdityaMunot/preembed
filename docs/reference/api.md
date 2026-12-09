# Python API

Everything below is importable from the package root (`from preembed import ...`) and listed in `preembed.__all__`. Which names are stable or experimental is in [API stability](../API_STABILITY.md).

## Pipeline

| Field | Default | Meaning |
|---|---|---|
| `clean` | `True` | clean text before chunking ([Cleaning](../guides/cleaning.md)) |
| `chunk_size` | `512` | maximum words, or tokens with `tokenizer`, per chunk |
| `overlap` | `64` | overlap between neighboring chunks; smaller than `chunk_size` |
| `dedupe` | `True` | remove exact, formatting-only, and near-duplicate chunks ([Deduplication](../guides/dedupe.md)) |
| `score` | `True` | score chunks into `result.scored_chunks` ([Scoring](../guides/scoring.md)) |
| `tokenizer` | `None` | callable `str -> tokens`; measures `chunk_size` and `Chunk.tokens` in tokens |
| `keep` | `"first"` | which duplicate copy survives: `"first"`, `"newest"`, `"oldest"`, or `DocumentInfo -> sort key` (highest wins) |
| `group` | `None` | `DocumentInfo -> key`; documents sharing a non-`None` key are versions, only the preferred one is processed |
| `on_error` | `"raise"` | `"raise"`, `"skip"`, or `"collect"` for failing documents ([File readers and errors](../guides/readers.md)) |
| `score_config` | `None` | a `ScoreConfig`; `None` keeps the default scores |
| `frontmatter` | `"strip"` | `"strip"` or `"keep"` leading YAML/TOML frontmatter |
| `chunk_mode` | `"word"` | `"word"` or `"semantic"` ([Chunking](../guides/chunking.md)) |
| `readers` | `None` | `{".ext": Path -> str}` merged over the built-in readers |

Invalid values raise `ValueError` (or `TypeError` for wrong types) when `run()` or `stream()` is called.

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

::: preembed.progress.tqdm_progress

::: preembed.progress.TqdmProgress
