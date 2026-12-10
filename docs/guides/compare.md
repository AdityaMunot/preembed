---
description: Measure how preembed changes BM25 retrieval on your own corpus with the preembed compare command.
---

# Comparing retrieval

`preembed compare` shows what preembed changes for a retriever on your own corpus. It indexes two chunk sets with a built-in BM25 (lexical, no embedder, no network) and retrieves the top `k` per query:

- **baseline**: fixed-size windows of `chunk_size` words with `overlap` over each file, read by the same readers (so CSV and JSON become `key: value` text), with no cleaning or dedupe;
- **preembed**: the chunks your configured pipeline keeps.

On the sample corpus in [`examples/`](https://github.com/AdityaMunot/preembed/tree/main/examples), with the three queries shown under [Queries](#queries):

```bash
preembed compare examples/sample_corpus --queries queries.jsonl --top-k 5 --chunk-size 128 --overlap 16
```

```text
3 queries (3 labeled), BM25 top-5; baseline = fixed --chunk-size windows of raw text, no clean or dedupe

                            baseline  preembed
chunks                            10         6
hit@5                           100%      100%
MRR@5                           1.00      1.00
redundant in top-5              1.00      0.00
unique sources in top-5         3.00      2.33
```

Add `--json` for machine-readable output.

All pipeline flags (`--chunk-size`, `--chunk-mode`, `--keep`, `--group`, `--on-error`, ...) apply to the preembed side; `--chunk-size`, `--overlap`, `--tokenizer`, and `--on-error` also shape the baseline.

## Queries

`queries.jsonl` has one object per line:

```json
{"query": "how long do recovery tokens last", "relevant": ["expire after twenty-four hours"]}
{"query": "team plan price", "relevant": ["pricing.html"]}
{"query": "requests per minute per API key", "relevant": ["rate-limits.md"]}
```

A result is relevant when a `relevant` entry is its source path (or a trailing part of it, such as `agents.md` for `v2/agents.md`) or appears in its text, ignoring case and whitespace. `relevant` can be a string or a list.

## Metrics

| Metric | Meaning |
|---|---|
| `hit@k` | share of labeled queries with a relevant chunk in the top `k` |
| `MRR@k` | mean reciprocal rank of the first relevant chunk (0 if none in the top `k`) |
| redundant in top-k | results per query whose 5-word shingle overlap with an earlier result is 80% or more |
| unique sources in top-k | distinct source documents per query |

Queries without `relevant` count only toward redundancy and unique sources.

## From Python

The same comparison is available from the `preembed.compare` module, which is not part of the [stable API](../API_STABILITY.md) and may change:

```python
from preembed import Pipeline
from preembed.compare import Query, compare

queries = [Query("how long do recovery tokens last", relevant=["account-recovery.md"])]
comparison = compare("docs/", queries, Pipeline(chunk_size=128, overlap=16), k=5)
print(comparison.baseline.redundant_per_query, comparison.preembed.redundant_per_query)
```

`k` must be a positive integer. `load_queries(path)` reads a queries JSONL file.
