---
description: How preembed removes exact, formatting-only and near-duplicate chunks, and how to choose which copy or version to keep.
---

# Deduplication

`Pipeline` removes three kinds of duplicate chunks (`Pipeline(dedupe=False)` or `--no-dedupe` turns this off):

| Kind | Meaning |
|---|---|
| `exact` | identical text |
| `normalized` | same text after normalizing formatting (whitespace, case, punctuation) |
| `near_duplicate` | content differs slightly: Jaccard similarity of 3-word shingles of at least `near_duplicate_threshold` (0.9), computed exactly (no MinHash) |

Each removed chunk is listed in `result.duplicates` as a `DuplicateInfo` with its `kind`, `similarity`, and the `ChunkMetadata` of the chunk `removed` and the chunk `kept` in its place. `result.stats.duplicate_ratio` is the share of produced chunks that were removed.

```python
from preembed import Pipeline

result = Pipeline(chunk_size=128, overlap=16).run("examples/sample_corpus")
for dup in result.duplicates:
    print(dup.kind, dup.removed.source_document, "->", dup.kept.source_document)
```

## Tuning

Shingles are built from whitespace-separated words, so text written without spaces (Chinese, Japanese, Thai) has too few of them: near-duplicate detection is effectively off for it until a character-based mode exists. Exact and normalized dedupe still apply.

`near_duplicate_threshold` (`--near-threshold`, default 0.9, in (0, 1]; the same for `Pipeline`, `dedupe_chunks`, and the LangChain and LlamaIndex adapters) sets how similar two chunks must be to count as near-duplicates; lower it to remove more loosely matching copies. `near_duplicates=False` (`--no-near-dupes`) removes only exact and normalized duplicates. Then no shingles are kept, so the dedupe index stays small: on the 100 MiB synthetic scale corpus, `stream()` peaked at 40 MiB RSS instead of 226 MiB.

```python
Pipeline(near_duplicate_threshold=0.8)  # also remove chunks about 80% similar
Pipeline(near_duplicates=False)         # exact and formatting-only copies only
```

## `dedupe_chunks`

For chunks you produced yourself:

```python
from preembed import dedupe_chunks

chunks = [
    "Reset your password from settings.",
    "Reset your  password from settings.",
    "Reset your password from settings.",
]
dedupe_chunks(chunks)  # ['Reset your password from settings.']

stats = dedupe_chunks(chunks, return_stats=True, near_duplicate_threshold=0.85)
stats.duplicate_count     # 2
stats.retained_indices    # [0]
stats.duplicate_metadata  # kind, similarity, and retained index per removed chunk
```

`exact=`, `normalized=`, and `near_duplicates=` switch each kind on or off. The first occurrence is kept.

## Which copy to keep

When chunks from different documents duplicate each other, `keep` chooses which copy survives:

| `keep` | Kept copy |
|---|---|
| `"first"` (default) | earliest in input order (files are sorted by path) |
| `"newest"` / `"oldest"` | latest / earliest date: a frontmatter `updated`, `lastmod`, `last_modified`, or `date` value, else the file modification time. Ranking reads a file only up to the end of its frontmatter; a block not closed within 1 MiB is ignored with a `UserWarning` |
| a function | `DocumentInfo -> sort key`; the highest key wins, ties keep input order |

On the CLI: `--keep first|newest|oldest`, or `--keep policy.py:function` / `--keep module:function`. These import and run that code, so only pass files you trust.

Files from a fresh git clone share nearly the same modification time. If all dates fall within a minute, `newest` and `oldest` fall back to input order and add a `keep_policy_unreliable` warning; use a function instead.

## Versioned sources

`group` marks files as versions of one document, so that only the version `keep` prefers is processed. It maps a `DocumentInfo` (`name`, `path`, `modified`, `frontmatter`) to a key; documents sharing a non-`None` key are versions of each other. Skipped versions are listed in `result.superseded` (skipped name -> kept name).

```python
import re
from preembed import DocumentInfo, Pipeline

def release(doc: DocumentInfo):
    folder = doc.name.split("/", 1)[0]            # "edge" or "v1.15.2"
    return (1,) if folder == "edge" else (0, *map(int, re.findall(r"\d+", folder)))

def page(doc: DocumentInfo):
    parts = doc.name.split("/", 1)                # "v1.15.2/concepts/agents.mdx"
    return parts[1] if len(parts) == 2 else None  # None: not grouped

result = Pipeline(keep=release, group=page).run("docs/")
result.superseded   # skipped versions -> version kept
result.duplicates   # removed chunks and the copy kept
```

On the CLI: `--keep policy.py:release --group policy.py:page`. A `keep` or `group` function that raises turns into a `ValueError` naming the document.
