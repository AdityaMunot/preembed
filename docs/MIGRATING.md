---
description: What changes in output and behavior when you upgrade preembed from one minor release to the next.
---

# Migrating between preembed versions

Each section lists what changes when you upgrade from the previous release. "Re-index" means chunk text or boundaries can differ for the same input, so embeddings built with the old version no longer line up with new chunks: rebuild them rather than mixing versions. Full details are in the [changelog](https://github.com/AdityaMunot/preembed/blob/main/CHANGELOG.md); stability rules are in [API_STABILITY.md](API_STABILITY.md).

## 0.1 to 0.2

**Re-index.** Most outputs change.

- `Pipeline` cleans with `preserve_structure=True`, so chunking sees headings, paragraphs, and code fences. Chunk boundaries change and offsets index the structure-preserving cleaned text.
- Chunks are exact slices of the cleaned text: line breaks and code indentation are kept instead of being joined with single spaces. Token budgets apply to the emitted text.
- HTML cleaning also drops `nav`, `footer`, `noscript`, `template`, and `svg`; entities are decoded after tag stripping, so `&lt;div&gt;` survives as text.
- Custom scorer weights summing above 1 are scaled proportionally instead of clamped, so scores change for those setups.
- `Pipeline.stream()` yields batches whose chunks were all duplicates (empty, with warning `all_chunks_duplicate`), and `duplicate_ratio` includes cross-batch removals.
- New: `clean_text(preserve_structure=...)`, `chunk_spans`, `DedupeResult.retained_indices`, `tokenizer=` on `score_chunks` and `Pipeline`, `register_cleaner` / `register_score_rule`, the `preembed` CLI, and the LangChain and LlamaIndex integrations.

Code that assumes every streamed batch has chunks breaks:

```python
# 0.1
for batch in Pipeline().stream("docs/"):
    first = batch.chunks[0]

# 0.2+
for batch in Pipeline().stream("docs/"):
    if not batch.chunks:  # every chunk was a duplicate of an earlier batch
        continue
    first = batch.chunks[0]
```

If you relied on single-line chunks, normalize whitespace yourself: `" ".join(chunk.split())`.

## 0.2 to 0.3

**Re-index if you chunk by tokens** (`mode="token"` or `Pipeline(tokenizer=...)`), with any tokenizer. Word-mode output is unchanged.

- Token overlap no longer exceeds the configured limit: shortened overlap tails are re-checked exactly. This applies to every tokenizer, so overlaps and chunk boundaries can change with custom tokenizers too.
- Token-mode chunking with a tiktoken `encode_ordinary` / `encode` also uses token offsets. Budgets and exact-slice guarantees are unchanged, but boundaries can differ slightly.
- New: `OffsetTokenizer` protocol for tokenizers that provide `token_spans(text)`.
- Removed: `Pipeline(report=...)`, which never had an effect. Passing it now raises `TypeError`:

```python
# 0.2
result = Pipeline(chunk_size=256, report=True).run("docs/")

# 0.3+
result = Pipeline(chunk_size=256).run("docs/")
result.save_report("report.html")
```

## 0.3 to 0.4

**Re-index.** Cleaning and code chunking change.

- Cleaning drops elements whose class, id, aria-label, or role mark them as boilerplate (cookie banners, newsletters, share links, sidebars, dialogs) and non-callout `<aside>` elements.
- HTML `<pre>` blocks become fenced code, and indentation inside fenced code is kept.
- Oversized code blocks split between lines with their fences kept; text that only looks like a tag (`a<b`, `List<T>`) is no longer deleted.
- Folders also load `.mdx`, `.rst`, `.adoc`, `.asciidoc`, `.org`, `.tex`, `.xhtml`, `.tsv`, and `.text` files, so the same folder can produce more documents and chunks. Unsupported files are reported in a `skipped_unsupported_files` warning.
- New, with defaults that keep 0.3 behavior: `Pipeline(keep="first")`, `Pipeline(group=None)`, `PipelineResult.duplicates`, `PipelineResult.superseded`, `DocumentInfo`, `DuplicateInfo`.

No code changes are needed.

## 0.4 to 0.5

**Re-index** if your corpus has Markdown headings or frontmatter, HTML code blocks, CSV, TSV, or JSON files, or if you stream (`stream()` / `preembed export`). Re-score (or re-apply `min_score` gates) everywhere, since some scores change.

### Output changes

- **Frontmatter is replaced by text by default.** A leading YAML (`---`) or TOML (`+++`) block becomes its `title`, `description`, and `summary` values as plain paragraphs (`Pipeline(frontmatter="text")`); other keys such as `abstract` or `excerpt` are dropped. Chunk text and offsets change for every file with frontmatter. `frontmatter="strip"` drops the block entirely; `frontmatter="keep"` (`--frontmatter keep`) restores 0.4 output:

    ```python
    # 0.4
    result = Pipeline().run("docs/")

    # 0.5, same chunks as 0.4
    result = Pipeline(frontmatter="keep").run("docs/")
    ```

- **CSV, TSV, and JSON are read as records.** CSV and TSV rows become one paragraph of `column: value` lines each; JSON becomes `key.path[0]: value` lines with one paragraph per top-level array item. Chunks of these files change completely, and malformed files now raise `ValueError` (handled by `on_error`). To read them as plain text as in 0.4:

    ```python
    # 0.5, 0.4-style plain text for data files
    plain = lambda path: path.read_text(encoding="utf-8")
    result = Pipeline(readers={".csv": plain, ".tsv": plain, ".json": plain}).run("data/")
    ```

- **`stream()` and `preembed export` dedupe across batches.** Exact, formatting-only, and near duplicates of chunks from earlier batches are removed, so a stream keeps exactly the chunks `run()` keeps, which can be fewer than in 0.4. `duplicate_likelihood` is also flagged for chunks repeating an earlier batch. Memory now grows with the unique content kept; `near_duplicates=False` (`--no-near-dupes`) keeps it near flat.
- **Scores change for some chunks.** Boilerplate terms match whole words only (`home` no longer matches "homework"), and a heading needs its `#` marker at the start of a line (`issue # 5` is not a heading). Re-check any `min_score` or `--min-score` threshold you tuned on 0.4 scores.
- **`keep="newest"` / `"oldest"` prefer frontmatter dates** (`updated`, `lastmod`, `last_modified`, `date`) over file modification time, so the copy kept can change. Ranking reads the whole frontmatter block, up to 1 MiB (a longer one is ignored with a `UserWarning`).
- **Headings start the chunk that holds their body.** With `preserve_headings=True` (the default), a heading is no longer the last line of a chunk whose section continues in the next one; it moves to the next chunk, in every chunk mode. Chunk boundaries change for documents with headings. `preserve_headings=False` does not keep headings with their body.
- **HTML code blocks keep their language.** `<pre><code class="language-xxx">` (or `lang-xxx`) is cleaned to a ```` ```xxx ```` fence instead of a bare one, so chunk text changes and `code_language` is set for those blocks.
- **Custom cleaning rules no longer leave extra whitespace.** After `register_cleaner` rules change the text, whitespace is normalized again (doubled spaces collapse, leading and trailing spaces are trimmed, paragraph breaks are kept with `preserve_structure=True`). Chunk text changes only if you registered rules.
- The HTML report is a standalone dashboard and lists at most 200 chunks; JSON and Markdown reports are unchanged.

### New options and behavior to know

- `near_duplicate_threshold` must be a number in (0, 1] everywhere: `Pipeline` / `--near-threshold` (new), `dedupe_chunks`, and the LangChain and LlamaIndex filters. `dedupe_chunks` and the filters accepted `0` in 0.4; it now raises `ValueError` (as does NaN), and booleans or strings such as `"0.5"` raise `TypeError`. `0` never removed everything, since chunks sharing no shingle were never compared; use a small positive value instead. The default 0.9 is the 0.4 behavior.
- `PipelineResult.metrics.wall_seconds` is the elapsed time of a run or streamed batch. The per-stage seconds are summed across threads with `max_workers`, so their sum can exceed the elapsed time: use `wall_seconds` for timing.

    ```python
    result = Pipeline(max_workers=4).run("docs/")
    elapsed = result.metrics.wall_seconds  # not the sum of stage seconds
    ```

- `on_error` defaults to `"raise"`, as in 0.4. `"skip"` (`--on-error skip`) skips failing documents with a `skipped_failed_documents` warning but leaves `PipelineResult.errors` empty; use `"collect"` to get each failure as a `DocumentError`. With either, `stats.total_documents` counts only the documents actually processed.

    ```python
    result = Pipeline(on_error="collect").run("docs/")
    for error in result.errors:
        print(error.name, error.message)
    ```

- `preembed check --report PATH` and `preembed export -o PATH` exit with code 2 when PATH is the input file (under any name, such as a hardlink) or a file inside the SOURCE folder with a suffix preembed reads (`.md`, `.json`, `.html`, ...), which later runs would ingest. Write reports outside SOURCE, or into a hidden folder such as `SOURCE/.reports/`; `export` may still write `.jsonl` inside SOURCE.

- Also new, with defaults that keep 0.4 behavior: `ScoreConfig` (with `code()`, `legal()`, `medical()` presets and `--score-preset`), `Chunk.code_language` and `ChunkMetadata.code_language`, `Pipeline(readers=...)`, `chunk_mode="semantic"`, `max_workers`, `arun()` / `astream()`, and config files (`to_config()`, `from_config()`, `--config`).

## 0.5 to 0.6

**Re-index HTML** sources; other formats are unchanged.

- **Fewer HTML pages lose their article.** A layout wrapper whose class or id contains a boilerplate token (such as `Page-ad-margins` or `content-with-sidebar-wrp`) is no longer removed when it holds most of the page's, or its `<article>`'s, visible text. Pages that came out nearly empty now keep their article text.
- **Unicode is normalized after tags are removed.** Full-width `＜` and `＞` stay text instead of forming tags, so documents containing them can keep text that was dropped before. Full-width `｀` and `～` (and Greek varia) are no longer normalized to `` ` `` and `~`.
