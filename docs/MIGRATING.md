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

## 0.4 to Unreleased

**Re-index if your Markdown has frontmatter, or if you use `stream()` / `preembed export`.**

- Changed default: leading YAML (`---`) or TOML (`+++`) frontmatter is replaced by its `title`, `description`, and `summary` values as plain text before cleaning (`Pipeline(frontmatter="text")`), so chunks no longer start with metadata syntax. `frontmatter="strip"` drops the block entirely. Offsets still index the cleaned text.
- `Pipeline.stream()` and `preembed export` remove near duplicates across batches, keeping exactly the chunks `run()` keeps, so they can return fewer chunks than in 0.4.
- `keep="newest"` / `"oldest"` rank documents by frontmatter dates (`updated`, `lastmod`, `last_modified`, `date`) before file modification time, so the copy kept can change.
- The HTML report is a standalone dashboard and lists at most 200 chunks; JSON and Markdown reports are unchanged.
- New, with defaults that keep 0.4 behavior: `Pipeline(on_error="raise")` / `--on-error`, `PipelineResult.errors` and `DocumentError`, `ScoreConfig` (with `code()`, `legal()`, `medical()` presets and `--score-preset`) via `score_chunks(config=...)` and `Pipeline(score_config=...)`, `Chunk.code_language` and `ChunkMetadata.code_language`.

To keep frontmatter in chunk text as before:

```python
# 0.4
result = Pipeline().run("docs/")

# Unreleased
result = Pipeline(frontmatter="keep").run("docs/")
```

On the CLI, pass `--frontmatter keep`.
