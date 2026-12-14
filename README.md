# preembed

<p align="center">
  <img src="https://raw.githubusercontent.com/AdityaMunot/preembed/main/assets/logo.png" alt="preembed" width="400">
</p>

Clean, chunk, deduplicate, and score documents before embedding.

preembed is a Python library and CLI with a Rust core. It sits between your raw documents and your vector store: it strips HTML boilerplate, splits text into structure-aware chunks, removes exact and near-duplicate chunks, and scores what remains, so you can see and gate corpus quality before you pay to embed it.

[![PyPI](https://img.shields.io/pypi/v/preembed.svg)](https://pypi.org/project/preembed/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/AdityaMunot/preembed/blob/main/LICENSE)

## Why

How much preembed helps depends on how much repeated text your corpus has. Versioned docs folders, scraped sites, and exports often have a lot. For example, the crewAI docs keep a copy of every page for each of 65 releases. Split with a standard LangChain, LlamaIndex, or chonkie splitter, they produce about 65,000 chunks, 78% of top-5 search results repeat a higher-ranked result, and only 74 to 82% of queries find the current release's page in the top 5. A plain content hash or MinHash dedupe already fixes most of this on this test (99 to 100% of queries find the current page, since the queries are the pages' own descriptions). What preembed adds: keeping one version of each page, the newest available (`keep` + `group`), gives 1,120 chunks with no redundant top-5 results in 1.7 s, and even without that it keeps about 1,900 chunks, fewer than hash or MinHash dedupe (2,190 to 2,370) ([benchmark](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#real-corpus-a-versioned-docs-folder)). On clean single-version docs such as FastAPI's and pydantic's, dedupe removes almost nothing (0 to 0.1% of chunks), and preembed mainly cleans and scores ([generalization](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#generalization-clean-single-version-docs)).

## Install

```bash
pip install preembed
```

Wheels are published for CPython 3.10-3.14 on Linux (glibc and musl, x86_64 and aarch64), macOS, and Windows x64, with no required dependencies. Optional extras: `[tiktoken]` (chunk sizes in OpenAI tokens), `[trafilatura]` or `[resiliparse]` (main-content extraction for web pages), `[langchain]`, `[llamaindex]`, `[progress]`, `[yaml]`. To try it without installing, run `uvx preembed check path/to/docs`.

Documentation: [adityamunot.github.io/preembed](https://adityamunot.github.io/preembed/). Tutorial notebook: [examples/tutorial.ipynb](https://github.com/AdityaMunot/preembed/blob/main/examples/tutorial.ipynb).

## Command line

```bash
preembed check examples/sample_corpus --chunk-size 128 --overlap 16
```

```text
documents:          6
chunks:             6
avg chunk size:     103.2 words
duplicate ratio:    25.00%
low quality:        0 (0.00%, score < 0.5)
top warnings:       low_information_density=2
duplicates removed: 2 exact, 0 formatting-only, 0 near (content differs)
chunk chars:        min 243, p50 724, p95 1142, max 1142
time:               0.00s elapsed (stages: load 0.00s, clean 0.00s, chunk 0.00s, dedupe 0.00s, score 0.00s)

worst chunks:
  0.63  logs/worker.log#1  [low_information_density]
        heartbeat ok 2026-11-25T10:19:00Z worker-1 status ok heartbeat ok 2026-11-25T...
  0.63  logs/worker.log#0  [low_information_density]
        2026-11-25T10:00:00Z worker-1 status ok heartbeat ok 2026-11-25T10:01:00Z wor...
  0.83  guides/account-recovery-copy.md#1  [-]
        and never by email. Tokens expire after twenty-four hours if they are not use...
  0.90  web/pricing.html#0  [-]
        Pricing Pricing The Team plan costs 12 dollars per user per month and include...
  0.94  guides/account-recovery-copy.md#0  [-]
        # Account Recovery Administrators can rotate recovery tokens after confirming...

PASS
```

`examples/sample_corpus` is a small messy corpus in this repository; replace it with your own folder.

`check` reads `.md`, `.mdx`, `.rst`, `.adoc`, `.txt`, `.html`, `.log`, `.json`, `.csv`, and similar text files; other files are counted in a warning. It exits `0` on pass, `1` when a threshold fails, and `2` on bad input, so it can gate CI:

```bash
preembed check docs/ --max-duplicate-ratio 0.1 --max-low-quality-ratio 0.2
preembed check docs/ --format json --report report.html
preembed export docs/ -o chunks.jsonl --min-score 0.5
```

Run `preembed check --help` for all options. The sample corpus is in [`examples/`](https://github.com/AdityaMunot/preembed/tree/main/examples).

### Compare retrieval before and after

`compare` shows what preembed changes for a retriever on your own corpus. It indexes two chunk sets with a built-in BM25 (lexical, no embedder) and retrieves the top `k` per query: a baseline of fixed-size windows over the files (read by the same readers, so CSV and JSON become `key: value` text) with no cleaning or dedupe, and the chunks your configured pipeline keeps.

With a `queries.jsonl` such as:

```json
{"query": "how long do recovery tokens last", "relevant": ["expire after twenty-four hours"]}
{"query": "team plan price", "relevant": ["pricing.html"]}
{"query": "requests per minute per API key", "relevant": ["rate-limits.md"]}
```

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

Add `--json` for machine-readable output. Each line of `queries.jsonl` is a `{"query": "...", "relevant": ["..."]}` object. A result is relevant when an entry is its source path (or ends it, such as `agents.md` for `v2/agents.md`) or appears in its text, ignoring case and whitespace. Without `relevant`, a query only counts redundancy: results whose 5-word shingle overlap with an earlier result is 80% or more. All pipeline options (`--chunk-size`, `--keep`, `--group`, ...) apply to the preembed side.

### Docker

```bash
docker run --rm -v "$PWD:/data" ghcr.io/adityamunot/preembed check /data
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/data" ghcr.io/adityamunot/preembed export /data -o /data/chunks.jsonl
```

The image runs `preembed` as its entrypoint in `/data`. Tags follow releases (`0.5.0`, `latest`) for `linux/amd64` and `linux/arm64`. Pass `-u` when writing output so files are owned by you. Build locally with `docker build -t preembed .`.

## Python

```python
from preembed import Pipeline

result = Pipeline(chunk_size=512, overlap=64).run("path/to/docs")

for chunk in result.scored_chunks:
    print(chunk.source_document, chunk.score, chunk.warnings)
print(result.stats.duplicate_ratio)
```

`Pipeline.stream(source, batch_size=50)` yields results batch by batch for large corpora. It removes exact, formatting-only and near duplicates across batches, as does `preembed export`, and keeps the same chunks as `run()`. Memory grows with the unique content kept: 1,612 MiB peak RSS for a 1,024 MiB synthetic corpus in [the scale benchmark](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#scale-and-memory), against 2,958 MiB for `run()`; `near_duplicates=False` keeps it near flat. The stages are also available separately:

```python
from preembed import chunk_text, clean_text, dedupe_chunks, score_chunks

text = clean_text("<script>track()</script><p>Actual content.</p>")  # "Actual content."
chunks = dedupe_chunks(chunk_text(text, chunk_size=512, overlap=64))
scored = score_chunks(chunks)
```

`Pipeline(max_workers=4)` (`--workers 4`) reads, cleans and chunks documents in parallel threads; output, warnings, errors, logs and progress calls are the same as with one worker, and dedupe and scoring stay sequential. Readers and tokenizers must then be thread-safe. `await pipeline.arun(source)` and `async for result in pipeline.astream(source)` run `run()` and `stream()` in a worker thread so the event loop keeps going.

`result.metrics` reports seconds spent in load, clean, chunk, dedupe and score, the dedupe removal rate, and chunk sizes in characters (min, p50, p95, max); each `stream()` result covers its batch. A `progress` callback that accepts `elapsed` and `remaining` keyword arguments also gets elapsed seconds and an estimate of the seconds left; `preembed.progress.tqdm_progress()` draws a bar (`pip install "preembed[progress]"`). Skipped, superseded and failed documents and removed duplicates are logged to the `preembed` logger with structured `extra` fields (`event`, `document`, `kept_document`, ...); nothing is printed unless you configure logging. On the CLI, `-v` logs to stderr and `-vv` also logs each removed duplicate.

## Versioned and duplicated sources

When the same page exists in several places, dedupe keeps one copy. `keep` chooses which: `"first"` (input order, the default), `"newest"`, `"oldest"` (a frontmatter date such as `updated`, `lastmod`, `last_modified`, or `date`, otherwise the file modification time), or a function that returns a sort key, highest wins. `group` marks files as versions of one document so that only the preferred version is processed:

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
result.duplicates   # removed chunks: kind (exact, normalized, near_duplicate) and the copy kept
```

On the CLI: `--keep newest` or `--keep policy.py:release`, and `--group policy.py:page`. Files from a fresh git clone share nearly the same modification time, so without frontmatter dates they fall back to input order and add a warning; use a function instead. Functions can read parsed frontmatter from `DocumentInfo.frontmatter`. `FILE.py:FUNCTION` runs that file's code, so only pass files you trust.

One unreadable file aborts a run by default. `Pipeline(on_error="skip")` (`--on-error skip` on the CLI) skips failing documents and adds a `skipped_failed_documents` warning; `on_error="collect"` also lists them in `result.errors` as `DocumentError(name, error_type, message)`. `stats.total_documents` counts only documents that were processed.

`.csv` and `.tsv` files become one paragraph per row of `column: value` lines, and `.json` files one paragraph per top-level array item of `key.path[0]: value` lines, so chunks keep whole rows and their column names, and overlap repeats only whole records. Rows larger than `chunk_size` are still split. A line starting with ` ``` ` or `~~~` gets a leading `\` so it is not read as a code fence. To read other file types, or replace a built-in reader, pass functions from `Path` to text; their errors follow `on_error`:

```python
Pipeline(readers={".eml": lambda path: parse_email(path.read_bytes())}).run("inbox/")
```

## Configuration

| Need | Use |
|---|---|
| Chunk sizes in model tokens | `pip install "preembed[tiktoken]"`, then `Pipeline(tokenizer=tiktoken.get_encoding("cl100k_base").encode_ordinary)` or `--tokenizer tiktoken:cl100k_base`; any tokenizer callable works |
| Chunks that end on sentence boundaries | `Pipeline(chunk_mode="semantic")`, `chunk_text(text, mode="semantic")`, or `--chunk-mode semantic`: paragraphs first, then sentences (skipping abbreviations like "e.g." and "Dr."), then words, packed up to `chunk_size` words; overlap repeats whole trailing sentences or paragraphs. Not combinable with a tokenizer. |
| Keep only the article of web pages | `pip install "preembed[trafilatura]"`, then `Pipeline(html_extractor="trafilatura")` or `--html-extractor trafilatura` (experimental): `.html` files are reduced to their main content, as Markdown, before cleaning; `"resiliparse"` is about 10x faster and less precise. `preembed.web.extract_main_content(html)` does the same for pages you already have in memory. See [web pages](https://adityamunot.github.io/preembed/guides/web-pages/) |
| Remove site-specific boilerplate | `register_cleaner(r"Page \d+ of \d+")` (Rust regex, compiled once) |
| Penalize or label content | `register_score_rule(r"(?i)cookie policy", -0.3, warning="boilerplate")` |
| Tune near-duplicate removal | `Pipeline(near_duplicate_threshold=0.8)` or `--near-threshold 0.8` (default 0.9) removes looser copies; `Pipeline(near_duplicates=False)` or `--no-near-dupes` keeps only exact and formatting-only dedupe and cuts dedupe memory (40 MiB vs 226 MiB peak RSS streaming 100 MiB of synthetic documents) |
| Add your own quality signal | `@register_scorer("relevance", weight=0.15)` on a `str -> float` function |
| Tune scoring weights, length limits, or boilerplate terms | `Pipeline(score_config=ScoreConfig(length_weight=0.4, ...))` or `ScoreConfig().with_extra_boilerplate(["subscribe"])`; defaults match the built-in scores |
| Score code, legal, or medical content | `ScoreConfig.code()`, `.legal()`, `.medical()`, or `--score-preset code\|legal\|medical`. `code` relaxes length and density for short, symbol-heavy code and flags license headers; `legal` and `medical` flag chunks with two or more disclaimer phrases ("all rights reserved", "not medical advice", ...). Adjust with `dataclasses.replace` |
| Reproduce a pipeline across runs | `pipeline.save_config("pipeline.yaml")` / `Pipeline.from_config("pipeline.yaml")` (`.json`; `.yaml` needs `pip install "preembed[yaml]"`; `.toml` read on Python 3.11+), or `preembed config dump --chunk-size 256 -o pipeline.json` then `preembed check docs/ --config pipeline.json`; flags override the file. Functions and tokenizers are not saved (`to_config(strict=False)` leaves them out); `keep`/`group` may be `"file.py:func"`, which runs that code |
| LangChain or LlamaIndex | `PreembedTextSplitter`, `PreembedDocumentTransformer`, `PreembedNodeParser`, `PreembedFilter`; see [docs/integrations.md](https://github.com/AdityaMunot/preembed/blob/main/docs/integrations.md) |

Without a tokenizer, sizes are whitespace-separated words. With one, every chunk is verified to fit the token budget.

## How it works

| Stage | What it does |
|---|---|
| Clean | Replaces leading YAML or TOML frontmatter with its title, description, and summary as plain text (`frontmatter="strip"` drops it, `"keep"` leaves it). Strips HTML tags; `script`, `style`, `nav`, `footer`, `noscript`, `template`, and `svg` blocks; and elements whose class, id, or role mark them as cookie banners, newsletters, share or related links, or sidebars (`<aside>` unless it is a note or warning). Text that only looks like a tag (`a<b`, `List<T>`) and markdown code are kept. Normalizes whitespace and Unicode, keeping code indentation and paragraph boundaries. |
| Chunk | Splits on headings, code fences, and paragraphs without exceeding `chunk_size`; oversized code blocks split between lines with their fences attached, and pieces from inside a block carry its language in `code_language`. Each chunk is an exact slice of the cleaned text, not the raw file: cleaning (including Unicode NFKC normalization) can change characters, and offsets index the cleaned text. |
| Dedupe | Removes exact, formatting-only, and near-duplicate chunks. Near duplicates use verified Jaccard similarity at threshold 0.9 (the default) on 3-word shingles: this catches light edits, not paraphrases. |
| Score | Rates each chunk from 0 to 1 on length, information density, and structure, with warning labels. |
| Report | Writes JSON, Markdown, or HTML diagnostics. |

## Benchmarks

How much preembed removes depends on the corpus: most of a versioned docs folder, close to nothing on clean single-version docs. On a 2,000-document synthetic corpus, cleaning is about 10x faster than BeautifulSoup (`html.parser`) and about 6x faster than a stdlib regex tag stripper. Near-duplicate removal (verified Jaccard at threshold 0.9 on 3-word shingles; catches light edits, not paraphrases) is about 16x faster than datasketch MinHashLSH on the same shingles. It removed 93% of copies with 1% of words changed but only 27% with 5% changed. The full pipeline is about 1.6x faster than a minimal BeautifulSoup + LangChain + exact-dedupe recipe while also removing near duplicates and scoring. On 181 real news and blog pages, cleaning is about 11x faster than BeautifulSoup but slower than selectolax, and main-content extractors (`html_extractor="trafilatura"`) are needed for article-level precision ([web pages](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#web-pages-main-content-extraction)). Token-mode chunking is about 3.5x slower than chonkie because every chunk is verified against the token budget and headings are kept with their body. Methodology, full tables, and the real-corpus results are in [benchmarks/](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md).

## Versioning

preembed is pre-1.0 and changing quickly: a minor release can change chunk boundaries and cleaning output. Pin an exact version in production and check the [changelog](https://github.com/AdityaMunot/preembed/blob/main/CHANGELOG.md) before upgrading.

Which names are stable and how deprecations work: [docs/API_STABILITY.md](https://github.com/AdityaMunot/preembed/blob/main/docs/API_STABILITY.md).
Upgrade notes for each release, including when to re-index: [docs/MIGRATING.md](https://github.com/AdityaMunot/preembed/blob/main/docs/MIGRATING.md).

## Community and contributing

Questions, ideas and show-and-tell go to [Discussions](https://github.com/AdityaMunot/preembed/discussions); bugs to [issues](https://github.com/AdityaMunot/preembed/issues/new/choose). See [CONTRIBUTING.md](https://github.com/AdityaMunot/preembed/blob/main/CONTRIBUTING.md) to send a change, and the [Code of Conduct](https://github.com/AdityaMunot/preembed/blob/main/CODE_OF_CONDUCT.md). Changes are listed in [CHANGELOG.md](https://github.com/AdityaMunot/preembed/blob/main/CHANGELOG.md).

## License

[MIT](https://github.com/AdityaMunot/preembed/blob/main/LICENSE)
