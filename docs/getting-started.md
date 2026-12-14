---
description: Install preembed and run your first check and export from the command line, from Python, or with Docker.
---

# Getting started

## Install

```bash
pip install preembed
```

Wheels are published for CPython 3.10 to 3.14 on Linux (glibc and musl, such as Alpine, on x86_64 and aarch64), macOS, and Windows x64. Optional extras:

| Extra | Adds |
|---|---|
| `preembed[tiktoken]` | tiktoken, to size chunks in OpenAI model tokens (`--tokenizer tiktoken:cl100k_base`, see [token mode](guides/chunking.md#token-mode)) |
| `preembed[trafilatura]` | trafilatura, to keep only the main content of web pages (`html_extractor="trafilatura"`, see [web pages](guides/web-pages.md)) |
| `preembed[resiliparse]` | resiliparse, a faster main-content extractor (`html_extractor="resiliparse"`; no musl wheels) |
| `preembed[progress]` | `tqdm`, for `preembed.progress.tqdm_progress()` |
| `preembed[yaml]` | PyYAML, for `.yaml` [config files](guides/configuration.md) |
| `preembed[langchain]` | LangChain adapters, see [integrations](integrations.md) |
| `preembed[llamaindex]` | LlamaIndex adapters |

To try the CLI without installing anything, use [uv](https://docs.astral.sh/uv/):

```bash
uvx preembed check path/to/docs
```

## Command line quickstart

`preembed check` runs the pipeline on a file or folder and prints a quality summary. `examples/sample_corpus` is a small messy corpus in the [repository](https://github.com/AdityaMunot/preembed/tree/main/examples); run from a clone, or replace it with your own folder:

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

It exits `0` when all thresholds pass, `1` when one fails, and `2` on bad input, so it can gate CI:

```bash
preembed check docs/ --max-duplicate-ratio 0.1 --max-low-quality-ratio 0.2
preembed check docs/ --format json --report report.html
```

`preembed export` streams the corpus and writes one JSON object per kept chunk:

```bash
preembed export docs/ -o chunks.jsonl --min-score 0.5
```

Each line has `text`, `score`, `tokens`, `warnings`, `source_document`, `chunk_index`, `start_offset`, `end_offset`, and `code_language`. See the [command line reference](reference/cli.md) for every flag.

## Python quickstart

```python
from preembed import Pipeline

result = Pipeline(chunk_size=128, overlap=16).run("examples/sample_corpus")  # or your own folder

for chunk in result.scored_chunks:
    print(chunk.source_document, chunk.chunk_index, chunk.score, chunk.warnings)

print(result.stats.duplicate_ratio)
print(result.warnings)
result.save_report("report.html")  # or .json / .md
```

`Pipeline.run()` accepts raw text, a file path, or a folder path. The stages are also available as functions:

```python
from preembed import chunk_text, clean_text, dedupe_chunks, score_chunks

text = clean_text("<script>track()</script><p>Actual content.</p>")  # "Actual content."
chunks = dedupe_chunks(chunk_text(text, chunk_size=512, overlap=64))
scored = score_chunks(chunks)
```

The [tutorial notebook](https://github.com/AdityaMunot/preembed/blob/main/examples/tutorial.ipynb) walks through a full run on the bundled sample corpus.

## Docker

```bash
docker run --rm -v "$PWD:/data" ghcr.io/adityamunot/preembed check /data
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/data" ghcr.io/adityamunot/preembed export /data -o /data/chunks.jsonl
```

The image runs `preembed` as its entrypoint in `/data`. Tags follow releases (for example `0.5.0` and `latest`) for `linux/amd64` and `linux/arm64`. Pass `-u` when writing output so the files are owned by you. Build locally with `docker build -t preembed .`.

The image contains the base package only, without optional extras. To add them, build a small image on top of it:

```dockerfile
FROM ghcr.io/adityamunot/preembed:0.5.0
USER root
RUN pip install --no-cache-dir "preembed[tiktoken,yaml]==0.5.0"
USER preembed
```
