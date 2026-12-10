---
description: "Reference for the preembed command line: the check, export, compare and config dump commands and their options."
---

# Command line

```text
preembed [--version] COMMAND ...
```

| Command | Does |
|---|---|
| `preembed check SOURCE` | runs the pipeline and reports corpus quality against thresholds |
| `preembed export SOURCE -o PATH` | streams the pipeline and writes chunks as JSONL |
| `preembed compare SOURCE --queries PATH` | compares BM25 retrieval on naive chunks and on preembed's chunks |
| `preembed config dump [-o PATH]` | writes the pipeline settings the flags select to a config file |

`SOURCE` is a file or folder; an empty `SOURCE` is a usage error. Run `preembed COMMAND --help` for the full text of every option.

## Pipeline options

Shared by `check`, `export`, `compare`, and `config dump`.

| Flag | Default | Meaning |
|---|---|---|
| `--config FILE` | | load settings from a `.json`, `.yaml` (needs PyYAML), or `.toml` (Python 3.11+) file; flags given override it before the settings are validated, and a `keep`/`group` function a flag replaces is not imported. A relative `FILE.py` in its `keep`/`group` is found next to the file. See [Configuration](../guides/configuration.md) |
| `--chunk-size N` | 512 | maximum words (or tokens, with `--tokenizer`) per chunk |
| `--overlap N` | 64 | overlap between chunks; must be smaller than the chunk size |
| `--chunk-mode {word,semantic}` | `word` | see [Chunking](../guides/chunking.md) |
| `--no-clean` | | skip text cleaning |
| `--no-dedupe` | | skip duplicate removal |
| `--near-threshold FLOAT` | 0.9 | shingle similarity in (0, 1] at which a chunk counts as a near-duplicate |
| `--no-near-dupes` | | remove only exact and formatting-only duplicates; uses far less memory |
| `--tokenizer SPEC` | words | measure sizes with a real tokenizer, e.g. `tiktoken:cl100k_base` (requires `pip install "preembed[tiktoken]"`) |
| `--keep POLICY` | `first` | `first`, `newest`, `oldest`, or `FILE.py:FUNCTION` / `MODULE:FUNCTION` (this runs that code); see [Deduplication](../guides/dedupe.md#which-copy-to-keep) |
| `--frontmatter {text,strip,keep}` | `text` | leading YAML/TOML frontmatter: keep title, description, and summary as text, strip it, or keep it |
| `--group FUNCTION` | | `FILE.py:FUNCTION` or `MODULE:FUNCTION` mapping a `DocumentInfo` to a version-group key (this runs that code) |
| `--score-preset {default,code,legal,medical}` | `default` | [scoring preset](../guides/scoring.md#presets) |
| `--on-error {raise,skip}` | `raise` | stop on a failing document, or skip it with a warning |
| `--workers N` | 1 | read, clean, and chunk `N` documents in parallel threads; see [Parallel and async](../guides/parallel.md) |
| `--verbose`, `-v` | | log to stderr; `-vv` also logs each removed duplicate |

## `check`

| Flag | Default | Meaning |
|---|---|---|
| `--min-score F` | 0.5 | chunks scoring below this are low quality. `check` always scores chunks, even if the config sets `score: false` |
| `--max-low-quality-ratio F` | 0.25 | fail if the low-quality chunk ratio exceeds this |
| `--max-duplicate-ratio F` | unset | fail if the duplicate ratio exceeds this |
| `--report PATH` | | also write a full report (`.json`, `.md`, or `.html`). The input file itself, the `--config` file, or a path inside the SOURCE folder with a suffix preembed reads, is a usage error (also through a symlink or hardlink). Without a report, or with `.html`, `check` streams batches (bounded memory); `.json` and `.md` list every chunk, so they need a full `run()` |
| `--format {text,json}` | `text` | summary output format |

Exit codes: `0` all thresholds pass, `1` a threshold fails, `2` usage or input error.

## `export`

| Flag | Default | Meaning |
|---|---|---|
| `--output PATH`, `-o PATH` | required | destination `.jsonl` file, or `-` for stdout; like `--report`, it cannot be an input, the `--config` file, or a readable file inside SOURCE. The file is replaced only when the export succeeds, so a failed run leaves an existing file unchanged; an existing pipe or device is a usage error |
| `--min-score F` | keep all | drop chunks scoring below this; turns scoring on even if the config sets `score: false` |

Each line is a JSON object with `text`, `score`, `tokens`, `warnings`, `source_document`, `chunk_index`, `start_offset`, `end_offset`, and `code_language`. With `score: false` in the config and no `--min-score`, chunks are not scored: `score` is `null` and `warnings` is empty. Warnings and the summary line go to stderr, so `-o -` output can be piped. Export uses `Pipeline.stream()`, so memory grows with the unique content kept rather than the corpus size.

## `compare`

| Flag | Default | Meaning |
|---|---|---|
| `--queries PATH` | required | JSONL, one `{"query": "...", "relevant": ["..."]}` per line |
| `--top-k K` | 5 | results retrieved per query |
| `--json` | | print JSON |

See [Comparing retrieval](../guides/compare.md).

## `config dump`

| Flag | Default | Meaning |
|---|---|---|
| `--output PATH`, `-o PATH` | print JSON to stdout | destination `.json` or `.yaml` file |

Takes the pipeline options above (no `SOURCE`). Custom `--keep`/`--group` functions and `--tokenizer` cannot be saved and are a usage error. See [Configuration](../guides/configuration.md).
