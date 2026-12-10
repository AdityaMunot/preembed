---
description: Which file types preembed reads, how to add custom readers, and how to skip or collect failing documents.
---

# File readers and errors

`Pipeline.run()` accepts a file path, a folder, or raw text (any non-empty string that is not an existing path; `""` is empty text). `Pipeline.stream()` and the CLI accept a file or folder.

Folders are walked up to 8 levels deep in sorted path order. Hidden files and folders are skipped, symlinked folders are not followed, and a symlinked file is read only if it resolves inside the folder, so a corpus cannot pull in files such as `~/.ssh` keys. Only regular files are read. See [Security](../security.md).

## Built-in readers

| Suffixes | Read as |
|---|---|
| no suffix, `.txt`, `.text`, `.md`, `.markdown`, `.mdx`, `.rst`, `.adoc`, `.asciidoc`, `.org`, `.tex`, `.html`, `.htm`, `.xhtml`, `.log` | UTF-8 text |
| `.csv`, `.tsv` | one paragraph per row, one `column: value` line per cell |
| `.json` | one paragraph per top-level array item, one `key.path[0]: value` line per leaf |

Files with any other suffix are skipped and counted in a `skipped_unsupported_files` warning.

Structured records keep their column names in every chunk, so a row is never split from its header. Chunks never split a record that fits in `chunk_size`, and overlap repeats only whole records. Records larger than `chunk_size` are still split, and when a single value is too long for one chunk, the chunks that continue it do not repeat its `column:` or `key.path:` label. A record line starting with ` ``` ` or `~~~` gets a leading `\` so it is not read as a code fence. Malformed CSV or JSON raises `ValueError`, handled by `on_error`. CSV/TSV files parse with the process-wide `csv.field_size_limit()`; only a file with a longer cell is parsed again with the limit raised, which is restored afterwards (other threads using the `csv` module see the raised limit meanwhile).

## Custom readers

`readers` maps a suffix to a function from `pathlib.Path` to text. Entries are merged over the defaults, so you can add a suffix or replace a built-in reader:

```python
from pathlib import Path
from preembed import Pipeline

def read_eml(path: Path) -> str:
    return parse_email(path.read_bytes())  # your own parser

Pipeline(readers={".eml": read_eml}).run("inbox/")
Pipeline(readers={".csv": lambda path: path.read_text()})  # CSV as plain text again
```

Suffixes must look like `.ext` (`ValueError` otherwise) and readers must be callable (`TypeError`). Readers are a Python-only option.

## Handling failing documents

By default, one unreadable or unprocessable document aborts the run. `on_error` changes that:

| `on_error` | CLI | Behavior |
|---|---|---|
| `"raise"` (default) | `--on-error raise` | the exception propagates |
| `"skip"` | `--on-error skip` | the document is dropped and a `skipped_failed_documents: N (...)` warning is added |
| `"collect"` | (Python only) | as `skip`, and each failure is listed in `result.errors` as `DocumentError(name, error_type, message)` |

```python
from preembed import Pipeline

result = Pipeline(on_error="collect").run("docs/")
for error in result.errors:
    print(error.name, error.error_type, error.message)
```

Any exception from a reader is confined to its document. During cleaning and chunking, `OSError`, `PreembedError`, and `ValueError` are. `result.stats.total_documents` counts only documents that were processed.
