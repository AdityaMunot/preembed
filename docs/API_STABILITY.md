---
description: Which preembed names are public, how they are versioned and deprecated, and what counts as a breaking change.
---

# API stability

preembed's public API is the names in `preembed.__all__`, the names in the `__all__` of the adapter modules `preembed.integrations.langchain` and `preembed.integrations.llamaindex` and of `preembed.progress` (listed below), and the `preembed` CLI (`check`, `export`, their flags and exit codes; `--config`, `config dump`, and `compare` are experimental). Anything starting with `_`, and every other module (including `preembed.pipeline`, `preembed.text`, `preembed.types`, and `preembed.integrations._common`), is internal and can change in any release; import public names from the package root or the adapter modules.

## Public names

**Stable** names keep their signatures and meaning across minor releases; changes follow the deprecation policy below. **Experimental** names are new and may still change in a minor release without a deprecation period; the change is listed in the changelog.

`tests/test_api_stability.py` checks that these tables match `preembed.__all__` and the `__all__` of the adapter modules, `preembed.progress`, and `preembed.web`, so a new public name must be added here.

| Name | Status | Since | Notes |
|---|---|---|---|
| `Pipeline` | stable | 0.1.0 | `run()`, `stream()`, and the `clean`, `chunk_size`, `overlap`, `dedupe`, `score`, `tokenizer` fields. The `keep`, `group`, `on_error`, `score_config`, `frontmatter`, `chunk_mode`, `readers`, `max_workers`, `near_duplicate_threshold`, `near_duplicates`, and `html_extractor` fields and the `to_config()`, `from_config()`, `save_config()`, `arun()`, and `astream()` methods are experimental. |
| `PipelineResult` | stable | 0.1.0 | `duplicates`, `superseded`, `errors`, and `metrics` are experimental. |
| `PipelineStats` | stable | 0.1.0 | |
| `PipelineMetrics` | experimental | 0.5.0 | Per-stage timings and chunk size distribution. |
| `Chunk` | stable | 0.1.0 | `code_language` is experimental. |
| `ChunkMetadata` | stable | 0.1.0 | `code_language` is experimental. |
| `DedupeResult` | stable | 0.1.0 | |
| `PreembedError` | stable | 0.1.1 | |
| `Tokenizer` | stable | 0.1.0 | |
| `Scorer` | stable | 0.1.0 | |
| `OffsetTokenizer` | stable | 0.3.0 | |
| `clean_text` | stable | 0.1.0 | |
| `chunk_text` | stable | 0.1.0 | `mode="semantic"` is experimental. |
| `chunk_spans` | stable | 0.2.0 | |
| `dedupe_chunks` | stable | 0.1.0 | |
| `score_chunks` | stable | 0.1.0 | `config=` is experimental. |
| `register_scorer` | stable | 0.1.0 | |
| `clear_scorers` | stable | 0.1.0 | |
| `register_cleaner` | stable | 0.2.0 | |
| `clear_cleaners` | stable | 0.2.0 | |
| `register_score_rule` | stable | 0.2.0 | |
| `clear_score_rules` | stable | 0.2.0 | |
| `DocumentInfo` | experimental | 0.4.0 | Passed to `keep` and `group` functions. |
| `DuplicateInfo` | experimental | 0.4.0 | |
| `DocumentError` | experimental | 0.5.0 | |
| `ScoreConfig` | experimental | 0.5.0 | Field names and defaults may change. |

### Framework adapters

Import these from their module; the framework is only imported when you do. See [integrations.md](integrations.md).

| Name | Module | Status | Since |
|---|---|---|---|
| `PreembedTextSplitter` | `preembed.integrations.langchain` | stable | 0.2.0 |
| `PreembedDocumentTransformer` | `preembed.integrations.langchain` | stable | 0.2.0 |
| `PreembedNodeParser` | `preembed.integrations.llamaindex` | stable | 0.2.0 |
| `PreembedFilter` | `preembed.integrations.llamaindex` | stable | 0.2.0 |

### Progress helpers

Import from `preembed.progress`; tqdm is only imported when you call it (`pip install "preembed[progress]"`). Progress callbacks' `elapsed` and `remaining` keyword arguments are experimental.

| Name | Module | Status | Since |
|---|---|---|---|
| `tqdm_progress` | `preembed.progress` | experimental | 0.5.0 |
| `TqdmProgress` | `preembed.progress` | experimental | 0.5.0 |

### Web page extraction

Import from `preembed.web`; the extractor is only imported when used (`pip install "preembed[trafilatura]"` or `"preembed[resiliparse]"`).

| Name | Module | Status | Since |
|---|---|---|---|
| `extract_main_content` | `preembed.web` | experimental | Unreleased |
| `HTML_EXTRACTORS` | `preembed.web` | experimental | Unreleased |
| `clean_main_content` | `preembed.web` | experimental | Unreleased |

## Versioning and deprecation

preembed follows [SemVer](https://semver.org/). Before 1.0, the minor version plays the role of the major version: **0.x minor releases may contain breaking changes**, and patch releases (0.x.y) never do. Pin an exact version in production.

A stable name or parameter is not removed or renamed without warning:

1. It is marked deprecated and emits a `DeprecationWarning` naming the replacement, the version it was deprecated in, and the version it will be removed in.
2. It keeps working, with the warning, for at least one minor release.
3. It is removed no earlier than the release named in the warning.

Each step is listed in the [changelog](https://github.com/AdityaMunot/preembed/blob/main/CHANGELOG.md) and [MIGRATING.md](MIGRATING.md). Nothing is deprecated at the moment.

## What counts as breaking

A change is breaking if code or an index built on the previous release can behave differently:

- removing or renaming a public name, parameter, field, CLI flag, or exit code;
- changing a parameter default, the type of an argument or result, or the exception raised for an input;
- **changing output for the same input and configuration**: cleaned text, chunk boundaries or offsets, which chunks dedupe removes, or scores. Chunk boundary changes mean existing embeddings no longer line up with new chunks, so they are called out in the changelog with a re-index note even when no code changes.

Not breaking: new names, new optional parameters with defaults that keep old behavior, new result fields with defaults, new warning labels, and performance changes with identical output. Bug fixes can change output; patch releases avoid fixes that move chunk boundaries, and any that do ship in a minor release with the same re-index note.
