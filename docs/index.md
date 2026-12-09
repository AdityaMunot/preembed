# preembed

<p align="center">
  <img src="https://raw.githubusercontent.com/AdityaMunot/preembed/main/assets/logo.png" alt="preembed" width="320">
</p>

Clean, chunk, deduplicate, and score documents before embedding.

preembed is a Python library and CLI with a Rust core. It sits between your raw documents and your vector store: it strips HTML boilerplate, splits text into structure-aware chunks, removes exact and near-duplicate chunks, and scores what remains, so you can see and gate corpus quality before you pay to embed it. Everything runs locally; preembed does not embed, call an API, or send data anywhere.

```bash
pip install preembed
preembed check path/to/docs
```

```python
from preembed import Pipeline

result = Pipeline(chunk_size=512, overlap=64).run("path/to/docs")
for chunk in result.scored_chunks:
    print(chunk.source_document, chunk.score, chunk.warnings)
```

## How it works

| Stage | What it does | Guide |
|---|---|---|
| Clean | Reduces frontmatter to its title and description, strips HTML tags, scripts, navigation, footers, and cookie banners; normalizes whitespace and Unicode. | [Cleaning](guides/cleaning.md) |
| Chunk | Splits on headings, code fences, paragraphs, and optionally sentences, up to `chunk_size` words or tokens. | [Chunking](guides/chunking.md) |
| Dedupe | Removes exact, formatting-only, and near-duplicate chunks, and lets you choose which copy or version to keep. | [Deduplication](guides/dedupe.md) |
| Score | Rates each chunk from 0 to 1 on length, information density, and structure, with warning labels. | [Scoring](guides/scoring.md) |
| Report | Writes JSON, Markdown, or HTML diagnostics. | [Observability](guides/observability.md) |

## Where to go next

- [Getting started](getting-started.md): install, CLI and Python quickstarts, Docker.
- [Tutorial notebook](https://github.com/AdityaMunot/preembed/blob/main/examples/tutorial.ipynb): an end-to-end walk through the bundled sample corpus.
- [Python API reference](reference/api.md) and [command line reference](reference/cli.md).
- [Configuration files](guides/configuration.md): save and reload pipeline settings, share them with the CLI.
- [Benchmarks](benchmarks.md): speed and quality against common alternatives.
- [Security](security.md): threat model and how to report a vulnerability.

!!! note "Docs track `main`"
    This site is built from the `main` branch. Features listed under *Unreleased* in the [changelog](https://github.com/AdityaMunot/preembed/blob/main/CHANGELOG.md) are not yet on PyPI; install from source (`pip install git+https://github.com/AdityaMunot/preembed`, which needs a Rust toolchain) to use them early.

preembed is pre-1.0: a minor release can change chunk boundaries and cleaning output. Pin an exact version in production and read [Migrating](MIGRATING.md) before upgrading.
