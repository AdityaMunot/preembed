---
hide:
  - navigation
  - toc
---

<div class="pe-hero" markdown>

<svg class="pe-hero__logo" viewBox="0 0 48 48" fill="none" aria-hidden="true"><path d="M4 9h8v18H4z" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/><path d="M10 5h8v18h-8" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round"/><path d="M7 15h2M7 19h2M13 11h2M13 15h2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><path d="M20 9l13 12v4L20 37z" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round"/><rect x="32" y="21" width="5" height="4" rx="1" fill="currentColor"/><path d="M43 16l1.3 2.7L47 20l-2.7 1.3L43 24l-1.3-2.7L39 20l2.7-1.3z" fill="#22d3ee"/><path d="M42 27l.9 1.8 1.8.9-1.8.9-.9 1.8-.9-1.8-1.8-.9 1.8-.9z" fill="#22d3ee"/></svg>

# preembed

<p class="pe-hero__tagline">Clean, chunk, deduplicate and score documents before you embed them, so your RAG index holds less repeated and boilerplate text.</p>

[Get started](getting-started.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/AdityaMunot/preembed){ .md-button }

<span class="pe-hero__install">pip install preembed</span>

</div>

preembed is a Python library and CLI with a Rust core. It sits between your raw documents and your vector store: it strips HTML boilerplate, splits text into structure-aware chunks, removes exact and near-duplicate chunks, and scores what remains, so you can see and gate corpus quality before you pay to embed it. Everything runs locally; preembed does not embed, call an API, or send data anywhere.

<div class="pe-stats">
  <div class="pe-stat"><span class="pe-stat__value">65,416 → 1,878</span><span class="pe-stat__label">chunks on the crewAI docs (65 releases)</span></div>
  <div class="pe-stat"><span class="pe-stat__value">~16×</span><span class="pe-stat__label">faster near-dedupe than datasketch MinHash</span></div>
  <div class="pe-stat"><span class="pe-stat__value">~10×</span><span class="pe-stat__label">faster HTML cleaning than BeautifulSoup</span></div>
  <div class="pe-stat"><span class="pe-stat__value">0</span><span class="pe-stat__label">required dependencies</span></div>
</div>

<small>Numbers from the [benchmarks](benchmarks.md) on an Apple M5 Pro. How much preembed removes depends on how much repeated text your corpus has: most of a versioned docs folder, little on clean single-version docs.</small>

## Quickstart

=== "Command line"

    ```bash
    pip install preembed
    preembed check path/to/docs            # what would reach the embedder
    preembed export path/to/docs -o chunks.jsonl --min-score 0.5
    ```

    No install needed to try it: `uvx preembed check path/to/docs`.

=== "Python"

    ```python
    from preembed import Pipeline

    result = Pipeline(chunk_size=512, overlap=64).run("path/to/docs")
    for chunk in result.scored_chunks:
        print(chunk.source_document, chunk.score, chunk.warnings)
    ```

=== "LangChain"

    ```bash
    pip install "preembed[langchain]"
    ```

    ```python
    from langchain_core.documents import Document

    from preembed.integrations.langchain import PreembedTextSplitter

    documents = [Document(page_content="<h1>Refunds</h1><p>Issued within 14 days.</p>")]
    splitter = PreembedTextSplitter(chunk_size=512, chunk_overlap=64)
    docs = splitter.split_documents(documents)
    ```

## How it works

<div class="grid cards" markdown>

-   :material-broom:{ .lg .middle } __Clean__

    ---

    Reduces frontmatter to its title and description, strips HTML tags, scripts, navigation, footers and cookie banners, and normalizes whitespace and Unicode.

    [:octicons-arrow-right-24: Cleaning](guides/cleaning.md)

-   :material-content-cut:{ .lg .middle } __Chunk__

    ---

    Splits on headings, code fences, paragraphs and optionally sentences, up to `chunk_size` words or tokens. Every chunk is an exact slice of the cleaned text.

    [:octicons-arrow-right-24: Chunking](guides/chunking.md)

-   :material-content-duplicate:{ .lg .middle } __Dedupe__

    ---

    Removes exact, formatting-only and near-duplicate chunks, and lets you choose which copy or version of a document to keep.

    [:octicons-arrow-right-24: Deduplication](guides/dedupe.md)

-   :material-star-check-outline:{ .lg .middle } __Score__

    ---

    Rates each chunk from 0 to 1 on length, information density and structure, with warning labels you can filter on.

    [:octicons-arrow-right-24: Scoring](guides/scoring.md)

-   :material-chart-box-outline:{ .lg .middle } __Report__

    ---

    Writes JSON, Markdown or a standalone HTML dashboard, and logs why each document or chunk was dropped.

    [:octicons-arrow-right-24: Observability](guides/observability.md)

-   :material-database-arrow-right-outline:{ .lg .middle } __Scale__

    ---

    Streams large folders batch by batch, removes duplicates across batches, and uses several threads for reading, cleaning and chunking.

    [:octicons-arrow-right-24: Large corpora](guides/streaming.md)

</div>

## Where to go next

<div class="grid cards" markdown>

-   :material-rocket-launch-outline: [__Getting started__](getting-started.md): install, CLI and Python quickstarts, Docker.
-   :material-notebook-outline: [__Tutorial notebook__](https://github.com/AdityaMunot/preembed/blob/main/examples/tutorial.ipynb): an end-to-end walk through the sample corpus.
-   :material-api: [__Python API__](reference/api.md) and [__command line__](reference/cli.md) reference.
-   :material-cog-outline: [__Configuration files__](guides/configuration.md): save and reload pipeline settings.
-   :material-speedometer: [__Benchmarks__](benchmarks.md): speed and quality against common alternatives.
-   :material-shield-check-outline: [__Security__](security.md): threat model and how to report a vulnerability.

</div>

!!! note "Docs track `main`"
    This site is built from the `main` branch. Features listed under *Unreleased* in the [changelog](https://github.com/AdityaMunot/preembed/blob/main/CHANGELOG.md) are not yet on PyPI; install from source (`pip install git+https://github.com/AdityaMunot/preembed`, which needs a Rust toolchain) to use them early.

!!! warning "Pre-1.0"
    A minor release can change chunk boundaries and cleaning output. Pin an exact version in production and read [Migrating](MIGRATING.md) before upgrading.
