---
title: "preembed: clean, chunk, dedupe and score documents for RAG"
description: Python library and CLI with a Rust core that cleans, chunks, deduplicates and scores documents locally before you embed them for RAG.
hide:
  - navigation
  - toc
---

<div class="pe-hero" markdown>

<svg class="pe-hero__logo" viewBox="215 340 900 520" aria-hidden="true"><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="14" d="M385 700H238V466H350L408 524V552M350 466V524H408"/><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="14" d="M278 565H368M278 604H368M278 643H368"/><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="14" d="M392 462V360H502L558 416V572M502 360V414H558"/><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="14" d="M432 462H518M436 501H518M440 541H518"/><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="14" d="M414 580H525L583 638V815H414ZM525 580V636H583"/><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="14" d="M456 680H542M456 719H542M456 758H542"/><path stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" fill="none" stroke-width="28" d="M614 436V838L798 676V598Z"/><rect x="798" y="587" width="124" height="100" rx="12" fill="currentColor"/><path fill="#22d3ee" d="M975 490Q981.4 523.6 1015 530Q981.4 536.4 975 570Q968.6 536.4 935 530Q968.6 523.6 975 490ZM1034 573Q1043.92 625.08 1096 635Q1043.92 644.92 1034 697Q1024.08 644.92 972 635Q1024.08 625.08 1034 573ZM963 702Q969.4 735.6 1003 742Q969.4 748.4 963 782Q956.6 748.4 923 742Q956.6 735.6 963 702Z"/></svg>

# preembed

<p class="pe-hero__tagline">Clean, chunk, deduplicate and score documents before you embed them, so your RAG index holds less repeated and boilerplate text.</p>

[Get started](getting-started.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/AdityaMunot/preembed){ .md-button }

<span class="pe-hero__install">pip install preembed</span>

</div>

preembed is a Python library and CLI with a Rust core. It sits between your raw documents and your vector store: it strips HTML boilerplate, splits text into structure-aware chunks, removes exact and near-duplicate chunks, and scores what remains, so you can see and gate corpus quality before you pay to embed it. Everything runs locally; preembed does not embed, call an API, or send data anywhere.

<div class="pe-stats">
  <div class="pe-stat"><span class="pe-stat__value">65,416 → 1,878</span><span class="pe-stat__label">chunks on the crewAI docs (65 releases); exact-hash dedupe alone: 2,370</span></div>
  <div class="pe-stat"><span class="pe-stat__value">~16×</span><span class="pe-stat__label">faster near-dedupe than datasketch MinHash</span></div>
  <div class="pe-stat"><span class="pe-stat__value">~10×</span><span class="pe-stat__label">faster HTML cleaning than BeautifulSoup</span></div>
  <div class="pe-stat"><span class="pe-stat__value">0</span><span class="pe-stat__label">required dependencies</span></div>
</div>

<small>Numbers from the [benchmarks](benchmarks.md). How much preembed removes depends on how much repeated text your corpus has: most of a versioned docs folder, little on clean single-version docs.</small>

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
