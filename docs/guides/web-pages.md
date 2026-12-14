---
description: Keep only the main content of web pages before chunking, with trafilatura or resiliparse, and what each option costs in speed and quality.
---

# Web pages

preembed's cleaner removes tags, scripts, styles, navigation and footers, and elements whose class, id or role marks them as boilerplate. That works well on documentation and HTML you control. Arbitrary web pages are harder: menus, link lists, related stories and comments are often plain `<div>`s that only layout analysis can tell apart from the article.

For those, preembed can run a main-content extractor first and then clean, chunk, dedupe and score what it keeps. This is experimental; see [API stability](../API_STABILITY.md).

## Choosing an extractor

On 181 real news and blog pages ([Zyte article extraction benchmark](https://github.com/scrapinghub/article-extraction-benchmark), hand-labelled article text, scored with its own `evaluate.py`; details in [benchmarks/README.md](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#web-pages-main-content-extraction)):

| Setting | Time for 181 pages (31.5 MB) | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| default (`html_extractor=None`) | 0.12 s | 0.808 | 0.682 | 0.991 |
| `html_extractor="resiliparse"` | 0.11 s | 0.897 | 0.828 | 0.977 |
| `html_extractor="trafilatura"` | 1.12 s | 0.956 | 0.937 | 0.975 |

Precision is how much of the output is article text; recall is how much of the article is kept.

- **Default:** keeps almost all of the article, but about a third of its output is other page text that its rules cannot recognize. Good for docs, exports and HTML you control.
- **`"trafilatura"`:** the most precise, about 10x slower. Returns Markdown, so headings, lists, tables and code blocks reach the structure-aware chunker. Best for crawled or scraped pages.
- **`"resiliparse"`:** close to the default's speed with much better precision. Returns plain text, so headings are not marked. No wheels for musl-based Linux (Alpine).

## Using it

```bash
pip install "preembed[trafilatura]"     # or "preembed[resiliparse]"
preembed check crawl/ --html-extractor trafilatura
```

```python
from preembed import Pipeline

result = Pipeline(html_extractor="trafilatura").run("crawl/")
```

The extractor applies to `.html`, `.htm` and `.xhtml` files, after their reader runs; other files are read as usual. It needs `clean=True`, since the extracted text is cleaned as text. If it finds no main content (an index page of links, for example), the whole page is cleaned instead. Raw text passed to `run()` is not extracted. `html_extractor` is saved by `to_config()`. `preembed compare` keeps reading the raw files for its baseline, so it shows what extraction and cleaning change together.

## Pages already in memory

For an application that fetches pages itself, for example to answer a question from search results, extract and clean each page directly:

```python
from preembed import chunk_text, dedupe_chunks
from preembed.web import clean_main_content

pages = {"https://example.com/a": "<html>...</html>"}  # fetched by your application
chunks = []
for url, html in pages.items():
    text = clean_main_content(html, "trafilatura")
    chunks += [(url, chunk) for chunk in chunk_text(text, chunk_size=256, overlap=32)]
kept = dedupe_chunks([chunk for _, chunk in chunks])
```

`clean_main_content(html, extractor="trafilatura")` extracts the main content and cleans it as text, so a literal `<script>` in an article stays; when nothing is found it cleans the whole page as HTML. `extract_main_content(html, extractor)` returns the extracted text without cleaning it; do not pass that to `clean_text`, which would parse it as HTML again.
