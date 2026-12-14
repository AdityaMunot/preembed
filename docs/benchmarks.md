---
description: Speed, memory and chunk reduction of preembed against common Python alternatives on synthetic and real corpora.
---

# Benchmarks

Measured on a single arm64 machine with preembed 0.5.0. Absolute times depend on hardware; compare the ratios. See [Changes since 0.4.0](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#changes-since-040) for what got faster or slower. Methodology, every table, library versions, and how to reproduce the runs are in [benchmarks/README.md](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md).

How much preembed removes depends on how much duplication the corpus has: most of a versioned docs folder, close to nothing on clean single-version docs such as FastAPI's or pydantic's ([generalization](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#generalization-clean-single-version-docs)).

## Synthetic corpus (2,000 documents, about 21 MB)

| Task | preembed | Comparison |
|---|---|---|
| HTML cleaning | 0.043 s (`clean_text`) | BeautifulSoup (`html.parser`) `get_text`: 0.431 s (about 10x slower); stdlib regex: 0.280 s (about 6x slower) |
| Near-duplicate removal (12,597 chunks) | 0.140 s, verified Jaccard at 0.9 on 3-word shingles | datasketch `MinHashLSH`, same shingles: 2.30 s (about 16x slower), with or without an exact check |
| Word chunking (256 words) | 0.032 s | LangChain recursive splitter: 0.045 s |
| Token chunking (cl100k_base, 100 documents) | 0.143 s, every chunk verified, headings kept with their body | chonkie `TokenChunker`: 0.041 s (about 3.5x faster) |
| End to end, 2,000 files | 0.369 s, with near-dedupe and scoring | BeautifulSoup + LangChain + exact dedupe: 0.589 s |

On injected duplicates (about 43 documents of each kind, so read these as rough levels), `Pipeline.run` removed 100% of exact and reformatted copies and 93% of copies with 1% of words changed, but only 27% with 5% changed, none with 15% changed, 39% with sentences inserted or deleted, and 3% with sections reordered: it catches light edits, not rewrites. BeautifulSoup + LangChain + exact dedupe removed 12% of reformatted and about 23% of 1% copies. No navigation or footer markers were left in preembed's chunks; cookie banners whose class names are in its list were removed, and banners with held-out names (such as `cc-window` or `onetrust-banner-sdk`) leaked into 3.6% of chunks, as they did for the baselines.

## Real corpus: a versioned docs folder

The crewAI docs keep a copy of every page for each of 65 releases. Standard LangChain, LlamaIndex, and chonkie splitters produce about 65,000 chunks, 78% of top-5 BM25 results repeat a higher-ranked result, and 74 to 82% of queries find the current release's page in the top 5. Any dedupe fixes most of this on this test: a plain content hash or datasketch MinHash already reaches 99 to 100% version-aware hit@5, because the queries are the pages' own descriptions. What is distinctive about preembed: with `keep` and `group` selecting the latest version of each page it keeps 1,120 chunks with no redundant top-5 results in 1.7 s, and without them it keeps 1,886 chunks, fewer than hash (2,370) or MinHash (2,190 to 2,215) dedupe ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#real-corpus-a-versioned-docs-folder)).

## Web pages

On 181 real news and blog pages with hand-labelled article text ([Zyte article extraction benchmark](https://github.com/scrapinghub/article-extraction-benchmark)), preembed's own cleaner reached F1 0.808 in 0.12 s: about 11x faster than BeautifulSoup `get_text` (F1 0.665) but about 2.7x slower than selectolax with tag dropping (F1 0.795). Main-content extractors are far more precise: with `html_extractor="trafilatura"` preembed reaches F1 0.957, and with `"resiliparse"` F1 0.897 at the default cleaner's speed ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#web-pages-main-content-extraction), [guide](guides/web-pages.md)).

## Parallel documents

With `max_workers=4`, a whole run on the 100 MiB synthetic corpus is about 20% faster (1.76 s to 1.40 s); dedupe and scoring stay sequential ([details](guides/parallel.md#how-much-faster)).

## Scale and memory

`benchmarks/scale.py` measures throughput and peak memory on 100 MiB and 1,024 MiB folders (single runs). On the 1,024 MiB synthetic corpus, `Pipeline.stream()` keeps the same chunks as `run()` with 1,612 MiB peak RSS against 2,958 MiB, at 36.0 MiB/s (`run()`: 48.8 MiB/s). Stream memory comes almost entirely from the dedupe index, which grows with unique retained content; without dedupe it peaks at 254 MiB for 1,024 MiB ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#scale-and-memory)).
