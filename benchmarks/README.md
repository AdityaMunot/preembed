# Benchmarks

Two benchmarks compare preembed with common Python alternatives:

- `run_benchmarks.py`: speed and quality on a synthetic corpus with known duplicates and boilerplate.
- `real_docs.py`: what reaches the embedder and the retriever on a real, versioned docs folder.

All competitor libraries are optional (`pip install -e ".[bench]"`); missing ones are skipped with a note.

## Synthetic corpus

```bash
pip install -e ".[bench]"
python benchmarks/run_benchmarks.py --docs 2000
```

The report prints to stdout, and full results (every repeat, machine details, library versions) are written to `benchmarks/results/`. Use `--source PATH` to time your own documents, and `--help` for all options.

**Corpus.** `corpus.py` generates a deterministic mix of markdown (headings, lists, code fences), HTML pages wrapped in `script`, `style`, `nav`, `footer`, and cookie-banner markup, and noisy logs. 15% of documents are injected duplicates, split evenly between exact copies, reformatted copies (CRLF and trailing whitespace), and near copies (about 1% of words changed). Each boilerplate region carries a unique marker so leakage can be counted.

**Method.** One process, one warmup, median of 3 runs. Chunkers all receive the same cleaned text and target 256 words with 32 overlap (LangChain's character splitter gets the equivalent character count); the token table uses tiktoken `cl100k_base`, with special-token text treated as plain text everywhere. Dedupe rows all receive the same preembed chunks. The quality table compares `Pipeline.run` with BeautifulSoup + LangChain + exact-set dedupe.

Measured on an Apple M5 Pro, macOS 27.2.1, CPython 3.12.2, with preembed `main` after 0.4.0 (the 0.5.0 candidate), beautifulsoup4 4.15.0, langchain-text-splitters 1.2.0, semchunk 4.1.1, chonkie 1.7.0, tiktoken 0.14.0, and datasketch 2.0.0. Corpus: 2,000 documents, 21.5 MB.

### Cleaning (21.5 MB, all documents)

| implementation | median (s) | MB/s |
|---|---:|---:|
| preembed `clean_text` | 0.053 | 410 |
| preembed `clean_text(preserve_structure=True)` | 0.060 | 359 |
| stdlib regex (script/style + tags) | 0.285 | 76 |
| BeautifulSoup (`html.parser`) `get_text` | 0.431 | 50 |

### Chunking, word units (256 words, overlap 32)

| implementation | unit | median (s) | MB/s | chunks | mean words | max words |
|---|---|---:|---:|---:|---:|---:|
| preembed `chunk_text` | 256 words | 0.035 | 585 | 12483 | 222 | 256 |
| LangChain `RecursiveCharacterTextSplitter` | 2168 chars | 0.047 | 436 | 11681 | 220 | 315 |
| semchunk (word counter) | 256 words | 0.504 | 41 | 16352 | 169 | 249 |
| chonkie `TokenChunker(word)` | 256 words | 0.301 | 69 | 11038 | 248 | 294 |
| chonkie `RecursiveChunker(word)`, no overlap | 256 words | 0.151 | 137 | 11325 | 215 | 259 |

### Chunking, token units (cl100k_base, 256 tokens, overlap 32, first 100 documents)

| implementation | median (s) | MB/s | chunks | mean tokens | max tokens |
|---|---:|---:|---:|---:|---:|
| preembed `chunk_text(mode="token")` | 0.140 | 7.8 | 1286 | 234 | 256 |
| LangChain recursive (tiktoken) | 0.110 | 9.9 | 1217 | 222 | 255 |
| semchunk (tiktoken) | 0.042 | 26.0 | 1834 | 165 | 211 |
| chonkie `TokenChunker` (tiktoken) | 0.044 | 25.1 | 1225 | 246 | 256 |

### Dedupe (12483 preembed chunks)

| implementation | median (s) | removed |
|---|---:|---:|
| preembed `dedupe_chunks` (exact + normalized + near @ 0.9) | 0.216 | 1876 |
| preembed `dedupe_chunks` (exact only) | 0.023 | 1402 |
| Python `dict.fromkeys` (exact) | 0.0006 | 1402 |
| Python set, casefold + whitespace normalized | 0.090 | 1402 |
| datasketch `MinHashLSH` (3-gram, 128 perm, 0.9) | 2.766 | 1805 |

### End-to-end (2000 files from disk)

| pipeline | median (s) | MB/s | docs/s | output chunks |
|---|---:|---:|---:|---:|
| preembed `Pipeline.run` (clean + chunk + dedupe + score) | 0.771 | 27.9 | 2593 | 10607 |
| bs4 + LangChain + exact dedupe | 0.575 | 37.5 | 3480 | 10847 |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 0.579 | 37.2 | 3455 | 10825 |

### Quality (synthetic ground truth; 100 exact, 100 reformatted, 100 near duplicates injected)

| pipeline | exact dup chunks removed | reformatted removed | near removed | original chunks removed | chunks with nav/footer marker | chunks with cookie-banner marker |
|---|---:|---:|---:|---:|---:|---:|
| preembed `Pipeline.run` | 100% | 100% | 97.0% | 0 | 0% | 0% |
| bs4 + LangChain + exact dedupe | 100% | 28.7% | 31.4% | 16 | 6.6% / 6.5% | 6.6% |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 100% | 28.5% | 31.1% | 0 | 0% / 0% | 6.7% |

No pipeline leaked `<script>` or `<style>` content.

### Summary

- Cleaning is about 8x faster than BeautifulSoup, and word chunking is the fastest tested while emitting exact slices of the cleaned text.
- Near-duplicate removal is exact and about 13x faster than datasketch MinHashLSH, which is approximate. It removed nearly all reformatted and near copies; exact-set baselines kept about 70% of them.
- Token-mode chunking is within about 1.2x of LangChain and about 3x behind semchunk and chonkie, because preembed verifies every chunk against the token budget.
- End to end, preembed takes about 1.3x the time of the minimal BeautifulSoup + LangChain recipe while also removing near duplicates and scoring every chunk.
- preembed removes the cookie banner by its class name; the baselines keep it.

## Changes since 0.4.0

Same machine and corpus, 0.4.0 and the 0.5.0 candidate both built from source with `maturin develop --release`, runs interleaved, best of several runs (2,000 synthetic documents unless noted). Output is identical: 10,607 chunks and the same quality table.

| measurement | 0.4.0 | 0.5.0 candidate | change |
|---|---:|---:|---:|
| `clean_text` | 63.1 ms | 53.4 ms | 15% faster |
| `clean_text(preserve_structure=True)` | 71.0 ms | 61.1 ms | 14% faster |
| `chunk_text` (words) | 34.1 ms | 34.4 to 35.6 ms | within noise (1 to 4%) |
| `dedupe_chunks` | 222 ms | 214 ms | 3% faster |
| `Pipeline.run`, no dedupe or scoring | 279 ms | 269 ms | 4% faster |
| `Pipeline.run` | 756 ms | 735 ms | 3% faster |
| `Pipeline.run`, 100 MB synthetic | 4.0 s, 1,474 MB peak | 3.7 s, about 900 MB peak | 8% faster, about 40% less memory |
| `Pipeline.run`, 1 GB synthetic | | 64 s, 6.1 GB peak | |
| `Pipeline.stream`, 100 MB synthetic | 5.0 s, 74 MB peak, 27,312 chunks | 4.9 s, 356 MB peak, 25,978 chunks | removes duplicates across batches |

- Cleaning got faster with the linear-time scanner from the security audit.
- `run()` dedupes with the same native index as `stream()`, which returns ids instead of copying chunk text back to Python. For inputs up to about 190 MB the index ranks shingles over the whole input once (`DedupeIndex.add(chunks, snapshot=True)`) instead of re-ranking as it grows; larger inputs keep the incremental re-ranking, which is slower but bounded in memory.
- `stream()` in 0.4.0 missed 1,334 duplicates that crossed batch boundaries; it now keeps exactly the chunks `run()` keeps, and its memory grows with the unique content retained.
- Adding semantic mode stopped the compiler from inlining a word-splitting helper into word mode (about 12% slower chunking); it is now forced inline.
- Code-block language detection runs in Rust, and frontmatter detection exits early for documents without it.

## Real corpus: a versioned docs folder

The crewAI docs keep a copy of every page for each release. `real_docs.py` ingests the English pages at commit [`02b55fe`](https://github.com/crewAIInc/crewAI/tree/02b55fea7471c8f6f1efd3e9696ca29ddfab2313/docs) (12,915 files, 65 releases, 114.8 MB) the way a RAG pipeline would, then runs 208 BM25 queries: each latest page's frontmatter description, with that page as the expected answer.

```bash
git clone --filter=blob:none --sparse https://github.com/crewAIInc/crewAI.git
git -C crewAI sparse-checkout set docs
git -C crewAI checkout 02b55fea7471c8f6f1efd3e9696ca29ddfab2313
python benchmarks/real_docs.py crewAI/docs --lang en
```

Every recipe chunks at 512 `cl100k_base` tokens with 64 overlap. *Redundant* means a top-5 result whose 5-word shingles have Jaccard similarity of at least 0.8 with a higher-ranked result. Times are from a single run and vary by a few seconds; the other columns are deterministic.

| recipe | seconds | chunks | tokens to embed | hit@5 | redundant in top-5 | distinct pages in top-5 |
|---|---:|---:|---:|---:|---:|---:|
| LangChain recursive splitter | 12.3 | 65,416 | 27.90M | 97% | 78% | 1.0 |
| LlamaIndex SentenceSplitter | 23.8 | 70,216 | 27.97M | 97% | 78% | 1.0 |
| chonkie TokenChunker | 5.0 | 63,689 | 29.37M | 97% | 78% | 1.0 |
| LangChain + exact content-hash dedupe | 12.4 | 2,370 | 0.93M | 100% | 10% | 3.0 |
| LangChain + datasketch MinHashLSH (0.9) | 24.4 | 2,221 | 0.86M | 100% | 5% | 3.2 |
| preembed `Pipeline` | 25.8 | 1,878 | 0.81M | 100% | 5% | 3.2 |
| preembed `Pipeline`, latest version per page (`keep` + `group`) | 4.7 | 1,118 | 0.47M | 100% | 0% | 3.8 |

- Without dedupe, 78% of top-5 results are copies, so an agent sees about one distinct page per query, and the index holds about 31x more vectors.
- LangChain's `index()` and the LlamaIndex docstore hash content together with metadata. The source path differs between release folders, so neither removes these copies.
- A plain content hash removes most of them. preembed keeps about 21% fewer chunks than the hash and 15% fewer than MinHash, while also cleaning and scoring. Frontmatter syntax is dropped but each page's title and description stay as text; 0.4.0 kept the whole block (2,145 chunks), and stripping it entirely lowers hit@5 to 90% because those descriptions are what the queries ask about.
- With `keep` and `group`, preembed reads one version of each page, preferring the newest release that has it (212 files here): no redundant results and more distinct pages per query. hit@5 does not check which version was retrieved.

## Scale and memory

`scale.py` measures throughput, peak RSS and chunk quality of `Pipeline.run()` and `Pipeline.stream()` on a large folder. Each mode runs in a fresh subprocess, so peak RSS (`getrusage`) is per mode; `--tracemalloc` adds the peak of Python allocations. The default corpus is the WikiText-103 raw train split (Wikipedia articles, CC BY-SA), downloaded once into `benchmarks/.cache/` and written as one markdown file per article. One copy is about 511 MB; larger sizes repeat it, so the extra passes are exact duplicates. `--synthetic` works offline: `corpus.py`-style markdown, HTML and log documents with `--duplicate-rate` copies (exact, reformatted, near).

```bash
python benchmarks/scale.py --size-mb 100 --modes run,stream,stream-nodedupe
python benchmarks/scale.py --size-mb 1024 --modes stream
python benchmarks/scale.py --synthetic --size-mb 1024 --duplicate-rate 0.15
python benchmarks/scale.py --synthetic --size-mb 100 --workers 4
```

Measured on an Apple M5 Pro (24 GB), macOS 27.2.1, CPython 3.12.2, default `Pipeline()` (512 words, overlap 64, dedupe and scoring on), `batch_size=50`. Synthetic `run`/`stream` rows were re-measured on the 0.5.0 candidate; the WikiText and no-dedupe rows are from the first scale run (before the cleaning and code-block speedups, so slightly conservative). `stream-nodedupe` is `stream()` with `dedupe=False`, the floor without the dedupe index. One run each; the Python peak column comes from a separate `--tracemalloc` run.

| corpus | mode | seconds | MB/s | peak RSS (MB) | Python peak (MB) | chunks kept | duplicates removed |
|---|---|---:|---:|---:|---:|---:|---:|
| WikiText, 100 MB, 5,999 files | `run` | 7.4 | 13.5 | 1,029 | 472 | 54,792 | 180 |
| | `stream` | 7.6 | 13.1 | 612 | 25 | 54,792 | 180 |
| | `stream`, no dedupe | 5.1 | 19.7 | 62 | 19 | 54,972 | 0 |
| synthetic, 100 MB, 15% duplicate docs | `run` | 3.7 | 27.0 | 921 | | 25,978 | 4,722 |
| | `stream` | 4.9 | 20.6 | 360 | | 25,978 | 4,722 |
| | `stream`, no dedupe | 3.6 | 27.6 | 57 | | 30,700 | 0 |
| WikiText repeated, 1,024 MB, 58,997 files | `run` | 51.8 | 19.8 | 5,698 | | 277,736 | 285,319 |
| | `stream` | 57.9 | 17.7 | 2,579 | | 277,736 | 285,319 |
| | `stream`, no dedupe | 47.8 | 21.4 | 173 | | 563,055 | 0 |
| synthetic, 1,024 MB, 101,647 files | `run` | 63.8 | 16.1 | 6,097 | | 267,579 | 46,972 |
| | `stream` | 75.7 | 13.5 | 2,703 | | 267,579 | 46,972 |
| | `stream`, no dedupe | 38.8 | 26.4 | 254 | | 314,551 | 0 |

`run` and `stream` keep identical chunks. Quality barely moves with scale: on 100 MB of WikiText, 54,381 of 54,792 kept chunks score at least 0.8 and 1 scores below 0.5; at 1 GB, 276,107 of 277,736 score at least 0.8 and 3 below 0.5. Without dedupe, 58 chunks of the 1 GB corpus score below 0.5, since dedupe also drops repeated low-quality chunks. All but one synthetic chunk score at least 0.8. Every result file also has the full score histogram and the RSS curve after each batch.

**Parallel documents (`--workers`, `Pipeline(max_workers=N)`).** Threads overlap reading, cleaning and chunking (the native calls release the GIL); dedupe and scoring stay sequential. On the 100 MB synthetic corpus, same machine, one run each:

| workers | `run` seconds | `stream` seconds | read + clean + chunk phase of `run` (seconds) |
|---:|---:|---:|---:|
| 1 | 5.1 | 5.6 | 1.59 |
| 2 | 4.8 | 5.1 | 0.97 |
| 4 | 4.6 | 4.9 | 0.90 |
| 8 | 4.9 | 5.2 | 1.01 |

The per-document phase gets about 1.8x faster, but here dedupe and scoring take about two thirds of the run, so end to end gains 10 to 15%. Python-side work per document (file opens, code-block scan, metadata) still holds the GIL, so more than 4 threads do not help. Output is identical for every worker count.

**Where the memory goes.**

- `stream()` without dedupe is flat: 60 MB at 100 MB and 171 MB at 1 GB, mostly the interpreter, the file list and one batch.
- With dedupe, the native `DedupeIndex` is nearly all of the rest. It keeps 8 bytes per word of every retained chunk, plus posting lists and a shingle frequency snapshot. Peak RSS grows by about 4.7 to 5.5 MB per MB of new WikiText and about 2.3 MB per MB of synthetic input (its vocabulary is smaller and chunks repeat). Duplicates add nothing: the second WikiText pass is removed without growing the index (2.6 GB peak after 1 GB, of which about 511 MB is unique). The peak sits well above the steady size because the shingle vector grows by doubling and each frequency rebuild sorts a full copy of it. Python's share in `stream()` is small: one `ChunkMetadata` per retained chunk (25 MB Python peak at 100 MB).
- `run()` holds every chunk string, its metadata and its scored `Chunk` (about 4.7x the input in Python allocations on WikiText) and builds the dedupe index on top, so it needs about 5.5 to 10x the corpus size. The index is released before scoring. Use `stream()` above a few hundred MB.
- `run()` used to dedupe through `dedupe_chunks`, which copies each chunk into the native core and returns retained and removed text back to Python (removed text twice). It now uses the same `DedupeIndex` as `stream()`, which returns only ids. Same output; peak RSS on 100 MB of synthetic input fell from 1,419 MB to 705 MB, and on 1 GB from 11.6 GB to 6.2 GB. Releasing the index before scoring accounts for part of that (809 to 705 MB at 100 MB, 6,636 to 6,160 MB at 1 GB).

## Caveats

- Absolute timings come from one machine and vary between runs; ratios are more stable.
- Chunkers count size differently (characters, words, or tokens), so chunk counts are not directly comparable.
- The baselines do less work: preembed also normalizes Unicode, tracks offsets, and scores chunks.
- In `real_docs.py`, preembed rows include copying and reading the files from disk; the other recipes receive the text in memory.
- BM25 keeps the retrieval test offline and deterministic. Duplicate chunks crowd an embedding retriever's results in the same way.
