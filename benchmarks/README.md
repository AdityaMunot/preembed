# Benchmarks

Three benchmarks compare preembed with common Python alternatives:

- `run_benchmarks.py`: speed and quality on a synthetic corpus with known duplicates and boilerplate.
- `real_docs.py`: what reaches the embedder and the retriever on a real, versioned docs folder.
- `generalization.py`: how much preembed removes from clean, single-version docs (FastAPI, pydantic).

How much preembed removes depends on how much duplication the corpus has. Versioned docs folders and scraped sites shrink a lot; clean single-version docs barely change (see [generalization](#generalization-clean-single-version-docs)).

All competitor libraries are optional; missing ones are skipped with a note. `pip install -e ".[bench]"` installs the exact versions behind the published tables (listed below); the LlamaIndex row of `real_docs.py` also needs `pip install -e ".[llamaindex]"`. Speed ratios and chunk counts depend on these versions, so with other versions expect different numbers.

## Synthetic corpus

```bash
pip install -e ".[bench]"
python benchmarks/run_benchmarks.py --docs 2000 --repeats 5
```

The report prints to stdout, and full results (every repeat, machine details, library versions) are written to `benchmarks/results/`. Use `--source PATH` to time your own documents, and `--help` for all options.

**Corpus.** `corpus.py` generates a deterministic mix of markdown (headings, lists, code fences), HTML pages wrapped in `script`, `style`, `nav`, `footer`, and cookie-banner markup, and noisy logs. 15% of documents are injected duplicates, split evenly between seven kinds of increasing difficulty: exact copies, reformatted copies (CRLF and trailing whitespace), 1%, 5% and 15% of words substituted in place, sentences inserted or deleted in prose paragraphs, and blocks reordered (HTML: whole `<h2>` sections inside `<main>`; markdown: blank-line separated blocks after the title; logs: lines). Edits never touch markup, headings, lists, code or boilerplate, so HTML stays well-formed. Cookie banners rotate through nine real-world class or id names: four contain a token preembed's cleaner looks for (`cookie-banner`, `cookie-consent`, `consent`, `gdpr-notice`) and five are held out (`cc-window`, `onetrust-banner-sdk`, `CybotCookiebotDialog`, `qc-cmp2-container`, `truste_overlay`). Each boilerplate region carries a unique marker so leakage can be counted. `--unicode` mixes accented, CJK, Cyrillic, Greek, Arabic, Hebrew and emoji words into the documents.

**Method.** One process, one warmup, median of 5 runs (`--repeats 5`; the script defaults to 3). Chunkers all receive the same cleaned text and target 256 words with 32 overlap (LangChain's character splitter gets the equivalent character count); the token table uses tiktoken `cl100k_base`, with special-token text treated as plain text everywhere. Dedupe rows all receive the same preembed chunks. The quality table compares `Pipeline.run` with BeautifulSoup + LangChain + exact-set dedupe.

Measured on a single arm64 machine with CPython 3.12.2 and preembed `main` after 0.4.0 (the 0.5.0 candidate), beautifulsoup4 4.15.0, langchain-text-splitters 1.2.0, semchunk 4.1.1, chonkie 1.7.0, tiktoken 0.14.0, and datasketch 2.0.0. All tables are from the current corpus (2,000 documents, 21.6 MB), measured 2026-12-10 on `main` at commit `240a820`, median of 5 runs.

### Cleaning (21.6 MB, all documents)

| implementation | median (s) | MB/s |
|---|---:|---:|
| preembed `clean_text` | 0.044 | 491 |
| preembed `clean_text(preserve_structure=True)` | 0.047 | 463 |
| stdlib regex (script/style + tags) | 0.283 | 76 |
| BeautifulSoup (`html.parser`) `get_text` | 0.421 | 51 |

### Chunking, word units (256 words, overlap 32)

| implementation | unit | median (s) | MB/s | chunks | mean words | max words |
|---|---|---:|---:|---:|---:|---:|
| preembed `chunk_text` | 256 words | 0.030 | 681 | 12583 | 222 | 256 |
| LangChain `RecursiveCharacterTextSplitter` | 2167 chars | 0.045 | 459 | 11757 | 220 | 315 |
| semchunk (word counter) | 256 words | 0.493 | 42 | 16435 | 169 | 249 |
| chonkie `TokenChunker(word)` | 256 words | 0.285 | 73 | 11115 | 248 | 294 |
| chonkie `RecursiveChunker(word)`, no overlap | 256 words | 0.141 | 147 | 11401 | 215 | 259 |

### Chunking, token units (cl100k_base, 256 tokens, overlap 32, first 100 documents)

| implementation | median (s) | MB/s | chunks | mean tokens | max tokens |
|---|---:|---:|---:|---:|---:|
| preembed `chunk_text(mode="token")` | 0.139 | 7.9 | 1290 | 234 | 256 |
| LangChain recursive (tiktoken) | 0.106 | 10.4 | 1219 | 222 | 255 |
| semchunk (tiktoken) | 0.041 | 26.9 | 1836 | 165 | 211 |
| chonkie `TokenChunker` (tiktoken) | 0.042 | 26.1 | 1227 | 246 | 256 |

### Dedupe (12,583 preembed chunks)

| implementation | median (s) | removed |
|---|---:|---:|
| preembed `dedupe_chunks` (exact + normalized + near @ 0.9) | 0.142 | 1022 |
| preembed `dedupe_chunks` (exact only) | 0.014 | 703 |
| Python `dict.fromkeys` (exact) | 0.0005 | 703 |
| Python set, casefold + whitespace normalized | 0.092 | 703 |
| datasketch `MinHashLSH` (128 perm, 0.9) | 2.272 | 957 |
| datasketch `MinHashLSH` + exact Jaccard check (0.9) | 2.293 | 933 |

Both datasketch rows use the same normalized 3-word shingles as preembed and build signatures with `MinHash.bulk`. The first removes a chunk whenever LSH returns a candidate; the second only when a candidate reaches 0.9 exact Jaccard, which is what preembed computes. The verified row removes fewer chunks than preembed because LSH misses some pairs at or above the threshold: a greedy exact Jaccard pass over all shingle-sharing pairs also removes 1022, the same as preembed.

### End-to-end (2000 files from disk)

| pipeline | median (s) | MB/s | docs/s | output chunks |
|---|---:|---:|---:|---:|
| preembed `Pipeline.run` (clean + chunk + dedupe + score) | 0.362 | 59.8 | 5531 | 11561 |
| bs4 + LangChain + exact dedupe | 0.598 | 36.1 | 3342 | 11429 |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 0.590 | 36.7 | 3391 | 11402 |

### Quality (synthetic ground truth; about 43 duplicate documents of each kind)

Share of chunks from injected duplicate documents that each pipeline removed, rounded to whole percent: with about 43 documents per kind (42 reordered), finer figures would be noise. The first two kinds have the same text as the source apart from whitespace; in the others the chunk text differs.

| pipeline | exact | reformatted | 1% words | 5% words | 15% words | sentences edited | blocks reordered | original chunks removed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *text differs from source?* | *no* | *whitespace only* | *yes* | *yes* | *yes* | *yes* | *yes* | |
| preembed `Pipeline.run` | 100% | 100% | 94% | 27% | 0% | 39% | 3% | 0 |
| bs4 + LangChain + exact dedupe | 100% | 12% | 23% | 1% | <1% | 19% | 1% | 16 |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 100% | 12% | 23% | 1% | <1% | 20% | 1% | 0 |

At a 0.9 Jaccard threshold on 3-word shingles, preembed catches light edits but not heavier rewrites: one substituted word in 20 already drops most chunk pairs below the threshold, and reordered blocks produce different chunks. Whether those should count as duplicates depends on the corpus.

Share of output chunks containing a boilerplate marker:

| pipeline | nav | footer | cookie banner, name in cleaner's list | cookie banner, held-out name |
|---|---:|---:|---:|---:|
| preembed `Pipeline.run` | 0% | 0% | 0% | 3.6% |
| bs4 + LangChain + exact dedupe | 6.7% | 6.6% | 2.9% | 3.8% |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 0% | 0% | 3.0% | 3.8% |

preembed removes banners whose class or id contains a token such as `cookie`, `consent` or `gdpr`; it keeps every held-out banner, the same as the baselines. No pipeline leaked `<script>` or `<style>` content. With `--unicode` (22.7 MB) preembed removes about 96%, 40%, 1%, 41% and 6% of the five edited kinds and leaks no in-list banner. With about 43 documents per kind, the harder kinds swing by 10 points or more between corpora, so read them as rough levels.

### Summary

- Cleaning is about 10x faster than BeautifulSoup with `html.parser` and about 6x faster than the stdlib regex baseline, and word chunking is the fastest tested while emitting exact slices of the cleaned text.
- Near-duplicate removal computes exact Jaccard on candidates and is about 16x faster than datasketch MinHashLSH on the same shingles, with or without an exact check. It removed all reformatted copies and 94% of 1% edits; exact-set baselines kept 77 to 88% of them. It removes few heavier edits (5% and 15% substitutions, reordered blocks).
- Token-mode chunking is about 1.3x slower than LangChain and about 3x behind semchunk and chonkie. preembed verifies every chunk against the token budget, but this cost has not been isolated from the rest of the chunker.
- End to end, preembed is about 1.65x faster than the minimal BeautifulSoup + LangChain + exact-set recipe (0.36 s against 0.60 s) while also removing near duplicates and scoring every chunk.
- preembed removes cookie banners whose class or id names are in its list; held-out names leak as they do for the baselines.

## Changes since 0.4.0

Same machine, 0.4.0 and the 0.5.0 candidate (commit `240a820`) both built from source with `maturin develop --release`, runs interleaved, best of 21 timings, on the 2,000-document synthetic corpus as it was before the harder duplicate kinds were added (21.5 MB) unless noted; 100 MiB rows are best of 2 fresh processes. Output is identical between the two versions for `run()` and the primitives (10,607 chunks); `stream()` output changes because it now removes duplicates across batches.

| measurement | 0.4.0 | 0.5.0 candidate | change |
|---|---:|---:|---:|
| `clean_text` | 65.5 ms | 43.4 ms | 34% faster |
| `clean_text(preserve_structure=True)` | 73.6 ms | 48.2 ms | 34% faster |
| `chunk_text` (words) | 34.3 ms | 30.3 ms | 12% faster |
| `dedupe_chunks` | 221 ms | 140 ms | 37% faster |
| `Pipeline.run`, no dedupe or scoring | 281 ms | 230 ms | 18% faster |
| `Pipeline.run` | 773 ms | 334 ms | 57% faster |
| `Pipeline.run`, 100 MiB synthetic | 3.83 s, 1,540 MiB peak RSS | 1.73 s, 356 MiB peak RSS | 55% faster, 77% less memory |
| `Pipeline.stream`, 100 MiB synthetic | 5.06 s, 72 MiB peak RSS, 27,312 chunks | 1.94 s, 216 MiB peak RSS, 25,978 chunks | 62% faster; removes duplicates across batches |

- Cleaning: a linear-time scanner (security audit) and memchr searches for tags and plain-text runs.
- Dedupe: the native index ranks shingles with compact 4-bit frequency counters, so re-ranking is one linear pass; normalization uses a lookup table, each word is hashed once, keys use one XXH3 pass, and similarity checks stop as soon as a candidate cannot reach the threshold.
- Scoring: one pass over the words (with an ASCII fast path) and whole-word boilerplate matching; the caller's strings are borrowed in batches instead of copied, and the duplicate count inside scoring is skipped for chunks dedupe already handled.
- `run()` passes chunks to the native core in batches instead of copying the whole corpus twice.
- `stream()` in 0.4.0 missed 1,334 duplicates that crossed batch boundaries; it now keeps exactly the chunks `run()` keeps, and its memory grows with the unique content retained (`near_duplicates=False` keeps it near flat: 40 MiB at 100 MiB).
- Word chunking: a word-splitting helper is forced inline again and reuses one buffer.

## Real corpus: a versioned docs folder

The crewAI docs keep a copy of every page for each release. `real_docs.py` ingests the English pages at commit [`02b55fe`](https://github.com/crewAIInc/crewAI/tree/02b55fea7471c8f6f1efd3e9696ca29ddfab2313/docs) (12,915 files, 65 releases, 114.8 MB) the way a RAG pipeline would, then runs 208 BM25 queries: each latest (`edge`) page's frontmatter description, with that page as the expected answer.

```bash
git clone --filter=blob:none --sparse https://github.com/crewAIInc/crewAI.git
git -C crewAI sparse-checkout set docs
git -C crewAI checkout 02b55fea7471c8f6f1efd3e9696ca29ddfab2313
python benchmarks/real_docs.py crewAI/docs --lang en
```

Every recipe chunks at 512 `cl100k_base` tokens with 64 overlap. The selected files are first copied to a staging folder (not timed); every recipe is then timed on reading those files and processing them, best of 3 runs. Dedupe rows built on the LangChain output include its time. *hit@5 (version-aware)* counts a hit only if a top-5 chunk comes from the queried page in the `edge` release; *hit@5 (any version)* also accepts the same page from an older release. *Redundant* means a top-5 result whose 5-word shingles have Jaccard similarity of at least 0.8 with a higher-ranked result. Measured 2026-12-10 at commit `240a820`; the MinHash rows use the same 3-word shingles as preembed.

| recipe | seconds | chunks | tokens to embed | hit@5 (version-aware) | hit@5 (any version) | redundant in top-5 | distinct pages in top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LangChain recursive splitter | 12.8 | 65,416 | 27.90M | 82% | 97% | 78% | 1.0 |
| LlamaIndex SentenceSplitter | 24.0 | 70,216 | 27.97M | 74% | 97% | 78% | 1.0 |
| chonkie TokenChunker | 5.4 | 63,689 | 29.37M | 80% | 97% | 78% | 1.0 |
| LangChain + exact content-hash dedupe | 12.9 | 2,370 | 0.93M | 99% | 100% | 10% | 3.0 |
| LangChain + datasketch MinHashLSH (0.9) | 23.7 | 2,190 | 0.85M | 100% | 100% | 4% | 3.2 |
| LangChain + MinHashLSH + exact Jaccard check (0.9) | 24.6 | 2,215 | 0.86M | 100% | 100% | 4% | 3.2 |
| preembed `Pipeline` | 21.7 | 1,878 | 0.81M | 100% | 100% | 5% | 3.2 |
| preembed `Pipeline`, latest version per page (`keep` + `group`) | 1.5 | 1,118 | 0.47M | 100% | 100% | 0% | 3.8 |

- Without dedupe, 78% of top-5 results are copies, so an agent sees about one distinct page per query, and the index holds about 31x more vectors. The copies also crowd out the current release: only 74 to 82% of queries get the `edge` page in the top 5.
- LangChain's `index()` and the LlamaIndex docstore hash content together with metadata. The source path differs between release folders, so neither removes these copies.
- A plain content hash removes most of them, and on this test hash and MinHash dedupe already reach 99 to 100% version-aware hit@5 (the queries are the pages' own descriptions), so hit@5 does not separate them from preembed. preembed keeps about 21% fewer chunks than the hash and 14 to 15% fewer than MinHash, while also cleaning and scoring. The dedupe rows keep the first copy in file order, and `edge` sorts before the `v*` folders, so they keep the current version. Frontmatter syntax is dropped but each page's title and description stay as text; 0.4.0 kept the whole block (2,145 chunks), and stripping it entirely lowers hit@5 to 90% because those descriptions are what the queries ask about.
- With `keep` and `group`, preembed reads one version of each page, preferring the newest release that has it (212 files here): no redundant results and more distinct pages per query. It is also fastest because it reads only those files.

## Generalization: clean single-version docs

The crewAI result comes from duplication: 65 copies of the docs. On docs that keep one version of each page, preembed has little to remove. `generalization.py` shallow-clones FastAPI and pydantic into `~/.cache/preembed-bench/` and chunks their docs with the same settings as above (512 `cl100k_base` tokens, overlap 64), with and without dedupe. Measured 2026-12-10 at preembed commit `ef2695c`.

```bash
python benchmarks/generalization.py --folder "crewAI edge/en=crewAI/docs/edge/en"
```

| corpus | commit | files | chunks without dedupe | removed by dedupe |
|---|---|---:|---:|---:|
| FastAPI `docs/en` | [`91a9707`](https://github.com/fastapi/fastapi/tree/91a970723a78d4d7fc0ec91f67a143c5eb61a616/docs/en) | 162 | 1,145 | 35 (3.1%): 34 exact, 1 formatting-only |
| pydantic `docs` | [`84e14d2`](https://github.com/pydantic/pydantic/tree/84e14d21349f98ac68a3de7d0df7d8904f591b5f/docs) | 97 | 484 | 0 |
| crewAI `docs/edge/en` (latest release only) | `02b55fe` | 212 | 1,118 | 0 |

34 of the 35 FastAPI removals are repeated chunks inside `release-notes.md`; the content pages lose nothing. preembed's gains depend on duplication in the corpus (versioned folders, scraped sites, exports with repeated pages) and are close to zero on clean single-version docs, where it mainly cleans and scores.

## Scale and memory

`scale.py` measures throughput, peak RSS and chunk quality of `Pipeline.run()` and `Pipeline.stream()` on a large folder. Each mode runs in a fresh subprocess, so peak RSS (`getrusage`) is per mode; `--tracemalloc` adds the peak of Python allocations. Before measuring, each subprocess runs the pipeline once on its first 20 documents (imports, regex compilation, native setup); `--no-warmup` skips that. The RSS growth column is a least-squares slope of the *current* RSS after each `stream()` batch over the last three quarters of the input, read with `psutil`, `/proc/self/statm` on Linux or `task_info` on macOS. `ru_maxrss` only rises, so a slope fitted on it follows one-off spikes; it is used only when none of those is available, and the report names the source. The default corpus is the WikiText-103 raw train split (Wikipedia articles, CC BY-SA), downloaded once into `benchmarks/.cache/` and written as one markdown file per article. One copy is about 511 MiB; larger sizes repeat it, so the extra passes are exact duplicates. `--synthetic` works offline: `corpus.py`-style markdown, HTML and log documents with `--duplicate-rate` copies (exact, reformatted, near).

```bash
python benchmarks/scale.py --size-mb 100 --modes run,stream,stream-nodedupe
python benchmarks/scale.py --size-mb 1024 --modes stream
python benchmarks/scale.py --synthetic --size-mb 1024 --duplicate-rate 0.15
python benchmarks/scale.py --synthetic --size-mb 100 --workers 4
```

All sizes in this section are binary MiB (1,048,576 bytes), as `scale.py` reports them. Measured on a single arm64 machine with 24 GB of RAM and CPython 3.12.2, default `Pipeline()` (512 words, overlap 64, dedupe and scoring on), `batch_size=50`. Synthetic rows were re-measured on 2026-12-10 at commit `240a820`; the WikiText rows are from the first scale run, before the 0.5.0 speedups, so they overstate time and memory. `stream-nodedupe` is `stream()` with `dedupe=False`, the floor without the dedupe index. One run each (not best of N); the Python peak column comes from a separate `--tracemalloc` run.

| corpus | mode | seconds | MiB/s | peak RSS (MiB) | Python peak (MiB) | chunks kept | duplicates removed |
|---|---|---:|---:|---:|---:|---:|---:|
| WikiText, 100 MiB, 5,999 files | `run` | 7.4 | 13.5 | 1,029 | 472 | 54,792 | 180 |
| | `stream` | 7.6 | 13.1 | 612 | 25 | 54,792 | 180 |
| | `stream`, no dedupe | 5.1 | 19.7 | 62 | 19 | 54,972 | 0 |
| synthetic, 100 MiB, 15% duplicate docs | `run` | 1.8 | 56.7 | 362 | | 25,978 | 4,722 |
| | `stream` | 2.0 | 49.0 | 226 | | 25,978 | 4,722 |
| | `stream`, no dedupe | 1.6 | 63.1 | 48 | | 30,700 | 0 |
| WikiText repeated, 1,024 MiB, 58,997 files | `run` | 51.8 | 19.8 | 5,698 | | 277,736 | 285,319 |
| | `stream` | 57.9 | 17.7 | 2,579 | | 277,736 | 285,319 |
| | `stream`, no dedupe | 47.8 | 21.4 | 173 | | 563,055 | 0 |
| synthetic, 1,024 MiB, 101,647 files | `run` | 21.0 | 48.8 | 2,958 | | 267,579 | 46,972 |
| | `stream` | 28.5 | 36.0 | 1,612 | | 267,579 | 46,972 |
| | `stream`, no dedupe | 38.8 | 26.4 | 254 | | 314,551 | 0 |

`run` and `stream` keep identical chunks. Quality barely moves with scale: on 100 MiB of WikiText, 54,381 of 54,792 kept chunks score at least 0.8 and 1 scores below 0.5; at 1,024 MiB, 276,107 of 277,736 score at least 0.8 and 3 below 0.5. Without dedupe, 58 chunks of the 1,024 MiB corpus score below 0.5, since dedupe also drops repeated low-quality chunks. All but one synthetic chunk score at least 0.8. Every result file also has the full score histogram and the RSS curve after each batch.

**Parallel documents (`--workers`, `Pipeline(max_workers=N)`).** Threads overlap reading, cleaning and chunking (the native calls release the GIL), with small documents grouped into jobs of up to 64 KB or 8 files; dedupe and scoring stay sequential. On the 100 MiB synthetic corpus, same machine, one run each (not best of N), commit `240a820`:

| workers | `run` seconds | `stream` seconds |
|---:|---:|---:|
| 1 | 1.76 | 1.97 |
| 2 | 1.42 | 1.56 |
| 4 | 1.40 | 1.42 |
| 8 | 1.59 | 1.61 |

Two to four workers save about 20% end to end. Dedupe and scoring stay sequential, and Python-side work per document (file opens, reader dispatch, metadata) still holds the GIL, so more than 4 threads do not help. Output is identical for every worker count.

**Where the memory goes.**

- `stream()` without dedupe, or with `near_duplicates=False`, is nearly flat: 40 to 62 MiB at 100 MiB (40 MiB with `near_duplicates=False` against 216 MiB with it on, synthetic) and 173 to 254 MiB at 1,024 MiB, mostly the interpreter, the file list and one batch.
- With dedupe, the native `DedupeIndex` is nearly all of the rest. It costs about 16.5 bytes per retained shingle (roughly one per word), counting posting lists, shingle frequency counters and hash tables: on the 100 MiB synthetic corpus the index held 12.14M shingles in about 191 MiB. RSS grows by about 2.1 MiB per MiB of synthetic input (current RSS fit) and, fitted on the peak in the first scale run, 4.7 to 5.5 MiB per MiB of new WikiText (its vocabulary is larger and chunks repeat less). Duplicates add nothing: the second WikiText pass is removed without growing the index (2,579 MiB peak after 1,024 MiB, of which about 511 MiB is unique). The peak sits above the steady size because the shingle vector grows by doubling. Python's share in `stream()` is small: four integers per retained chunk, rebuilt into a `ChunkMetadata` only when a duplicate refers to it (11 MiB Python peak on 100 MiB of synthetic input, 13 MiB when it kept a `ChunkMetadata` per chunk).
- `run()` holds every chunk string, its metadata and its scored `Chunk` (about 4.7x the input in Python allocations on WikiText) and builds the dedupe index on top, so it needs about 4 to 10x the corpus size. The index is released before scoring. Use `stream()` above a few hundred MiB.
- `run()` used to dedupe through `dedupe_chunks`, which copies each chunk into the native core and returns retained and removed text back to Python (removed text twice). It now uses the same `DedupeIndex` as `stream()`, which returns only ids, and releases the index before scoring. Same output; see [changes since 0.4.0](#changes-since-040) for the before and after (1,540 MiB to 356 MiB peak RSS on 100 MiB of synthetic input).

## Caveats

- Absolute timings come from one machine and vary between runs; ratios are more stable but depend on the competitor versions pinned in the `bench` extra.
- Chunkers count size differently (characters, words, or tokens), so chunk counts are not directly comparable.
- The baselines do less work: preembed also normalizes Unicode, tracks offsets, and scores chunks.
- `run_benchmarks.py` reports the median of 5 runs after a warmup in these tables (`--repeats 5`); `real_docs.py` the best of 3; `scale.py` (after its warmup) and the parallel table a single run.
- In `real_docs.py`, every recipe reads the same staged copies of the files inside its timer; copying them is not timed.
- BM25 keeps the retrieval test offline and deterministic. Duplicate chunks crowd an embedding retriever's results in the same way.
