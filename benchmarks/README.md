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

Measured on an Apple M5 Pro, macOS 26.6.2, CPython 3.12.2, with preembed from `main` (after 0.3.0), beautifulsoup4 4.14.3, langchain-text-splitters 1.1.2, semchunk 4.0.0, chonkie 1.6.4, tiktoken 0.12.0, and datasketch 2.0.0. Corpus: 2,000 documents, 21.5 MB.

### Cleaning (21.5 MB, all documents)

| implementation | median (s) | MB/s |
|---|---:|---:|
| preembed `clean_text` | 0.066 | 328 |
| preembed `clean_text(preserve_structure=True)` | 0.078 | 275 |
| stdlib regex (script/style + tags) | 0.292 | 74 |
| BeautifulSoup (`html.parser`) `get_text` | 0.443 | 49 |

### Chunking, word units (256 words, overlap 32)

| implementation | unit | median (s) | MB/s | chunks | mean words | max words |
|---|---|---:|---:|---:|---:|---:|
| preembed `chunk_text` | 256 words | 0.039 | 526 | 12483 | 222 | 256 |
| LangChain `RecursiveCharacterTextSplitter` | 2168 chars | 0.048 | 432 | 11681 | 220 | 315 |
| semchunk (word counter) | 256 words | 0.665 | 31 | 16352 | 169 | 249 |
| chonkie `TokenChunker(word)` | 256 words | 0.303 | 68 | 11038 | 248 | 294 |
| chonkie `RecursiveChunker(word)`, no overlap | 256 words | 0.158 | 130 | 11325 | 215 | 259 |

### Chunking, token units (cl100k_base, 256 tokens, overlap 32, first 100 documents)

| implementation | median (s) | MB/s | chunks | mean tokens | max tokens |
|---|---:|---:|---:|---:|---:|
| preembed `chunk_text(mode="token")` | 0.207 | 5.3 | 1286 | 234 | 256 |
| LangChain recursive (tiktoken) | 0.177 | 6.2 | 1217 | 222 | 255 |
| semchunk (tiktoken) | 0.056 | 19.7 | 1834 | 165 | 211 |
| chonkie `TokenChunker` (tiktoken) | 0.067 | 16.3 | 1225 | 246 | 256 |

### Dedupe (12483 preembed chunks)

| implementation | median (s) | removed |
|---|---:|---:|
| preembed `dedupe_chunks` (exact + normalized + near @ 0.9) | 0.221 | 1876 |
| preembed `dedupe_chunks` (exact only) | 0.024 | 1402 |
| Python `dict.fromkeys` (exact) | 0.0006 | 1402 |
| Python set, casefold + whitespace normalized | 0.090 | 1402 |
| datasketch `MinHashLSH` (3-gram, 128 perm, 0.9) | 2.963 | 1805 |

### End-to-end (2000 files from disk)

| pipeline | median (s) | MB/s | docs/s | output chunks |
|---|---:|---:|---:|---:|
| preembed `Pipeline.run` (clean + chunk + dedupe + score) | 0.762 | 28.3 | 2626 | 10607 |
| bs4 + LangChain + exact dedupe | 0.578 | 37.2 | 3458 | 10847 |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 0.567 | 38.0 | 3529 | 10825 |

### Quality (synthetic ground truth; 100 exact, 100 reformatted, 100 near duplicates injected)

| pipeline | exact dup chunks removed | reformatted removed | near removed | original chunks removed | chunks with nav/footer marker | chunks with cookie-banner marker |
|---|---:|---:|---:|---:|---:|---:|
| preembed `Pipeline.run` | 100% | 100% | 97.0% | 0 | 0% | 0% |
| bs4 + LangChain + exact dedupe | 100% | 28.7% | 31.4% | 16 | 6.6% / 6.5% | 6.6% |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 100% | 28.5% | 31.1% | 0 | 0% / 0% | 6.7% |

No pipeline leaked `<script>` or `<style>` content.

### Summary

- Cleaning is about 7x faster than BeautifulSoup, and word chunking is the fastest tested while emitting exact slices of the source.
- Near-duplicate removal is exact and about 13x faster than datasketch MinHashLSH, which is approximate. It removed nearly all reformatted and near copies; exact-set baselines kept about 70% of them.
- Token-mode chunking is within about 1.2x of LangChain and about 3x behind semchunk and chonkie, because preembed verifies every chunk against the token budget.
- End to end, preembed takes about 1.3x the time of the minimal BeautifulSoup + LangChain recipe while also removing near duplicates and scoring every chunk.
- preembed removes the cookie banner by its class name; the baselines keep it.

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
| LangChain recursive splitter | 18.0 | 65,416 | 27.90M | 97% | 78% | 1.0 |
| LlamaIndex SentenceSplitter | 23.9 | 70,216 | 27.97M | 97% | 78% | 1.0 |
| chonkie TokenChunker | 7.3 | 63,689 | 29.37M | 97% | 78% | 1.0 |
| LangChain + exact content-hash dedupe | 18.0 | 2,370 | 0.93M | 100% | 10% | 3.0 |
| LangChain + datasketch MinHashLSH (0.9) | 31.3 | 2,221 | 0.86M | 100% | 5% | 3.2 |
| preembed `Pipeline` | 28.3 | 2,145 | 0.82M | 100% | 5% | 3.2 |
| preembed `Pipeline`, latest version per page (`keep` + `group`) | 4.6 | 1,125 | 0.48M | 100% | 0% | 3.7 |

- Without dedupe, 78% of top-5 results are copies, so an agent sees about one distinct page per query, and the index holds about 31x more vectors.
- LangChain's `index()` and the LlamaIndex docstore hash content together with metadata. The source path differs between release folders, so neither removes these copies.
- A plain content hash removes most of them. preembed keeps about 10% fewer chunks than the hash and 3% fewer than MinHash, while also cleaning and scoring.
- With `keep` and `group`, preembed reads one version of each page, preferring the newest release that has it (212 files here): no redundant results and more distinct pages per query. hit@5 does not check which version was retrieved.

## Caveats

- Absolute timings come from one machine and vary between runs; ratios are more stable.
- Chunkers count size differently (characters, words, or tokens), so chunk counts are not directly comparable.
- The baselines do less work: preembed also normalizes Unicode, tracks offsets, and scores chunks.
- In `real_docs.py`, preembed rows include copying and reading the files from disk; the other recipes receive the text in memory.
- BM25 keeps the retrieval test offline and deterministic. Duplicate chunks crowd an embedding retriever's results in the same way.
