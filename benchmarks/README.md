# preembed benchmarks

A reproducible benchmark of preembed's cleaning, chunking, dedupe, and
end-to-end pipeline against common Python alternatives, plus quality checks on
a synthetic corpus whose ground truth is known.

## How to run

```bash
pip install -e ".[bench]"        # builds the Rust extension + optional competitors
python benchmarks/run_benchmarks.py --docs 2000
```

The markdown report is printed to stdout and the full results (every repeat,
machine info, library versions) are written to `benchmarks/results/<timestamp>.json`.

Useful options:

| option | meaning |
|---|---|
| `--docs N` | number of synthetic documents (default 500) |
| `--seed`, `--duplicate-rate` | corpus seed (default 1337) and injected duplicate share (default 0.15) |
| `--source PATH` | benchmark your own file or folder instead (quality section is skipped) |
| `--repeats`, `--warmup` | timed runs (default 3) and untimed warmup runs (default 1) |
| `--chunk-size`, `--overlap` | target chunk size / overlap in words (default 256 / 32) |
| `--token-docs` | documents used for the slower token-mode comparison (default 100) |
| `--skip-competitors` | only preembed and stdlib baselines |

Every competitor is optional: if a library is not installed, its rows are
skipped and a note is printed. To inspect the corpus itself:
`python benchmarks/corpus.py --docs 200 --out some/dir`.

## Methodology

- **Corpus** (`corpus.py`): stdlib `random.Random(seed)`, so the same arguments
  always produce byte-identical documents. ~40% markdown (headings, lists, code
  fences), ~40% HTML pages wrapped in `<script>`, `<style>`, `<nav>`, `<footer>`
  and a cookie-banner `<div>`, ~20% noisy logs (timestamps, request ids,
  repeated health checks, tracebacks). A configurable share of documents are
  injected duplicates, split evenly between *exact* copies, *reformatted* copies
  (CRLF line endings + trailing whitespace) and *near* copies (~1% of words
  substituted in place). Each boilerplate region contains a unique marker string
  so leakage can be counted. Ground truth is stored in a hidden `.manifest.json`.
- **Timing**: `time.perf_counter`, one process, warmup run(s) then the median of
  N repeats. Inputs are loaded into memory first except for the end-to-end rows,
  which read files from disk.
- **Cleaning**: every document goes through `preembed.clean_text`,
  `BeautifulSoup(html.parser)` (script/style removed, `get_text`), and a stdlib
  regex baseline (strip script/style blocks and tags, unescape, collapse spaces).
- **Chunking**: all chunkers get the same preembed-cleaned text. preembed,
  semchunk (with a `str.split` word counter) and chonkie (`tokenizer="word"`)
  target 256 words with 32 overlap; LangChain's `RecursiveCharacterTextSplitter`
  is character-based, so it gets `256 x chars-per-word` characters, measured on
  the corpus. All rows report `mean_words`/`max_words` via `str.split` so sizes
  can be compared. A separate token-unit table uses tiktoken `cl100k_base`.
- **Dedupe**: all rows get the same list of preembed chunks for the whole
  corpus. Reports time and number removed.
- **Quality**: preembed `Pipeline.run` vs `bs4 + LangChain + exact set dedupe`
  (the common recipe) and a tuned variant that also drops `nav`/`footer`. For
  each, the share of chunks from injected duplicate documents that were removed,
  chunks removed from original documents, and the share of output chunks that
  contain a boilerplate marker.

## Results

Measured with `python benchmarks/run_benchmarks.py --docs 2000` (defaults
otherwise) on an Apple M5 Pro (15 logical CPUs), macOS 26.6.2 arm64, CPython
3.12.2. preembed 0.3.0 (release build), beautifulsoup4 4.14.3, langchain-text-splitters 1.1.2,
semchunk 4.0.0, chonkie 1.6.4, tiktoken 0.12.0, datasketch 2.0.0. Corpus: 2000
documents, 21.5 MB, 2.44M words after cleaning. Median of 3 runs after 1 warmup.

### Cleaning (21.5 MB, all documents)

| implementation | median (s) | MB/s |
|---|---:|---:|
| preembed `clean_text` | 0.064 | 334 |
| preembed `clean_text(preserve_structure=True)` | 0.075 | 289 |
| stdlib regex (script/style + tags) | 0.373 | 58 |
| BeautifulSoup (`html.parser`) `get_text` | 0.599 | 36 |

### Chunking, word units (256 words, overlap 32)

| implementation | unit | median (s) | MB/s | chunks | mean words | max words |
|---|---|---:|---:|---:|---:|---:|
| preembed `chunk_text` | 256 words | 0.045 | 459 | 12530 | 222 | 256 |
| LangChain `RecursiveCharacterTextSplitter` | 2163 chars | 0.061 | 340 | 11717 | 220 | 314 |
| semchunk (word counter) | 256 words | 0.836 | 25 | 16352 | 169 | 249 |
| chonkie `TokenChunker(word)` | 256 words | 0.419 | 49 | 10981 | 250 | 294 |
| chonkie `RecursiveChunker(word)`, no overlap | 256 words | 0.212 | 97 | 11253 | 217 | 265 |

### Chunking, token units (cl100k_base, 256 tokens, overlap 32, first 100 documents)

| implementation | median (s) | MB/s | chunks | mean tokens | max tokens |
|---|---:|---:|---:|---:|---:|
| preembed `chunk_text(mode="token")` | 0.237 | 4.6 | 1289 | 234 | 256 |
| LangChain recursive (tiktoken) | 0.191 | 5.8 | 1223 | 222 | 255 |
| semchunk (tiktoken) | 0.078 | 14.1 | 1834 | 165 | 211 |
| chonkie `TokenChunker` (tiktoken) | 0.081 | 13.5 | 1228 | 246 | 256 |

### Dedupe (12530 preembed chunks)

| implementation | median (s) | removed |
|---|---:|---:|
| preembed `dedupe_chunks` (exact + normalized + near @ 0.9) | 0.298 | 1886 |
| preembed `dedupe_chunks` (exact only) | 0.030 | 1414 |
| Python `dict.fromkeys` (exact) | 0.0007 | 1414 |
| Python set, casefold + whitespace normalized | 0.109 | 1414 |
| datasketch `MinHashLSH` (3-gram, 128 perm, 0.9) | 3.969 | 1813 |

### End-to-end (2000 files from disk)

| pipeline | median (s) | MB/s | docs/s | output chunks |
|---|---:|---:|---:|---:|
| preembed `Pipeline.run` (clean + chunk + dedupe + score) | 0.939 | 22.9 | 2130 | 10644 |
| bs4 + LangChain + exact dedupe | 0.879 | 24.5 | 2276 | 10849 |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 0.846 | 25.4 | 2363 | 10825 |

### Quality (synthetic ground truth; 100 exact, 100 reformatted, 100 near duplicates injected)

| pipeline | exact dup chunks removed | reformatted removed | near removed | original chunks removed | chunks with nav/footer marker | chunks with cookie-banner marker |
|---|---:|---:|---:|---:|---:|---:|
| preembed `Pipeline.run` | 100% | 100% | 96.8% | 0 | 0% | 6.6% |
| bs4 + LangChain + exact dedupe | 100% | 28.8% | 32.8% | 17 | 6.6% / 6.5% | 6.6% |
| bs4 (also drops nav/footer) + LangChain + exact dedupe | 100% | 28.5% | 32.7% | 0 | 0% / 0% | 6.7% |

No pipeline leaked `<script>` or `<style>` content.

### Reading the numbers

- preembed is clearly faster at **cleaning** (~6x the regex baseline, ~9x
  BeautifulSoup here) and its **word chunker** was the fastest tested
  (~1.3x LangChain's character splitter, far ahead of semchunk and chonkie at
  word units), while emitting chunks that are exact slices of the source.
- **Near-duplicate dedupe is exact and fast**: it removed more than exact
  matching and ran ~13x faster than datasketch MinHashLSH (which is
  approximate). It indexes only each chunk's rarest shingles (prefix
  filtering), so common phrases do not blow up the candidate search; before
  0.2.0 this stage took 1.6 s here and grew faster than linearly with corpus
  size.
- **Exact dedupe** in plain Python is effectively free; preembed's exact-only
  mode pays for the Python/Rust boundary and the duplicate metadata it returns.
- preembed **token mode** is within ~1.2x of LangChain and ~3x behind semchunk
  and chonkie. It tokenizes each document once (using tiktoken's token offsets to
  count tokens per candidate chunk) and then re-tokenizes each emitted chunk once,
  so every chunk is verified to be within the budget and to be an exact source
  slice; the others skip that verification. Before 0.3.0 it re-tokenized
  candidates repeatedly and was ~10x behind. All token rows treat special-token
  text such as `<|endoftext|>` as plain text (`encode_ordinary` or the equivalent
  setting).
- **End-to-end, preembed took ~1.1-1.3x the time** (varies by run) of a minimal bs4 + LangChain +
  exact-set recipe while also removing near duplicates and scoring every chunk.
  It removed nearly all injected reformatted/near duplicates (the baselines kept
  ~70%) and dropped nav/footer text; a bs4 baseline that also decomposes
  `nav`/`footer` matches preembed on leakage.
- Neither preembed nor the baselines remove cookie banners rendered as plain
  `<div>`s.

## Real corpus: a versioned docs folder

`real_docs.py` points each ingestion recipe at a real docs folder and measures
what reaches the embedder and what a retriever hands back to the agent. The
corpus is the crewAI docs at commit
[`02b55fe`](https://github.com/crewAIInc/crewAI/tree/02b55fea7471c8f6f1efd3e9696ca29ddfab2313/docs):
MDX pages, one folder per release, English only. That is what you index if you
point a RAG agent at the repo's `docs/` folder.

```bash
git clone --filter=blob:none --sparse https://github.com/crewAIInc/crewAI.git
git -C crewAI sparse-checkout set docs
git -C crewAI checkout 02b55fea7471c8f6f1efd3e9696ca29ddfab2313
python benchmarks/real_docs.py crewAI/docs --lang en
```

- **Recipes**: each library's standard splitter at 512 `cl100k_base` tokens,
  overlap 64, on the raw files; LangChain's output plus an exact content hash;
  LangChain's output plus datasketch `MinHashLSH` (5-word shingles, 128 perm,
  0.9); preembed `Pipeline` with the same tokenizer (clean, chunk, dedupe,
  score). All recipes use `encode_ordinary`, so special-token text is plain
  text. Dedupe rows include the splitting time. One timed run per recipe, so
  timings vary by a few seconds between runs; chunk counts and retrieval
  metrics are deterministic.
- **Retrieval**: 208 queries, the frontmatter `description` of each latest
  (`edge`) page, with that page as the answer. BM25 over each recipe's chunks,
  top 5. *Redundant* = a result whose 5-word shingles have Jaccard >= 0.8 with
  a higher-ranked result. *Distinct pages* ignores the version folder.

Same machine as above; llama-index-core 0.14.21. 12,915 files, 65 versions, 114.8 MB.

| recipe | seconds | chunks | tokens to embed | hit@5 | redundant in top-5 | distinct pages in top-5 |
|---|---:|---:|---:|---:|---:|---:|
| LangChain recursive splitter | 20.3 | 65,416 | 27.90M | 97% | 78% | 1.0 |
| LlamaIndex SentenceSplitter | 27.2 | 70,216 | 27.97M | 97% | 78% | 1.0 |
| chonkie TokenChunker | 7.8 | 63,689 | 29.37M | 97% | 78% | 1.0 |
| LangChain + exact content-hash dedupe | 20.4 | 2,370 | 0.93M | 100% | 10% | 3.0 |
| LangChain + datasketch MinHashLSH (0.9) | 36.2 | 2,221 | 0.86M | 100% | 5% | 3.2 |
| preembed `Pipeline` | 32.0 | 2,101 | 0.80M | 100% | 6% | 3.2 |

Reading it:

- **Without dedupe, the agent mostly sees copies.** About 78% of top-5 results
  repeat a higher-ranked result, so each answer is built from about one page
  rendered in several versions. Embedding volume is about 35x larger (28M vs
  0.8M tokens) and the index holds about 31x more vectors (65k vs 2.1k).
- **Framework dedupe does not catch this.** LangChain `index()` and the
  LlamaIndex docstore hash content *and* metadata. The source path is part of
  the metadata, so the same page in two version folders is never a duplicate.
  The splitter rows show the result.
- **A plain content hash gets most of the way.** It is worth adding to any
  pipeline. preembed keeps 11% fewer chunks than the exact hash (near-identical
  pages across releases) and 5% fewer than MinHash, in a little less time,
  while also cleaning and scoring. Its near-dedupe is exact; MinHash is
  approximate.
- preembed is slower than chonkie's splitter alone: it also cleans, verifies
  every chunk's token count, dedupes and scores. It also reads files from
  disk, while the other recipes get the text in memory.
- BM25 rather than embeddings keeps the run deterministic and offline;
  duplicates crowd an embedding retriever's top-k the same way, since copies
  embed to the same vector.

## Caveats

- **Synthetic data.** Vocabulary, layout and duplicate patterns are generated;
  real corpora differ. See the real-corpus section above, or use `--source PATH`
  to measure your own documents (the
  quality section needs ground truth and is skipped there).
- **Single machine, single process.** Numbers come from one laptop run; expect
  different absolute values elsewhere. Nothing is parallelized.
- **Units differ between chunkers.** LangChain's splitter counts characters;
  semchunk and chonkie count words with their own word definitions; preembed
  counts whitespace-separated words. Chunk counts and sizes differ accordingly.
  chonkie `TokenChunker` ignores document structure and chonkie
  `RecursiveChunker` has no overlap.
- **Different feature sets.** preembed's cleaner also drops nav/footer and
  normalizes unicode; `Pipeline.run` also scores chunks and tracks offsets. The
  regex/bs4 baselines do less work.
- Python caches `str` hashes, so after the warmup the `dict`/`set` dedupe
  timings are a lower bound. datasketch LSH is approximate (candidates are not
  verified).
