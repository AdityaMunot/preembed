# Benchmarks

Measured on an Apple M5 Pro with the 0.5.0 candidate (`main`); [changes since 0.4.0](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#changes-since-040) lists what got faster or slower. Methodology, every table, library versions, and how to reproduce the runs are in [benchmarks/README.md](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md).

How much preembed removes depends on how much duplication the corpus has: most of a versioned docs folder, close to nothing on clean single-version docs such as FastAPI's or pydantic's ([generalization](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#generalization-clean-single-version-docs)).

## Synthetic corpus (2,000 documents, about 21 MB)

| Task | preembed | Comparison |
|---|---|---|
| HTML cleaning | 0.053 s (`clean_text`) | BeautifulSoup (`html.parser`) `get_text`: 0.431 s (about 8x slower); stdlib regex: 0.285 s (about 5x slower) |
| Near-duplicate removal (12,405 chunks) | 0.221 s, verified Jaccard at 0.9 on 3-word shingles | datasketch `MinHashLSH`, same shingles: 2.35 s (about 11x slower), with or without an exact check |
| Word chunking (256 words) | 0.035 s | LangChain recursive splitter: 0.047 s |
| Token chunking (cl100k_base, 100 documents) | 0.140 s, every chunk verified | chonkie `TokenChunker`: 0.044 s (about 3x faster) |
| End to end, 2,000 files | 0.771 s, with near-dedupe and scoring | BeautifulSoup + LangChain + exact dedupe: 0.575 s |

On injected duplicates, `Pipeline.run` removed 100% of exact and reformatted copies and 94% of copies with 1% of words changed, but only 18% with 5% changed, none with 15% changed, 39% with sentences inserted or deleted, and almost none with paragraphs reordered: it catches light edits, not rewrites. BeautifulSoup + LangChain + exact dedupe removed about 25 to 30% of reformatted and 1% copies. No navigation or footer markers were left in preembed's chunks; cookie banners whose class names are in its list were removed, and banners with held-out names (such as `cc-window` or `onetrust-banner-sdk`) leaked into 3.7% of chunks, as they did for the baselines.

## Real corpus: a versioned docs folder

The crewAI docs keep a copy of every page for each of 65 releases. Standard LangChain, LlamaIndex, and chonkie splitters produce about 65,000 chunks, 78% of top-5 BM25 results repeat a higher-ranked result, and 74 to 82% of queries find the current release's page in the top 5. preembed keeps 1,878 chunks with 5% redundancy and finds the current page for every query, or 1,118 chunks with no redundancy when `keep` and `group` select the latest version of each page ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#real-corpus-a-versioned-docs-folder)).

## Parallel documents

With `max_workers=4`, reading, cleaning, and chunking get about 1.8x faster on the 100 MiB synthetic corpus, but dedupe and scoring stay sequential, so a whole run is 10 to 15% faster ([details](guides/parallel.md#how-much-faster)).

## Scale and memory

`benchmarks/scale.py` measures throughput and peak memory on 100 MiB and 1,024 MiB folders (single runs). On 1,024 MiB corpora, `Pipeline.stream()` keeps the same chunks as `run()` with less than half the peak RSS (2,579 to 2,703 MiB versus 5,698 to 6,097 MiB), at 13.5 to 17.7 MiB/s. Stream memory comes almost entirely from the dedupe index, which grows with unique retained content; without dedupe it peaks at 173 to 254 MiB for 1,024 MiB ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#scale-and-memory)).
