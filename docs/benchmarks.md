# Benchmarks

Measured on an Apple M5 Pro with the 0.5.0 candidate (`main`); [changes since 0.4.0](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#changes-since-040) lists what got faster or slower. Methodology, every table, library versions, and how to reproduce the runs are in [benchmarks/README.md](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md).

## Synthetic corpus (2,000 documents, 21.5 MB)

| Task | preembed | Comparison |
|---|---|---|
| HTML cleaning | 0.057 s (`clean_text`) | BeautifulSoup `get_text`: 0.434 s (about 7.6x slower) |
| Near-duplicate removal (12,483 chunks) | 0.221 s, exact Jaccard | datasketch `MinHashLSH`: 2.919 s (about 13x slower, approximate) |
| Word chunking (256 words) | 0.038 s | LangChain recursive splitter: 0.046 s |
| Token chunking (cl100k_base, 100 documents) | 0.164 s, every chunk verified | chonkie `TokenChunker`: 0.052 s (about 3x faster) |
| End to end, 2,000 files | 0.862 s, with near-dedupe and scoring | BeautifulSoup + LangChain + exact dedupe: 0.574 s |

On injected duplicates, `Pipeline.run` removed 100% of exact copies, 100% of reformatted copies, and 97% of near copies, with no navigation, footer, or cookie-banner markers left in chunks. BeautifulSoup + LangChain + exact dedupe removed about 30% of reformatted and near copies.

## Real corpus: a versioned docs folder

The crewAI docs keep a copy of every page for each of 65 releases. Standard LangChain, LlamaIndex, and chonkie splitters produce about 65,000 chunks, and 78% of top-5 BM25 results repeat a higher-ranked result. preembed keeps 1,878 chunks with 5% redundancy and 100% hit@5, or 1,118 chunks with none when `keep` and `group` select the latest version of each page ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#real-corpus-a-versioned-docs-folder)).

## Parallel documents

With `max_workers=4`, reading, cleaning, and chunking get about 1.8x faster on the 100 MB synthetic corpus, but dedupe and scoring stay sequential, so a whole run is 10 to 15% faster ([details](guides/parallel.md#how-much-faster)).

## Scale and memory

`benchmarks/scale.py` measures throughput and peak memory on 100 MB and 1 GB folders. On 1 GB corpora, `Pipeline.stream()` keeps the same chunks as `run()` with less than half the peak RSS (about 2.6 to 2.7 GB versus 5.7 to 6.4 GB), at 13 to 18 MB/s. Stream memory comes almost entirely from the dedupe index, which grows with unique retained content; without dedupe it peaks at 171 MB for 1 GB ([details](https://github.com/AdityaMunot/preembed/blob/main/benchmarks/README.md#scale-and-memory)).
