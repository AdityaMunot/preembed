# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Added
- `Pipeline(html_extractor="trafilatura" | "resiliparse")` and `--html-extractor` (experimental): keep only the main content of `.html`, `.htm` and `.xhtml` files before cleaning, with the optional `preembed[trafilatura]` or `preembed[resiliparse]` extra. trafilatura returns Markdown, so headings reach the chunker. If nothing is found, the whole page is cleaned. Saved by `to_config()`; `preembed compare` keeps reading raw files for its baseline. Requires `clean=True`: extracted text is cleaned as text, so a literal `<script>` in an article stays. `preembed.web.clean_main_content(html)` does the same for pages already in memory, and `extract_main_content(html)` returns the extracted text uncleaned. On 181 real news and blog pages, F1 against the labelled article text rises from 0.808 to 0.956 (trafilatura) or 0.897 (resiliparse, at the same speed as the default cleaner).
- `benchmarks/web_extraction.py`: preembed against BeautifulSoup, selectolax, resiliparse, trafilatura and readability on the Zyte article extraction benchmark, scored with its own `evaluate.py`.

### Fixed
- HTML cleaning no longer drops the whole article when a layout wrapper's class contains a boilerplate token (`Page-ad-margins`, `non-ad-column`, `content-with-sidebar-wrp`, `modal-enabled`). An element matched by its attributes is now removed only if it holds at most half of the page's visible text and of its enclosing `<article>` or `<main>`, measured by a second cleaning pass that keeps attribute matches; the check used to compare raw bytes, which counted scripts and markup. Cleaning pages that contain attribute matches costs one extra pass (about 8% slower on the synthetic benchmark). On 181 real news and blog pages ([Zyte article extraction benchmark](https://github.com/scrapinghub/article-extraction-benchmark)), 16 pages lost their whole article before; none do now, and article recall rose from 0.90 to 0.99.
- Full-width brackets (`＜script＞`) in text no longer turn into tags and hide the rest of the document: Unicode NFKC normalization now runs after tags are removed instead of before. The three characters NFKC maps to a backtick or tilde (full-width `｀` and `～`, Greek varia) are no longer normalized, so they cannot break a code fence. This also makes `clean_text` about 2x faster on web pages, which are mostly scripts and markup (0.26 s to 0.12 s for those 181 pages, 31.5 MB).

## [0.5.0] - 2026-12-13

### Added
- musllinux wheels (Alpine and other musl-based Linux) for x86_64 and aarch64, so `pip install preembed` no longer needs a Rust toolchain there.
- `preembed[tiktoken]` extra installs tiktoken for token-sized chunks (`--tokenizer tiktoken:cl100k_base`, `PreembedTextSplitter.from_tiktoken_encoder`); error messages point to it. tiktoken stays optional.
- `Pipeline(near_duplicate_threshold=0.9, near_duplicates=True)` and `--near-threshold FLOAT` / `--no-near-dupes`: tune near-duplicate removal (exact and normalized dedupe stay on). Saved by `to_config()`. With near-duplicates off, no shingles are kept: `stream()` on the 100 MiB synthetic scale corpus peaked at 40 MiB RSS instead of 226 MiB.
- `Pipeline.to_config()`, `Pipeline.from_config(dict | path)`, and `Pipeline.save_config(path)` for reproducible runs: JSON, YAML (optional `yaml` extra), and TOML (read only, Python 3.11+), chosen by suffix. Configs record `preembed_version` (a mismatch warns); unknown keys raise `ValueError`. Functions, tokenizers, and readers raise `ValueError` unless `strict=False` omits them with a warning; `keep`/`group` accept `"FILE.py:FUNCTION"` strings on load (this runs that code). CLI: `--config FILE` on `check`, `export`, and `compare` (given flags override it) and `preembed config dump [flags] [-o FILE]`.
- `Pipeline(max_workers=N)` and `--workers N`: read, clean and chunk documents in N threads in `run()` and `stream()`. Output, dedupe, warnings, `on_error` handling, logs and progress calls (from the calling thread, in document order) match one worker; per-document stage seconds in `metrics` are summed across threads. The native clean, chunk, dedupe, score, custom cleaner and score rule calls now release the GIL. Four workers are about 20% faster end to end on the 100 MiB synthetic scale corpus; see `benchmarks/README.md`.
- `Pipeline.arun()` and `Pipeline.astream()`: async versions of `run()` and `stream()` that do the work in a worker thread (`asyncio.to_thread`), so the event loop is not blocked. Progress callbacks are then called from that thread.
- Docker image `ghcr.io/adityamunot/preembed` (linux/amd64, linux/arm64), published on each release: `docker run --rm -v "$PWD:/data" ghcr.io/adityamunot/preembed check /data`.
- `PipelineResult.metrics` (`PipelineMetrics`): per-stage seconds (load, clean, chunk, dedupe, score), input documents, output chunks, dedupe removal rate, and chunk size distribution in characters. `preembed check` prints them and includes them in `--format json`; reports include them too.
- Progress callbacks that accept `elapsed` and `remaining` keyword arguments receive elapsed and estimated remaining seconds; three-argument callbacks are unchanged. `preembed.progress.tqdm_progress()` renders a tqdm bar (optional `progress` extra). Clean progress is now reported after each document instead of before it, and a final `score` event (`current == total`) follows scoring.
- Structured logging on the `preembed` logger (`extra` fields such as `event`, `document`, `kept_document`) for skipped, superseded and failed documents, removed duplicates, chunks dropped by `export --min-score`, a `batch_finished` record per streamed batch, and a `pipeline_finished` summary per run or stream. Silent unless logging is configured; `-v`/`-vv` on the CLI logs to stderr.
- `preembed compare SOURCE --queries queries.jsonl`: BM25 top-k retrieval on naive fixed-size chunks of the raw files versus the configured pipeline's chunks, side by side: hit@k, MRR, redundant results and unique sources in the top k, chunk counts (`--json` for machine output). Queries without `relevant` labels report redundancy only. Pipeline warnings and documents skipped with `--on-error skip` (on either side) go to stderr, or under `warnings` and `errors` in JSON. The pure-Python BM25 lives in `preembed.compare` and is shared with `benchmarks/real_docs.py`.
- `chunk_text(mode="semantic")`, `Pipeline(chunk_mode="semantic")`, and `--chunk-mode semantic`: keep paragraphs whole when they fit, otherwise split at sentence ends (not after abbreviations such as "e.g." or "Dr.", nor inside decimals), then at whitespace, and pack units greedily up to `chunk_size` words. Overlap repeats whole trailing units. Chunks remain exact slices of the cleaned text and fenced code blocks split between lines as in word mode.
- `Pipeline(readers={".ext": fn})` registers file readers (`Path -> str`) for new suffixes or replaces the built-in ones. Folder runs load files with a registered suffix and still skip the rest with the `skipped_unsupported_files` warning. Reader exceptions follow `on_error`. `preembed compare` baselines read files through the same readers.
- `Pipeline(on_error="skip" | "collect")` and `--on-error skip` keep going when a document cannot be read or processed (OSError, `PreembedError`, `ValueError` for that document) instead of aborting. Skipped documents are summarized in a `skipped_failed_documents` warning; `"collect"` also lists them in `PipelineResult.errors` as `DocumentError`. `stats.total_documents` counts documents actually processed. The default `"raise"` is unchanged.
- HTML reports (`save_report("report.html")`, `preembed check --report report.html`) are now a standalone dashboard: inline-SVG score and chunk size histograms, a duplicate-removal breakdown, and a per-document table. No JavaScript or external assets. The per-chunk details list is capped at 200 chunks (JSON and Markdown are unchanged).
- `ScoreConfig`: tune the built-in scorer's component weights, length and density thresholds, warning penalties, and boilerplate terms via `score_chunks(config=...)` and `Pipeline(score_config=...)`. The default reproduces the existing scores exactly.
- `ScoreConfig.code()`, `.legal()`, `.medical()` presets and `--score-preset`: `code` stops penalizing short, symbol-heavy code and flags license headers as boilerplate; `legal` and `medical` flag chunks containing two or more disclaimer phrases.
- `Pipeline(frontmatter="text" | "strip" | "keep")` and `--frontmatter`: by default a leading YAML (`---`) or TOML (`+++`) frontmatter block is replaced by its `title`, `description`, and `summary` values as plain paragraphs, so chunks no longer start with metadata syntax but keep the words that describe the page (dropping them cost 8 to 10 points of hit@5 on the crewAI benchmark). `"strip"` removes the block entirely. Parsed values are exposed as `DocumentInfo.frontmatter` for `keep` and `group` functions. Chunk offsets still index the cleaned text. Use `"keep"` for the old behavior.
- `Chunk.code_language` and `ChunkMetadata.code_language` (also in `preembed export` records): the language of the fenced code block a chunk starts inside, so pieces from the middle of a split code block keep it. Chunk text and boundaries are unchanged.
- `docs/API_STABILITY.md` (stable vs experimental public names, deprecation policy, what counts as breaking) and `docs/MIGRATING.md` (upgrade notes per release).
- Documentation site at https://adityamunot.github.io/preembed/ (MkDocs Material, API reference from docstrings) and an end-to-end tutorial notebook, `examples/tutorial.ipynb`.
- `benchmarks/scale.py` measures throughput, peak memory and chunk quality of `run()` and `stream()` on 1 GB+ corpora.

### Changed
- Custom cleaning rules (`register_cleaner`) no longer leave doubled, leading, or trailing whitespace: text is normalized again after a rule changes it, in both `clean_text` modes.
- Chunking no longer leaves a Markdown heading at the end of a chunk when its section continues in the next one. With `preserve_headings=True` (the default) a heading now starts the chunk holding its body, in word, semantic, and token modes, and overlap between sections no longer begins partway through a heading line. In token mode, a chunk whose exact token count exceeds `chunk_size` (offset estimates can undercount) now returns whole trailing units to the next chunk instead of being cut between words. A body word too long to follow its heading is split so its first piece stays with the heading. Chunk boundaries change for documents with headings; re-index. Token-mode chunking with tiktoken is about 10% slower as a result (each chunk's overlap is re-tokenized with the block that follows it); word and semantic modes are unaffected.
- Batched FFI & compact `DedupeIndex`: `Pipeline.run()` now feeds `DedupeIndex.add` in 512-chunk batches, and both `DedupeIndex.add` and `score_chunks` borrow Python strings in 512-chunk batches (`PyBackedStr`) while releasing the GIL per batch instead of copying the full corpus into Rust. `DedupeIndex` also inlines singleton postings in `heads` (31-bit tagged ids, capping capacity at 2^31 retained records/postings) and packs two 4-bit saturating frequency counters per byte. Lower peak memory for `run()` with identical output.
- Lower peak memory, same output: `preembed check` without `--report` (and with dedupe) summarizes `Pipeline.stream()` batches (lower peak RSS; `-v` now also logs `batch_finished` records); CSV/TSV readers parse rows straight from the file and JSON arrays are parsed one item at a time (4x and 1.7x lower peak); JSON and Markdown reports are written chunk by chunk and HTML reports serialize only the chunks they show. Folder listing uses `os.scandir` (2.7x faster), file stats and frontmatter are read only for `keep`/`group` policies that use them, and `max_workers` bundles small documents into jobs and reuses one thread pool per stream.
- `.csv`, `.tsv`, and `.json` files are no longer read as plain text, which changes their chunks. CSV and TSV rows become one paragraph of `column: value` lines each, and JSON becomes `key.path[0]: value` lines with one paragraph per top-level array item, so chunks never split a row that fits, keep its column names, and overlap only whole records. Malformed files raise `ValueError`, handled by `on_error`. Pass `readers={".csv": ...}` to restore plain text.
- `Pipeline.stream` and `preembed export` now remove near duplicates across batches, not only within one, and keep exactly the chunks `run()` keeps. They hold a native dedupe index of the retained chunks (about 16.5 bytes per retained shingle, roughly one per word, including posting lists, frequency counters and hash tables) instead of per-chunk hashes.
- `keep="newest"` and `"oldest"` rank a document by its frontmatter date (`updated`, `lastmod`, `last_modified`, or `date`) in preference to file modification time, so they work on git clones. The `keep_policy_unreliable` warning now appears only when all of these dates and times fall within a minute.
- `Pipeline.run` dedupes with the native index `stream()` uses instead of `dedupe_chunks`, so chunk text is no longer copied back to Python. Output is unchanged; peak RSS on 100 MiB of synthetic documents fell from 1,540 MiB to 356 MiB, and `run()` on 1,024 MiB peaks at 2,958 MiB (see `benchmarks/README.md`).
- Scoring: boilerplate terms match whole words only (`home` no longer matches "homework", nor `login` "logins"), and a heading needs its `#` marker at the start of a line (`issue # 5` is not a heading). Default scores on the benchmark corpora are unchanged.
- `Pipeline.stream` flags `duplicate_likelihood` for a chunk that repeats one from an earlier batch, not only within its batch. The earlier copy, already yielded, stays unflagged (`run()` flags every copy).
- `save_report()` with an unknown suffix raises `ValueError("unsupported report format '.xyz': use .json, .md, or .html")`.
- `near_duplicate_threshold` has one contract everywhere (`Pipeline`, `dedupe_chunks`, the LangChain and LlamaIndex adapters): a number in (0, 1]. `dedupe_chunks` and the adapters now raise `ValueError` for 0 and NaN and `TypeError` for booleans and non-numbers; 0 never meant "remove everything", since chunks sharing no shingle were never compared.
- The Docker image's `latest` tag now follows full releases only; prereleases get just their version tag, and manual workflow runs no longer push.
- Building from source requires Rust 1.85 or newer (declared as `rust-version`). Package metadata now lists the `Development Status :: 3 - Alpha`, `Programming Language :: Rust`, and `Typing :: Typed` classifiers.

### Security
- Folder loading no longer follows symlinked directories, and reads a symlinked file only if it resolves inside the folder, so a corpus cannot pull in files such as `~/.ssh` keys.
- HTML cleaning is O(n log n) on any input (it was quadratic or worse for unclosed `<nav>`/`<aside>`-style blocks, unclosed quoted attributes, nested `<pre>` tags, unmatched code spans, and `<!`/`<?` without `>`), and so is frontmatter parsing of long TOML table headers and long quoted lines. Nested `<pre>` tags now produce one code fence around the outermost block, sized so code after an inner `</pre>` cannot close it early.
- `clean_text` and `chunk_text` accept strings with lone surrogates (e.g. from `surrogateescape`) instead of raising `PreembedError`; `clean_text` replaces them with U+FFFD and chunks stay slices of the input.
- Markdown reports fence chunk text with a fence longer than any backtick run in it, so chunks cannot break out of their code block.
- Word chunking is linear on long runs of code-fence tokens (it rescanned the rest of the run for every chunk). `SECURITY.md` now states that near-duplicate dedupe is worst-case quadratic in chunk count on templated input and how to turn it off.
- Added `SECURITY.md` (reporting, threat model, audit notes), cargo-fuzz targets in `rust/fuzz/`, and a weekly fuzz workflow.

### Fixed
- `preembed export` writes to a temporary file beside the destination and replaces it only on success, so a failed run no longer leaves an existing output empty; a destination that is not a regular file (such as a pipe) is a usage error. `-o -` writes JSONL to stdout instead of a file named `-`.
- `check --report` and `export --output` refuse to overwrite the `--config` file, including through a symlink or hardlink.
- CLI flags now override `--config` values before validation and function imports: `{"chunk_size": 32}` with `--overlap 0` is accepted, and `--keep first` no longer imports the config's `keep` function.
- `preembed export` honors `score: false` from `--config` (`score` is `null`) unless `--min-score` is given; `check` still always scores.
- A document containing a lone surrogate (such as an escaped `"\ud800"` in JSON) fails on its own and follows `on_error`, also with `--no-clean`, instead of aborting the batch at dedupe. Native `PreembedError`s reaching the CLI exit with code 2 instead of a traceback.
- HTML `<pre><code class="language-python">` (or `lang-python`, on `<pre>` or `<code>`) now opens a ```` ```python ```` fence in structured cleaning, so `code_language` is set for HTML sources. The language keeps only ASCII letters, digits, and `+-_#.`.
- `Pipeline.astream()` closes its stream in a worker thread when the consumer stops or is cancelled mid-batch (waiting for that batch), so the stream's thread pool and files are released then rather than at garbage collection.
- `Pipeline.run` raised `OSError: File name too long` for raw text longer than the operating system's path limit.
- `Pipeline.run("")`, `preembed.compare.baseline_chunks("")` and `preembed check ""` treated the empty string as the current directory; it is now empty text (a usage error on the CLI, and `ValueError` from `Pipeline.stream("")`).
- `chunk_text`/`chunk_spans` raise `TypeError` for a non-integer `chunk_size`/`overlap` or non-boolean `preserve_headings` instead of `PreembedError`, matching `Pipeline`.
- `preembed.compare.evaluate`/`compare` reject `k <= 0`; a negative `k` silently retrieved all but the last results.
- `frontmatter="text"` no longer treats a Markdown thematic-break block as YAML (dropping its prose) because one line looks like `key: value`; every line must be a key, list item, comment, or indented continuation.
- `--on-error skip` is kept as `on_error="skip"`; `preembed config dump --on-error skip` wrote `"collect"`.
- `Pipeline.stream` counts documents with no chunks in `stats.total_documents`, so batch totals match `run()`.
- The `pipeline_finished` log, `preembed check` and reports show elapsed time (`PipelineMetrics.wall_seconds`, new) instead of the sum of stage times, which double counted with `max_workers` and missed time between stages.
- `keep="newest"`/`"oldest"` read frontmatter dates from only the first 8,192 bytes without newline translation, so a header ending past that point or using CR-only line breaks was ignored (a 2025 page lost to a 2020 one). Ranking now decodes like document reads and reads an open header to its closing delimiter, up to 1 MiB (beyond that it is ignored with a `UserWarning`).
- `clear_score_rules()` or `register_score_rule()` running while another thread scored chunks could raise `IndexError` or apply the wrong rule; compiled patterns and rule metadata are now one immutable snapshot read once per call (likewise for cleaners).
- CSV/TSV reading no longer changes `csv.field_size_limit` for the whole process: files parse with the current limit, which is raised (then restored) only to re-read a file with a longer cell, so the common path never overwrites a limit other code sets meanwhile.
- `stream()` batches' `metrics.wall_seconds` now include building the batch stats and result.
- `Pipeline.to_config()` raises `ValueError` (warns with `strict=False`) while process-wide `register_cleaner`/`register_score_rule`/`register_scorer` rules are active, since a saved config cannot reproduce them.
- `preembed check --report` and `export -o` refuse (exit 2) the input file under any name (`check notes.md --report notes.md` overwrote it) and paths inside the SOURCE folder with a suffix preembed reads, which later runs would ingest. Hidden folders and unread suffixes such as `.jsonl` stay allowed.
- A relative `FILE.py:FUNCTION` in a config file's `keep` or `group` is found next to the config file, not in the current directory. `--keep`/`--group` flags are unchanged.
- `preembed check` on documents that all produce no chunks no longer processes the corpus a second time (each reader and `keep`/`group` function ran twice).
- `register_scorer()` during scoring no longer changes that call's scores (a scorer registered mid-call could push every chunk to 1.0); custom scorers are an immutable snapshot read once per call, like the rule registries.
- A custom scorer that raises still scores 0.5 but now emits a `UserWarning` naming the scorer and error, once per scorer per call.
- A tokenizer returning a mapping (a Hugging Face tokenizer object's `BatchEncoding`) counted its keys as tokens; it now raises `TypeError` pointing to `hf_tokenizer.tokenize`.
- `preembed.compare.baseline_chunks` raises `ValueError` when one character exceeds a token `chunk_size`, like the pipeline, instead of emitting an oversized chunk.
- CSV/TSV/JSON records starting with one or two backticks or tildes (`~10 dollars`) are no longer escaped with a backslash; only fence openers (three or more) are.
- `PreembedTextSplitter` and `PreembedNodeParser` raise `TypeError` for a non-integer or boolean `chunk_size`/`chunk_overlap` at construction.
- `chunk_size` above `sys.maxsize` raises `ValueError` instead of `PreembedError` (`chunk_text`, `chunk_spans`, `Pipeline`), and `Pipeline.stream(batch_size=...)` rejects non-integers and booleans with `TypeError`.
- `dedupe_chunks` has type annotations, with overloads returning `list[str]` or `DedupeResult` depending on `return_stats`.

### Performance
- Faster and leaner than 0.4.0: `Pipeline.run`, `Pipeline.stream`, cleaning, chunking and dedupe all got faster. `run()`, `clean_text`, `chunk_text` and `dedupe_chunks` give identical output; `stream()` output changes because it now dedupes across batches (25,985 instead of 27,312 chunks on the 100 MiB synthetic corpus), so re-index streamed corpora. `run()` peak memory fell by about two thirds on that corpus. End to end, `Pipeline.run` is faster than a minimal BeautifulSoup + LangChain + exact-dedupe recipe. Before and after numbers for each are in [`benchmarks/README.md`, "Changes since 0.4.0"](benchmarks/README.md#changes-since-040).
- The dedupe index ranks shingles with a fixed array of 8-bit counters instead of a hash map rebuilt by sorting every retained shingle, so re-ranking as it grows is one linear pass; `run()` and `stream()` share that path at any input size. Scoring makes one pass over each chunk's words, normalization and shingle hashing touch each byte once, and cleaning and chunking allocate less.
- Dedupe keys use one 128-bit XXH3 pass (new `xxhash-rust` dependency) instead of two SipHash passes, and `dedupe_chunks` builds each chunk's Python string once instead of copying it into every removed entry and group.
- Frontmatter detection no longer copies the document to find its first non-blank character (a 50 MiB document with leading blank lines allocated 50 MiB), and `stream()` keeps four integers per retained chunk instead of a `ChunkMetadata` to report the kept chunk of later duplicates.
- Code-block language detection (`code_language`) runs in Rust and frontmatter detection exits early for documents without it; published wheels and the Docker image use fat LTO (`--profile dist`), while local and CI `--release` builds use thin LTO to build about twice as fast.
- Lower peak memory, same output: folder runs keep each file's path as a string instead of a `Path`, `run()` with `keep="first"` skips the keep-order bookkeeping and frees dedupe temporaries before scoring, the JSON reader parses from the file in pieces instead of reading it whole, and record readers write their output incrementally.
- `benchmarks/scale.py`: a warmup run before measuring (`--no-warmup` to skip), and the RSS growth column fits the current RSS instead of the `ru_maxrss` peak.
- Native core: near-duplicate checks stop comparing a candidate once it can no longer reach the threshold (about 3.5x faster `dedupe_chunks` and `DedupeIndex` on 6,000 templated 400-word chunks); one-pass ASCII word statistics in scoring; `memchr` scanning of plain text in cleaning; `dedupe_chunks` and custom cleaners return the caller's string objects instead of copies. Output is unchanged.
- `preembed check --report x.html` and `check --no-dedupe` stream batches like plain `check`, with identical output, instead of a full `run()`, so their peak memory no longer grows with the corpus text. `--no-dedupe` scores each chunk's first copy twice (as itself and as a repeat), so it is slower than before. HTML reports are built in one pass over the chunks, and `check` adds up each batch's word counts instead of splitting every chunk again.

## [0.4.0] - 2026-12-02

### Added
- `.mdx`, `.rst`, `.adoc`, `.asciidoc`, `.org`, `.tex`, `.xhtml`, `.tsv`, and `.text` files load from folders. Skipped files are reported in a `skipped_unsupported_files` warning.
- `Pipeline(keep=...)` and `--keep` choose which copy dedupe keeps: `first` (default), `newest`, `oldest`, or a custom function of `DocumentInfo`.
- `Pipeline(group=...)` and `--group` treat files as versions of one document and process only the version `keep` prefers. Skipped versions are listed in `PipelineResult.superseded`.
- `PipelineResult.duplicates` lists each removed chunk, its kind (`exact`, `normalized`, `near_duplicate`), and the chunk kept instead. `preembed check` summarizes them.
- `benchmarks/real_docs.py`: benchmark on a real versioned docs folder (crewAI).
- `llms.txt` project summary.

### Changed
- Cleaning drops elements whose class, id, aria-label, or role mark them as boilerplate (cookie and consent banners, newsletters, share and related links, sidebars, dialogs), and `<aside>` elements unless they are callouts such as notes or warnings. An attribute match never removes more than half of a document.
- HTML `<pre>` blocks become fenced code in `clean_text(preserve_structure=True)` and `Pipeline`, keeping their indentation.
- Oversized code blocks are split between lines, with opening and closing fences kept on chunks that contain code.
- Because of these cleaning and chunking changes, cleaned text and chunk boundaries can differ from 0.3.0. Re-index if you compare chunks across versions.

### Fixed
- MDX docs folders were silently skipped (crewAI's docs loaded 6 of about 48,000 files).
- `Pipeline` and `clean_text(preserve_structure=True)` removed indentation inside fenced code blocks.
- Text that only looks like a tag was deleted: `if a<b and c>d` became `if a d`, and `x < 3 and y > 2` lost its middle. A `<` now starts a tag only for known structural or void elements, or elements closed elsewhere in the document; markdown code spans and fences are never tag-stripped.
- Splitting an oversized code block could leave a chunk containing only a closing fence.

## [0.3.0] - 2026-11-30

### Added
- `OffsetTokenizer` protocol: tokenizers that also provide `token_spans(text)` let token mode count tokens per candidate chunk from one tokenization of the document.

### Changed
- Token-mode chunking with tiktoken (`enc.encode_ordinary` / `enc.encode`) uses token offsets automatically: ~2.5x faster on the benchmark (within ~1.2x of LangChain). Every emitted chunk and every overlap is still counted exactly, so budgets and exact-slice guarantees are unchanged; chunk boundaries can differ slightly from 0.2.0.
- Rust sources are formatted with `rustfmt`, and CI enforces `cargo fmt --check` and `cargo clippy --all-targets -D warnings`.

### Removed
- `Pipeline(report=...)`: the field was never read and had no effect.
- CI "Security Audit" job (preembed has no runtime dependencies, so `pip-audit` only audited the CI runner) and "Benchmark Smoke" job (duplicated `tests/test_benchmarks.py`).
- `tools/agents/` (the multi-agent orchestrator added in 0.2.0) was removed as a failed trial: it was never used for real work and was only ever exercised against a fake agent in its own tests. It also stays out of the library's scope.

### Fixed
- Token overlap could exceed the configured limit when an overlap tail was shortened to fit before the next unit, because the shortened text can tokenize to more tokens on its own. Shortened tails are now re-checked exactly.

## [0.2.0] - 2026-11-30

### Added
- Python 3.13 and 3.14 support (PyO3 0.30); wheels for CPython 3.10-3.14 on Linux x86_64/aarch64, macOS arm64/x86_64, and Windows.
- `register_cleaner` / `clear_cleaners`: regex cleaning rules compiled once and run in Rust inside `clean_text` and `Pipeline`.
- `register_score_rule` / `clear_score_rules`: regex score adjustments with optional warning labels, matched in one pass with a Rust `RegexSet`.
- `tokenizer=` on `score_chunks` and `Pipeline` for real token counts and token-based chunk budgets; CLI `--tokenizer tiktoken:<encoding>`.
- Reproducible benchmark suite (`benchmarks/`, `bench` extra) comparing speed and duplicate/boilerplate quality against BeautifulSoup, LangChain, semchunk, chonkie, and datasketch.
- `tools/agents/`: stdlib orchestrator for research/code/review agents with per-task model routing, isolated worktrees, validation gates, and no pushing by default.
- `chunk_spans()` returns chunk offsets directly, and `DedupeResult.retained_indices` maps kept chunks to their input positions.
- LangChain (`PreembedTextSplitter`, `PreembedDocumentTransformer`) and LlamaIndex (`PreembedNodeParser`, `PreembedFilter`) integrations under `preembed.integrations`, with `langchain` and `llamaindex` extras.
- `preembed` CLI: `preembed check` validates a corpus against score/duplicate thresholds with CI-friendly exit codes (0 pass, 1 threshold failure, 2 bad input), text or JSON output, and optional reports; `preembed export` streams chunks to JSONL. Also available as `python -m preembed`.
- `clean_text(..., preserve_structure=True)` keeps line and paragraph boundaries (HTML block tags become paragraph breaks).
- `examples/` sample corpus and quickstart script, exercised by the CI wheel smoke test.
- Type stub for the native `preembed_core` module.

### Changed
- `Pipeline` cleans with `preserve_structure=True`, so structure-aware chunking now sees headings, paragraphs, and code fences. Chunk boundaries can differ from 0.1.1, and offsets index into the structure-preserving cleaned text.
- HTML cleaning also drops `nav`, `footer`, `noscript`, `template`, and `svg` blocks. Self-closing and unclosed layout tags no longer hide following content.
- `Pipeline.stream()` `duplicate_ratio` now includes cross-batch removals, and batches whose chunks were all duplicates are yielded (empty, with warning `all_chunks_duplicate`) so document counts add up.
- CI: ruff pinned to 0.15.12, mypy is now a required check, examples are linted.
- Chunks are exact slices of the (cleaned) source text, so line breaks and code indentation are preserved instead of being joined with single spaces. Token budgets apply to the emitted text.
- Chunk offsets in `Pipeline` come from the chunker instead of a text search, so chunks in documents with repeated passages no longer point at an earlier copy.
- `clean_text` decodes HTML entities after stripping tags, so escaped markup such as `&lt;div&gt;` is kept as text instead of being removed.
- Custom scorer weights summing above 1 are scaled proportionally instead of being clamped.
- macOS Intel wheels are cross-compiled on Apple Silicon runners.
- Near-duplicate dedupe uses exact prefix filtering (only each chunk's rarest shingles are indexed): ~6x faster on the benchmark and no longer superlinear in corpus size. Results are unchanged; ties now resolve deterministically to the earliest retained chunk.
- Faster token-mode chunking (~6x), scoring (allocation-free), and exact-only dedupe (~15x). `Pipeline.run` on the 2000-document benchmark: 2.8s to 0.8s with identical output.

### Fixed
- The Criterion microbenchmarks (`cargo bench --bench primitives`) compile and are tracked in the repository; `criterion` was missing from the dev-dependencies.
- `chunk_text` could exceed `chunk_size` when overlap carried into the next paragraph; overlap is now trimmed to fit.
- Token-mode chunking could exceed `chunk_size` when a single word was longer than the token budget; such words are now split.

## [0.1.1] - 2026-04-29

### Fixed
- sdist now includes LICENSE file.
- Structured error types (`PreembedError`) with context from native extension.
- Rust FFI validates chunk_size, overlap, and dedupe threshold before processing.

### Added
- `PreembedError` exception for native extension errors.
- Linux ARM (aarch64) wheel builds.
- macOS Intel (x86_64) wheel builds.
- CI smoke test: builds wheel, installs, verifies quickstart.
- Automated PyPI publishing via Trusted Publishing.

## [0.1.0] - 2026-04-29

### Added
- `clean_text`, `chunk_text`, `dedupe_chunks`, `score_chunks`: Rust-backed primitives.
- `Pipeline` orchestrator with `run()` and `stream()` (batched iteration with cross-batch dedupe).
- `progress` callback on `Pipeline.run()` and `Pipeline.stream()`.
- `register_scorer` / `clear_scorers`: pluggable custom scoring.
- `Tokenizer` and `Scorer` runtime-checkable protocols.
- `__version__` from `importlib.metadata`.
- JSON, Markdown, and HTML diagnostics reports.
- Token-mode chunking with pluggable tokenizer.
- Benchmark harness + real-world corpus (16 sources, 4.4 MB).
- Criterion microbenchmarks for Rust primitives.
- Proptest fuzz tests for Rust core.
- Hypothesis property tests for Python API.
- CI: lint, format, mypy, coverage, security audit, benchmark smoke, weekly wheels.
