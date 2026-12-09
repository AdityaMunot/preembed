# Security Policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub: **Security → Report a vulnerability** on [AdityaMunot/preembed](https://github.com/AdityaMunot/preembed/security/advisories/new). Do not open a public issue. Include a minimal input that reproduces the problem. Expect a first reply within a week. Fixes go into the latest release only.

## Threat model

preembed runs locally, inside your ingestion pipeline. It has no network access and no server.

**Untrusted:** document contents (HTML, Markdown, frontmatter, any text), file and folder names in a corpus, and the layout of a corpus folder (symlinks, hidden files, depth). Hostile documents must not crash the process with anything other than a Python exception, run code, read files outside the corpus folder, take super-linear time (O(n log n) for HTML cleaning) in cleaning, chunking, or frontmatter parsing, or inject markup into HTML reports.

**Trusted:** the Python code that calls preembed, and its arguments: config values, custom tokenizers, keep/group/scorer functions, regex rules from `register_cleaner`/`register_score_rule`, and CLI options. In particular `--keep FILE.py:FUNCTION` and `--group FILE.py:FUNCTION` (and `MODULE:FUNCTION`) import and **execute** that code; only pass files you trust.

**Out of scope:** an attacker who can modify the corpus while a run is in progress (time-of-check/time-of-use races, e.g. retargeting a symlink between the check and the read; preembed checks paths, it does not open files relative to a directory handle), memory use on very large inputs (each file is read whole; cap file sizes upstream if inputs are unbounded), and near-duplicate detection on corpora built to be pairwise similar, which is inherently costly. `clean_text` extracts text for embedding; it is **not** an HTML sanitizer, and its output must not be rendered as HTML.

## Audit notes (December 2026)

Fixed:

- Folder loading followed symlinks: a corpus could include e.g. `notes.md -> ~/.ssh/id_rsa` and export it. Symlinked directories are now skipped and symlinked files are read only if they resolve inside the folder.
- Quadratic or worse time on hostile input in the HTML cleaner: unclosed noise blocks (`<nav>`, `<aside>`, …), unclosed quoted attributes, nested `<pre>` tags, unmatched code spans, and `<!`/`<?` with no `>`. The cleaner now builds sorted indexes of tag delimiters, quotes, tags by name, and backtick runs once per document, so finding the end of a tag, a noise block, or a code span is an O(log n) lookup and cleaning is O(n log n). Nested `<pre>` blocks get one fence sized over the whole outer block.
- In frontmatter: a cubic backtracking regex for TOML table headers and a quadratic escape check on long quoted lines.
- Lone surrogates in a Python `str` made `clean_text`/`chunk_text` raise; they are now replaced with U+FFFD before reaching Rust.
- Markdown reports used a fixed ```` ``` ```` fence, so chunk text containing backticks could break out of its code block.

Reviewed, no change needed:

- HTML reports escape every document-derived value (chunk text, document names, warnings, chart labels) with `html.escape` and contain no scripts or external assets.
- User regex rules compile with Rust's `regex` crate (linear time, bounded program size). The Python regexes applied to document text are linear.
- Folder walks skip hidden entries, stop at depth 8, and only read regular files (FIFOs and devices are skipped). Raw text longer than the OS path limit is treated as text, not a path. `export --output` refuses to overwrite an input document.

## Fuzzing

`rust/fuzz/` holds [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) targets for cleaning, chunking, and dedupe that check invariants (normalized output, chunks are in-order slices within `chunk_size` that drop no words, batch and streaming dedupe agree). They run weekly in `.github/workflows/fuzz.yml`. Locally, with a nightly toolchain:

```bash
cd rust && cargo +nightly fuzz run clean -- -max_total_time=60 -dict=fuzz/html.dict
```

`tests/test_property.py` also runs Hypothesis tests of `clean_text`/`chunk_text` on adversarial HTML with a time bound.
