---
description: How preembed splits cleaned text into structure-aware chunks in word, semantic and token modes, with exact offsets.
---

# Chunking

Chunks are exact slices of the cleaned text, not the raw file, with offsets into that cleaned text (`Chunk.start_offset`, `Chunk.end_offset`). Cleaning, including Unicode NFKC normalization, can change characters, so offsets do not index the original file. The chunker splits on headings, code fences, and paragraphs without exceeding `chunk_size`, and repeats about `overlap` units between neighbors. `overlap` must be smaller than `chunk_size`.

With `preserve_headings=True` (the default), a heading always starts the chunk that holds the beginning of its body: when a section does not fit in the current chunk, the chunk ends before the heading rather than after it. Overlap does not start partway through a heading line, except inside a section too large for one chunk, which is cut between words. The only exception is a heading so long that it and the first piece of its body cannot fit in `chunk_size` together.

Oversized code blocks split between lines with their fences attached; pieces from inside a block carry its language in `Chunk.code_language`. HTML code blocks marked `<pre><code class="language-python">` (or `lang-python`) are cleaned to a ```` ```python ```` fence, so they carry a language too.

There are three ways to measure `chunk_size`:

| Mode | Unit | Python | CLI |
|---|---|---|---|
| `word` (default) | whitespace-separated words | `Pipeline(chunk_mode="word")`, `chunk_text(text, mode="word")` | `--chunk-mode word` |
| `semantic` | words, split at paragraph then sentence boundaries | `Pipeline(chunk_mode="semantic")`, `chunk_text(text, mode="semantic")` | `--chunk-mode semantic` |
| token | tokens of your tokenizer | `Pipeline(tokenizer=...)`, `chunk_text(text, mode="token", tokenizer=...)` | `--tokenizer tiktoken:cl100k_base` |

Word and semantic modes split on whitespace, so text written without spaces (Chinese, Japanese, Thai) counts as one "word" per run of characters. Such a run is never cut, so chunks can be far larger than `chunk_size`. Until a character-based mode exists, use token mode for this text.

## Word mode

Packs words up to `chunk_size`, preferring structural boundaries. A paragraph larger than the budget is cut between words, which can split a sentence.

## Semantic mode

Keeps paragraphs whole when they fit; otherwise splits at sentence ends (not after abbreviations such as "e.g." or "Dr.", nor inside decimals), then at whitespace, and packs the units greedily up to `chunk_size` words. Overlap repeats whole trailing sentences or paragraphs when they fit in `overlap`. A sentence longer than `chunk_size` falls back to word units, so chunks cut from it, and the overlap after them, can hold part of a sentence.

```python
from preembed import chunk_text

text = (
    "Tokens expire after one day. Dr. Lee rotates them weekly, e.g. on Mondays. "
    "Revoked tokens cannot be restored."
)

chunk_text(text, chunk_size=10, overlap=0)
# ['Tokens expire after one day. Dr. Lee rotates them weekly,',
#  'e.g. on Mondays. Revoked tokens cannot be restored.']

chunk_text(text, chunk_size=10, overlap=0, mode="semantic")
# ['Tokens expire after one day.',
#  'Dr. Lee rotates them weekly, e.g. on Mondays.',
#  'Revoked tokens cannot be restored.']
```

Semantic mode measures in words and cannot be combined with a tokenizer (`ValueError`).

## Token mode

Pass any callable that returns a sequence of tokens. Every chunk is verified to fit the token budget, and `Chunk.tokens` reports real token counts:

```python
import tiktoken
from preembed import Pipeline

encoding = tiktoken.get_encoding("cl100k_base")
result = Pipeline(chunk_size=512, overlap=64, tokenizer=encoding.encode_ordinary).run("docs/")
```

Install tiktoken with the extra: `pip install "preembed[tiktoken]"`. On the CLI, `--tokenizer tiktoken:cl100k_base` does the same. tiktoken is optional because word mode (the default) needs no tokenizer, any tokenizer callable works, and tiktoken downloads its encoding files on first use. For a Hugging Face tokenizer, pass a method that returns a list rather than the tokenizer object itself, whose call returns a mapping of encodings (rejected with `TypeError`):

```python
from transformers import AutoTokenizer

hf_tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
pipeline = Pipeline(chunk_size=512, overlap=64, tokenizer=hf_tokenizer.tokenize)
# or: tokenizer=lambda s: hf_tokenizer.encode(s, add_special_tokens=False)
```

A tokenizer that also implements `token_spans(text)` (see `OffsetTokenizer`) lets the chunker tokenize each document once instead of re-tokenizing candidate chunks.

## Offsets without copies

`chunk_spans()` takes the same arguments as `chunk_text()` and returns `(start, end)` offsets instead of strings.
