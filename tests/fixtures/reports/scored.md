# preembed Diagnostics Report

## Stats

- Total documents: 2
- Total chunks: 5
- Average chunk size: 7.25
- Duplicate ratio: 12.50%
- Low-quality chunks: 1

## Metrics

- Processing time: 1.00s elapsed (load 0.50s, clean 0.00s, chunk 0.00s, dedupe 0.00s, score 0.25s)
- Input documents: 3
- Output chunks: 5
- Dedupe removal rate: 12.50%
- Chunk size (chars): min 0, p50 20, p95 80, max 80, mean 31.4

## Warnings

- skipped_unsupported_files: 1 (.png=1)

## Recommendations

- Review duplicate-heavy sources before embedding.
- Inspect low-scoring chunks and tune cleaning or chunk size settings.
- Consider increasing chunk_size to reduce very small chunks.
- Add source-specific boilerplate removal rules.

## Chunks

### Chunk 1

- Score: 0.1  Tokens: 8  Warnings: too_short, boilerplate  Source: docs/a.md  Index: 0  Offsets: 0..9

````text
Intro <b>&amp;</b> text with ``` fence and café
````

### Chunk 2

- Score: 0.30000000000000004  Tokens: 8  Warnings: none  Source: docs/a.md  Index: 1  Offsets: 10..19

```text
Second chunk
with a newline and a "quote"
```

### Chunk 3

- Score: 0.5  Tokens: 0  Warnings: none  Source: docs/a.md  Index: 2  Offsets: 20..29

```text

```

### Chunk 4

- Score: 0.7000000000000001  Tokens: None  Warnings: none  Source: docs/b.md  Index: 0  Offsets: 30..39

```text
x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x x 
```

### Chunk 5

- Score: None  Tokens: 4  Warnings: none  Source: docs/b.md  Index: 1  Offsets: 40..49

```text
Last chunk ~~~ tilde
```
