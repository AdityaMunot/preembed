# Examples

`sample_corpus/` is a small, deliberately messy corpus:

| File | What it exercises |
|---|---|
| `guides/account-recovery.md` | Clean markdown with headings and a code fence |
| `guides/account-recovery-copy.md` | Exact copy of the guide above; dedupe keeps one |
| `guides/rate-limits.md` | Clean markdown |
| `web/pricing.html` | Real content wrapped in `<script>`, `<style>`, `<nav>`, and `<footer>` noise |
| `web/footer.html` | Boilerplate-only page (cleans to nothing) |
| `logs/worker.log` | Repetitive log lines (flagged `low_information_density`) |

## Command line

```bash
preembed check examples/sample_corpus --chunk-size 128 --overlap 16 --report report.html
preembed check examples/sample_corpus --max-duplicate-ratio 0.1   # exits 1: duplicates found
preembed export examples/sample_corpus -o chunks.jsonl --min-score 0.5
```

## Python

```bash
python examples/quickstart.py                 # bundled corpus
python examples/quickstart.py path/to/docs    # your own corpus
```

## Notebook

`tutorial.ipynb` walks through a full run on `sample_corpus/`: stats, duplicates, scores, word vs semantic chunking, a scoring preset, JSONL export, and a before/after retrieval comparison.
