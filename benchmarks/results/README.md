# Benchmark results

`python benchmarks/run_benchmarks.py` writes one `<timestamp>.json` file per run
into this directory. The JSON files are git-ignored; they include the full
timings (every repeat), corpus description, configuration, Python/platform/CPU
details, and the versions of every benchmarked library.
