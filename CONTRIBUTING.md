# Contributing

## Setup

Requires Python 3.10+ and a Rust toolchain ([rustup](https://rustup.rs/)).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,lint]"
maturin develop --release
```

## Checks

```bash
pytest
cargo test --manifest-path rust/Cargo.toml
ruff check python tests examples benchmarks
ruff format --check python tests examples benchmarks
mypy python
cargo fmt --manifest-path rust/Cargo.toml --check
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
```

CI runs all of these on every pull request.

## Guidelines

- Add tests for every behavior change.
- Keep performance-critical code in Rust and orchestration and validation in Python.
- Type-hint public Python APIs and keep docstrings to one line.
- Comment why, not what.
- Do not commit build artifacts (`rust/target/`, `*.so`, wheels).

## Scope

preembed prepares documents for embedding. Embedders, retrievers, and vector store integrations are out of scope.
