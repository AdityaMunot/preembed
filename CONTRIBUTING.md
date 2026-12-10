# Contributing

Thanks for helping. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). For questions or to discuss an idea before writing code, use [Discussions](https://github.com/AdityaMunot/preembed/discussions); for bugs, [open an issue](https://github.com/AdityaMunot/preembed/issues/new/choose) with a minimal reproduction. Report security problems privately as described in [SECURITY.md](SECURITY.md).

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

## Pull requests

`main` is protected: changes land through squash-merged pull requests only (no direct or force pushes), every CI check must pass (lint, Python 3.10 to 3.14 tests, integration tests, wheel smoke test, Rust tests), review threads must be resolved, and an approving review from the maintainer is required. New pushes dismiss earlier approvals.

Name branches `user/<github-username>/<topic>`, for example `user/adityamunot/fix-csv-reader`; the repository rejects other new branch names (Dependabot's `dependabot/...` and Copilot's `copilot/...` branches are allowed). Pull requests from forks can use any branch name.

## Dependency updates

Dependabot opens grouped pull requests for GitHub Actions and the Rust crate weekly, and for the fuzz crate, Python extras and docs requirements monthly. The `bench` extra pins the library versions behind the published benchmark tables: if Dependabot bumps one, re-run the affected benchmarks before merging, or close the PR.

## Release checklist

1. Set `version` to `X.Y.Z` in `pyproject.toml` and `rust/Cargo.toml` (between releases they carry a development version such as `0.5.0.dev0` and `0.5.0-dev.0`).
2. Rename `## [Unreleased]` in `CHANGELOG.md` to the version and release date, and check `docs/MIGRATING.md` covers the release.
3. Set `version` and `date-released` in `CITATION.cff`.
4. Replace the "Unreleased" entries in `docs/API_STABILITY.md` with the version.
5. Update the Docker tag examples (`0.4.0`) in `README.md` and `docs/getting-started.md`.
6. Rerun the benchmarks (`benchmarks/run_benchmarks.py`, `real_docs.py`, `scale.py`; `pip install -e ".[bench]"` for the pinned competitors) and update the numbers and dates in `benchmarks/README.md`, `docs/benchmarks.md`, and `README.md`.
7. Merge, then publish: `gh release create vX.Y.Z --title vX.Y.Z --notes-file <notes>` (creates the tag). Publishing the release checks that the tag matches the version, builds, smoke tests and uploads wheels (`publish.yml`), and pushes the Docker image (`latest` only for non-prereleases).
8. Once the release is on PyPI, remove the pre-release install notes: the "Docs track `main`" admonition in `docs/index.md` and the install-from-`main` text in the first cell of `examples/tutorial.ipynb`. Then set the next development version from step 1.
