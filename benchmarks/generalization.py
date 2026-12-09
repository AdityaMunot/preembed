"""How much preembed removes from clean, single-version docs.

The real-corpus benchmark (``real_docs.py``) uses a docs folder with one copy of
every page per release, where dedupe removes most chunks. This script runs the
same settings (512 ``cl100k_base`` tokens, overlap 64) on docs that are not
duplicated, to show the other end of the range. Repositories are shallow-cloned
once into ``~/.cache/preembed-bench/`` and the commit SHA is recorded:

    python benchmarks/generalization.py
    python benchmarks/generalization.py --folder crewai-edge=crewAI/docs/edge/en
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from preembed import Pipeline

CACHE_DIR = Path.home() / ".cache" / "preembed-bench"
# name -> (repository URL, docs folder inside it)
REPOSITORIES = {
    "fastapi": ("https://github.com/fastapi/fastapi.git", "docs/en"),
    "pydantic": ("https://github.com/pydantic/pydantic.git", "docs"),
}


def checkout(name: str, url: str, subdir: str, cache_dir: Path) -> tuple[Path, str]:
    """Shallow sparse clone of ``subdir`` (reused if present); return it and its SHA."""
    repo = cache_dir / name
    if not repo.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse"]
            + ["--quiet", url, str(repo)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "sparse-checkout", "set", subdir], check=True
        )
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return repo / subdir, sha


def measure(
    folder: Path, tokenizer: Callable[[str], list[int]] | None
) -> dict[str, Any]:
    """Chunk ``folder`` with and without dedupe and count what dedupe removed."""
    options: dict[str, Any] = {"chunk_size": 512, "overlap": 64}
    if tokenizer is not None:
        options["tokenizer"] = tokenizer
    without = Pipeline(dedupe=False, **options).run(str(folder))
    result = Pipeline(**options).run(str(folder))
    kinds = Counter(duplicate.kind for duplicate in result.duplicates)
    before, after = len(without.chunks), len(result.chunks)
    return {
        "files": result.stats.total_documents,
        "megabytes": round(
            sum(len(chunk.encode()) for chunk in without.chunks) / 1e6, 2
        ),
        "chunks_without_dedupe": before,
        "chunks_with_dedupe": after,
        "removed": before - after,
        "removed_pct": round(100 * (before - after) / before, 2) if before else 0.0,
        "removed_by_kind": dict(kinds),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument(
        "--folder",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="also measure a local folder (repeatable)",
    )
    parser.add_argument(
        "--skip-clone", action="store_true", help="only measure --folder entries"
    )
    parser.add_argument("--out", type=Path, help="also write results as JSON")
    args = parser.parse_args(argv)

    try:
        import tiktoken

        tokenizer = tiktoken.get_encoding("cl100k_base").encode_ordinary
        unit = "512 cl100k_base tokens"
    except ImportError:
        tokenizer = None
        unit = "512 words (tiktoken not installed)"

    targets: list[tuple[str, Path, str | None]] = []
    if not args.skip_clone:
        for name, (url, subdir) in REPOSITORIES.items():
            folder, sha = checkout(name, url, subdir, args.cache_dir)
            targets.append((f"{name} {subdir}", folder, sha))
    for entry in args.folder:
        name, sep, path = entry.partition("=")
        if not sep or not Path(path).is_dir():
            parser.error(f"--folder expects NAME=PATH to a folder, got {entry!r}")
        targets.append((name, Path(path), None))

    rows = []
    for name, folder, sha in targets:
        rows.append({"corpus": name, "commit": sha, **measure(folder, tokenizer)})

    print(f"Chunks of {unit}, overlap 64; dedupe at the default settings.\n")
    print(
        "| corpus | commit | files | MB of chunk text | chunks without dedupe "
        "| removed by dedupe | removed by kind |"
    )
    print("|---|---|---:|---:|---:|---:|---|")
    for row in rows:
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(row["removed_by_kind"].items()))
        print(
            f"| {row['corpus']} | {(row['commit'] or 'local')[:7]} | {row['files']:,} "
            f"| {row['megabytes']} | {row['chunks_without_dedupe']:,} "
            f"| {row['removed']} ({row['removed_pct']}%) | {kinds or 'none'} |"
        )
    if args.out:
        args.out.write_text(json.dumps({"unit": unit, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
