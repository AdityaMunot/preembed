"""Build the native extension from a worktree's own sources for the pytest gate.

Agents may edit Rust code, so the extension copied from the main checkout can be
stale. This builds a wheel with a worktree-local cargo target dir and output dir
(parallel tasks never share build outputs) and places the compiled module next to
the worktree's Python sources, which pytest imports first (``pythonpath = ["python"]``).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

BUILD_DIR = ".agent-build"
PACKAGE = "preembed"
EXTENSION_PREFIX = "preembed_core"


def extract_extension(wheel: Path, package_dir: Path) -> list[Path]:
    """Copy the compiled extension module(s) from ``wheel`` into ``package_dir``."""
    written: list[Path] = []
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            path = Path(name)
            if (
                path.parent.name == PACKAGE
                and path.name.startswith(EXTENSION_PREFIX)
                and path.suffix in {".so", ".pyd"}
            ):
                for stale in package_dir.glob(f"{EXTENSION_PREFIX}*{path.suffix}"):
                    stale.unlink()
                target = package_dir / path.name
                target.write_bytes(archive.read(name))
                written.append(target)
    if not written:
        raise RuntimeError(f"no {EXTENSION_PREFIX} extension module found in {wheel}")
    return written


def build(workdir: Path, python: str) -> list[Path]:
    """Build a debug wheel from ``workdir`` and install its extension in place."""
    build_dir = workdir / BUILD_DIR
    wheels = build_dir / "wheels"
    for old in wheels.glob("*.whl"):
        old.unlink()
    env = dict(os.environ, CARGO_TARGET_DIR=str(build_dir / "target"))
    subprocess.run(
        [python, "-m", "maturin", "build", "--out", str(wheels), "-i", python],
        cwd=workdir,
        env=env,
        check=True,
    )
    newest = max(wheels.glob("*.whl"), key=lambda wheel: wheel.stat().st_mtime)
    return extract_extension(newest, workdir / "python" / PACKAGE)


def main(argv: list[str] | None = None) -> int:
    """Build the extension for the current (or given) worktree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    for path in build(args.workdir.resolve(), args.python):
        print(f"installed {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
