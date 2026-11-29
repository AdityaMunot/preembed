"""Tests for the build-extension gate helper and its place in the gate order."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_extension  # noqa: E402

AGENTS_DIR = Path(__file__).resolve().parents[1]


def _wheel(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def test_extract_extension_replaces_stale_module(tmp_path: Path) -> None:
    package = tmp_path / "python" / "preembed"
    package.mkdir(parents=True)
    (package / "preembed_core.cpython-312-darwin.so").write_bytes(b"stale")
    wheel = _wheel(
        tmp_path / "preembed.whl",
        {
            "preembed/__init__.py": b"",
            "preembed/preembed_core.cpython-313-darwin.so": b"fresh",
        },
    )

    written = build_extension.extract_extension(wheel, package)

    assert [p.name for p in written] == ["preembed_core.cpython-313-darwin.so"]
    assert [p.read_bytes() for p in package.glob("preembed_core*.so")] == [b"fresh"]


def test_extract_extension_requires_a_native_module(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path / "empty.whl", {"preembed/__init__.py": b""})

    with pytest.raises(RuntimeError, match="no preembed_core"):
        build_extension.extract_extension(wheel, tmp_path)


def test_build_gate_runs_before_pytest() -> None:
    config = tomllib.loads((AGENTS_DIR / "agents.toml").read_text(encoding="utf-8"))
    names = [step["name"] for step in config["gates"]["steps"]]

    assert names.index("build-extension") < names.index("pytest")
