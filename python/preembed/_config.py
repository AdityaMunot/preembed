"""Reading and writing pipeline config files (JSON, YAML, TOML)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

VERSION_KEY = "preembed_version"
_JSON_SUFFIXES = (".json",)
_YAML_SUFFIXES = (".yaml", ".yml")
_TOML_SUFFIXES = (".toml",)
# Config keys that may name a function; their FILE.py paths are relative to the file.
_FUNCTION_KEYS = ("keep", "group")


def load_function(spec: str, option: str, choices: str = "") -> Callable[..., Any]:
    """Load FILE.py:FUNCTION or MODULE:FUNCTION. This executes the named code."""
    target, sep, name = spec.rpartition(":")
    if not sep or not target or not name:
        raise ValueError(
            f"unsupported {option} {spec!r}; expected {choices}"
            "FILE.py:FUNCTION, or MODULE:FUNCTION"
        )
    try:
        if target.endswith(".py"):
            module_spec = importlib.util.spec_from_file_location(
                f"_preembed_{option.strip('-')}_policy", target
            )
            if module_spec is None or module_spec.loader is None:
                raise ImportError(f"cannot import {target}")
            module = importlib.util.module_from_spec(module_spec)
            # Registered first so dataclasses and similar can find their module.
            sys.modules[module_spec.name] = module
            try:
                module_spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[module_spec.name]
                raise
        else:
            module = importlib.import_module(target)
    except Exception as exc:
        raise ValueError(f"cannot load {option} {spec!r}: {exc}") from exc
    function = getattr(module, name, None)
    if not callable(function):
        raise ValueError(f"{option} {spec!r}: {name!r} is not a function in {target}")
    return function


def read_config(path: Path) -> dict[str, Any]:
    """Parse a config file, choosing the format by suffix.

    A relative ``FILE.py`` in ``keep`` or ``group`` is resolved against the config
    file's folder, not the current directory.
    """
    suffix = path.suffix.lower()
    if suffix in _JSON_SUFFIXES:
        data = json.loads(path.read_text(encoding="utf-8"))
    elif suffix in _YAML_SUFFIXES:
        yaml = _yaml()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML in {path}: {exc}") from exc
    elif suffix in _TOML_SUFFIXES:
        try:
            import tomllib
        except ImportError as exc:  # Python 3.10
            raise ImportError(
                "reading .toml pipeline configs needs Python 3.11+ (tomllib); "
                "use a .json or .yaml config instead"
            ) from exc
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(_suffix_message(path, (".json", ".yaml", ".yml", ".toml")))
    if not isinstance(data, dict):
        raise ValueError(f"pipeline config {path} must contain a mapping at the top")
    for key in _FUNCTION_KEYS:
        if isinstance(data.get(key), str):
            data[key] = _relative_to(path.parent, data[key])
    return data


def _relative_to(folder: Path, spec: str) -> str:
    """A relative ``FILE.py:FUNCTION`` as a path from ``folder``; others unchanged."""
    target, sep, name = spec.rpartition(":")
    if not sep or not target.endswith(".py") or Path(target).is_absolute():
        return spec
    return f"{folder / target}:{name}"


def write_config(path: Path, config: dict[str, Any]) -> None:
    """Write a config file, choosing the format by suffix."""
    suffix = path.suffix.lower()
    if suffix in _JSON_SUFFIXES:
        text = json.dumps(config, indent=2) + "\n"
    elif suffix in _YAML_SUFFIXES:
        text = _yaml().safe_dump(config, sort_keys=False)
    else:
        raise ValueError(_suffix_message(path, (".json", ".yaml", ".yml")))
    path.write_text(text, encoding="utf-8")


def _yaml() -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            'YAML pipeline configs need PyYAML: pip install "preembed[yaml]"'
        ) from exc
    return yaml


def _suffix_message(path: Path, suffixes: tuple[str, ...]) -> str:
    return (
        f"unsupported pipeline config suffix {path.suffix!r} for {path}; "
        f"use one of {', '.join(suffixes)}"
    )
