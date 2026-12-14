"""Keep the public API and its documented stability table in sync."""

import ast
import re
import warnings
from pathlib import Path

import preembed
from preembed._deprecation import deprecated

STABILITY_DOC = Path(__file__).resolve().parents[1] / "docs" / "API_STABILITY.md"
ROW = re.compile(r"^\|\s*`([A-Za-z_]\w*)`\s*\|\s*(stable|experimental)\s*\|")
ADAPTER_ROW = re.compile(
    r"^\|\s*`(\w+)`\s*\|\s*`(preembed\.(?:integrations\.\w+|progress|web))`\s*\|"
    r"\s*(stable|experimental)\s*\|"
)
PACKAGE_DIR = Path(preembed.__file__).resolve().parent


def test_all_matches_documented_stability_table():
    rows = [ROW.match(line) for line in STABILITY_DOC.read_text().splitlines()]
    documented = [match.group(1) for match in rows if match]

    assert len(documented) == len(set(documented)), "name documented twice"
    assert sorted(documented) == sorted(preembed.__all__)


def _module_all(module: str) -> set[str]:
    # Parsed, not imported, so the check runs without LangChain or LlamaIndex.
    relative = module.removeprefix("preembed.").replace(".", "/") + ".py"
    tree = ast.parse((PACKAGE_DIR / relative).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        ):
            return set(ast.literal_eval(node.value))
    raise AssertionError(f"{module} has no __all__")


def test_submodules_match_documented_table():
    documented: dict[str, set[str]] = {}
    for line in STABILITY_DOC.read_text().splitlines():
        if match := ADAPTER_ROW.match(line):
            documented.setdefault(match.group(2), set()).add(match.group(1))

    assert set(documented) == {
        "preembed.integrations.langchain",
        "preembed.integrations.llamaindex",
        "preembed.progress",
        "preembed.web",
    }
    for module, names in documented.items():
        assert names == _module_all(module), module


def test_deprecated_warns_at_caller_and_still_runs():
    @deprecated("use new_add", since="0.5.0", removed_in="0.6.0")
    def old_add(a, b=1):
        """Add numbers."""
        return a + b

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = old_add(2, b=3)

    assert result == 5
    assert old_add.__doc__ == "Add numbers."
    [warning] = caught
    assert warning.category is DeprecationWarning
    assert warning.filename == __file__
    message = str(warning.message)
    assert "old_add is deprecated since 0.5.0" in message
    assert "removed in 0.6.0: use new_add" in message
