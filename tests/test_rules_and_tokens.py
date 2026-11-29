"""Tests for regex cleaning/score rules and tokenizer-aware counting."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from preembed import (
    Pipeline,
    clean_text,
    clear_cleaners,
    clear_score_rules,
    clear_scorers,
    register_cleaner,
    register_score_rule,
    register_scorer,
    score_chunks,
)
from preembed.cli import main

PROSE = (
    "Administrators rotate recovery tokens after confirming the requester identity, "
    "recording the approval ticket, and notifying the security team on call."
)


@pytest.fixture(autouse=True)
def _reset_registries() -> Iterator[None]:
    yield
    clear_cleaners()
    clear_score_rules()
    clear_scorers()


def test_register_cleaner_applies_rules_in_order_with_groups():
    register_cleaner(r"Page \d+ of \d+")
    register_cleaner(r"(\w+)@example\.com", "$1@redacted")

    assert clean_text("<p>Page 2 of 9 mail bob@example.com</p>") == (
        " mail bob@redacted"
    )


def test_register_cleaner_rejects_invalid_pattern_and_keeps_existing_rules():
    register_cleaner("foo")

    with pytest.raises(ValueError, match="invalid regex"):
        register_cleaner("(")

    assert clean_text("foo bar") == " bar"


def test_clear_cleaners_restores_default_cleaning():
    register_cleaner("bar")
    clear_cleaners()

    assert clean_text("foo bar") == "foo bar"


def test_pipeline_uses_registered_cleaners():
    register_cleaner(r"(?i)confidential - do not distribute")

    result = Pipeline(chunk_size=50, overlap=0).run(
        f"CONFIDENTIAL - DO NOT DISTRIBUTE {PROSE}"
    )

    assert "CONFIDENTIAL" not in result.chunks[0]


def test_register_score_rule_penalizes_and_labels_matches():
    baseline = score_chunks([PROSE, f"Impressum Datenschutz {PROSE}"])
    register_score_rule(r"(?i)impressum|datenschutz", -0.3, warning="boilerplate")

    scored = score_chunks([PROSE, f"Impressum Datenschutz {PROSE}"])

    assert scored[0].score == baseline[0].score
    assert scored[0].warnings == baseline[0].warnings
    assert scored[1].score == pytest.approx(baseline[1].score - 0.3, abs=1e-3)
    assert "boilerplate" in scored[1].warnings


def test_score_rules_stack_and_clamp():
    register_score_rule("tokens", 0.9)
    register_score_rule("security", 0.9)

    assert score_chunks([PROSE])[0].score == 1.0


@pytest.mark.parametrize(
    ("weight", "error"),
    [(0, ValueError), (1.5, ValueError), ("0.1", TypeError), (True, TypeError)],
)
def test_register_score_rule_validates_weight(weight: object, error: type) -> None:
    with pytest.raises(error):
        register_score_rule("x", weight)  # type: ignore[arg-type]


def test_custom_scorer_weights_above_one_are_scaled_proportionally():
    @register_scorer("always_one", weight=1.0)
    def _one(text: str) -> float:
        return 1.0

    @register_scorer("always_zero", weight=1.0)
    def _zero(text: str) -> float:
        return 0.0

    assert score_chunks([PROSE])[0].score == 0.5


def _char_tokenizer(text: str) -> list[str]:
    return list(text)


def test_score_chunks_reports_tokenizer_counts():
    scored = score_chunks(["hello world"], tokenizer=_char_tokenizer)

    assert scored[0].tokens == len("hello world")


def test_pipeline_tokenizer_budgets_chunks_in_tokens():
    result = Pipeline(chunk_size=40, overlap=0, tokenizer=_char_tokenizer).run(PROSE)

    assert len(result.chunks) > 1
    assert all(len(chunk) <= 40 for chunk in result.chunks)
    assert [c.tokens for c in result.scored_chunks] == [len(c) for c in result.chunks]


def test_pipeline_rejects_non_callable_tokenizer():
    with pytest.raises(TypeError):
        Pipeline(tokenizer="cl100k").run(PROSE)  # type: ignore[arg-type]


def test_cli_tokenizer_uses_tiktoken_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = types.ModuleType("tiktoken")
    encoding = types.SimpleNamespace(encode_ordinary=_char_tokenizer)
    fake.get_encoding = lambda name: encoding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    (tmp_path / "doc.txt").write_text(PROSE, encoding="utf-8")

    code = main(
        [
            "check",
            str(tmp_path),
            "--tokenizer",
            "tiktoken:fake",
            "--chunk-size",
            "60",
            "--overlap",
            "0",
            "--max-low-quality-ratio",
            "1",
            "--format",
            "json",
        ]
    )

    assert code == 0
    assert '"chunks": 3' in capsys.readouterr().out


def test_cli_rejects_unknown_tokenizer_spec(tmp_path: Path) -> None:
    (tmp_path / "doc.txt").write_text(PROSE, encoding="utf-8")

    assert main(["check", str(tmp_path), "--tokenizer", "bpe"]) == 2


def test_cli_tiktoken_tokenizer_accepts_special_token_text(tmp_path: Path) -> None:
    pytest.importorskip("tiktoken")
    (tmp_path / "doc.txt").write_text(
        f"Training data ends with &lt;|endoftext|&gt; marker. {PROSE}",
        encoding="utf-8",
    )

    code = main(
        [
            "check",
            str(tmp_path),
            "--tokenizer",
            "tiktoken:cl100k_base",
            "--max-low-quality-ratio",
            "1",
        ]
    )

    assert code == 0
