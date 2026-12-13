"""Tests for regex cleaning/score rules and tokenizer-aware counting."""

from __future__ import annotations

import sys
import types
import warnings
from collections import UserDict
from collections.abc import Iterator
from pathlib import Path

import pytest

from preembed import (
    chunk_spans,
    chunk_text,
    Pipeline,
    clean_text,
    clear_cleaners,
    clear_score_rules,
    clear_scorers,
    dedupe_chunks,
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

    assert clean_text("<p>Page 2 of 9 mail bob@example.com</p>") == "mail bob@redacted"


def test_whitespace_left_by_a_cleaning_rule_is_normalized():
    register_cleaner(r"Page \d+ of \d+")

    assert clean_text("Intro text. Page 3 of 9 More text.") == "Intro text. More text."
    assert (
        clean_text("# T\n\nIntro. Page 3 of 9\n\nNext.", preserve_structure=True)
        == "# T\n\nIntro.\n\nNext."
    )


def test_register_cleaner_rejects_invalid_pattern_and_keeps_existing_rules():
    register_cleaner("foo")

    with pytest.raises(ValueError, match="invalid regex"):
        register_cleaner("(")

    assert clean_text("foo bar") == "bar"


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


class _CharSpanTokenizer:
    """One token per character, reporting spans; `lie` under-reports to test safety."""

    def __init__(self, lie: bool = False) -> None:
        self.lie = lie
        self.calls = 0

    def __call__(self, text: str) -> list[str]:
        self.calls += 1
        return list(text)

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        if self.lie:
            # Claims two characters per token, so estimates are half the real count.
            return [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
        return [(i, i + 1) for i in range(len(text))]


def test_offset_tokenizer_matches_plain_tokenizer_output():
    text = "\n\n".join(
        f"Paragraph {i} " + "words here " * (i % 7 + 1) for i in range(40)
    )

    fast = chunk_text(text, 50, 8, mode="token", tokenizer=_CharSpanTokenizer())
    plain = chunk_text(text, 50, 8, mode="token", tokenizer=_char_tokenizer)

    assert all(chunk in text and len(chunk) <= 50 for chunk in fast)
    assert " ".join(fast).split() and set(text.split()) <= set(" ".join(fast).split())
    assert abs(len(fast) - len(plain)) <= max(2, len(plain) // 10)


def test_offset_tokenizer_calls_tokenizer_far_less():
    text = "\n\n".join("alpha beta gamma delta " * 5 for _ in range(60))
    with_spans = _CharSpanTokenizer()

    chunk_text(text, 64, 8, mode="token", tokenizer=with_spans)
    plain_calls = []
    chunk_text(
        text, 64, 8, mode="token", tokenizer=lambda t: plain_calls.append(1) or list(t)
    )

    assert with_spans.calls < len(plain_calls) / 2


def test_wrong_token_spans_never_break_the_budget():
    text = "\n\n".join("lorem ipsum dolor sit amet " * 4 for _ in range(30))

    chunks = chunk_text(
        text, 40, 5, mode="token", tokenizer=_CharSpanTokenizer(lie=True)
    )

    assert chunks
    assert all(chunk in text and len(chunk) <= 40 for chunk in chunks)


def test_tiktoken_bound_method_uses_offsets_and_respects_budget():
    tiktoken = pytest.importorskip("tiktoken")
    encoding = tiktoken.get_encoding("cl100k_base")
    text = "\n\n".join(
        f"## Section {i}\nnaïve café 🚀 data <|endoftext|> " + "token " * (i % 9 + 3)
        for i in range(50)
    )

    chunks = chunk_text(text, 48, 6, mode="token", tokenizer=encoding.encode_ordinary)

    assert chunks
    assert all(chunk in text for chunk in chunks)
    assert max(len(encoding.encode_ordinary(chunk)) for chunk in chunks) <= 48


def test_tiktoken_fast_path_falls_back_on_lone_surrogates():
    tiktoken = pytest.importorskip("tiktoken")
    encode = tiktoken.get_encoding("cl100k_base").encode
    text = "hello world \ud800 more words here and there"

    fast = chunk_text(text, 5, 0, mode="token", tokenizer=encode)

    assert fast == chunk_text(text, 5, 0, mode="token", tokenizer=lambda s: encode(s))


def _overlap_token_counts(text, spans, count):
    return [
        count(text[next_start:end])
        for (_, end), (next_start, _) in zip(spans, spans[1:])
        if next_start < end
    ]


def test_token_overlap_limit_holds_on_offset_fast_path():
    tiktoken = pytest.importorskip("tiktoken")
    encoding = tiktoken.get_encoding("cl100k_base")
    text = "\n\n".join(
        f"Section {i}: naïve café 🚀 " + "alpha beta gamma delta " * (i % 11 + 2)
        for i in range(80)
    )

    for overlap in (1, 4, 12):
        spans = chunk_spans(
            text, 40, overlap, mode="token", tokenizer=encoding.encode_ordinary
        )
        overlaps = _overlap_token_counts(
            text, spans, lambda s: len(encoding.encode_ordinary(s))
        )
        assert overlaps and max(overlaps) <= overlap


def test_token_overlap_limit_holds_with_wrong_token_spans():
    text = "\n\n".join("lorem ipsum dolor sit amet " * 4 for _ in range(30))

    spans = chunk_spans(
        text, 40, 6, mode="token", tokenizer=_CharSpanTokenizer(lie=True)
    )

    assert max(_overlap_token_counts(text, spans, len)) <= 6


class _StartSensitiveTokenizer:
    """One token per character, plus 5 when the text starts with "q".

    The reported spans ignore that start cost, as a real tokenizer's offsets ignore
    how a slice would tokenize on its own.
    """

    def __call__(self, text: str) -> list[str]:
        return list(text) + (["!"] * 5 if text.startswith("q") else [])

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text))]


def test_overlap_limit_holds_when_fitting_drops_leading_words():
    tokenizer = _StartSensitiveTokenizer()
    # The overlap tail "p q" fits (3 tokens). Fitting it before the next paragraph
    # drops "p", and "q" alone costs 6 tokens, more than the overlap of 3.
    text = "aaaaaaaaaaaaaaa p q\n\n" + "b" * 17

    spans = chunk_spans(text, 20, 3, mode="token", tokenizer=tokenizer)

    overlaps = _overlap_token_counts(text, spans, lambda part: len(tokenizer(part)))
    assert all(count <= 3 for count in overlaps)
    assert all(len(tokenizer(text[a:b])) <= 20 for a, b in spans)


@pytest.mark.parametrize(
    ("register", "message"),
    [
        (lambda: register_cleaner(1), "pattern and replacement must be strings"),
        (
            lambda: register_cleaner("x", None),
            "pattern and replacement must be strings",
        ),
        (lambda: register_score_rule(1, 0.5), "pattern must be a string"),
        (lambda: register_score_rule("x", 0.5, warning=1), "warning must be a string"),
        (lambda: register_scorer("x")(1), "scorer must be callable"),
        (lambda: score_chunks(["a"], tokenizer=1), "tokenizer must be callable"),
        (lambda: score_chunks(["a"], tokenizer=len), "must return an iterable"),
        (lambda: score_chunks(["a"], config={}), "config must be a ScoreConfig"),
    ],
)
def test_registration_and_scoring_reject_wrong_types(register, message):
    with pytest.raises(TypeError, match=message):
        register()


def test_rejected_score_rule_is_not_registered():
    before = score_chunks([PROSE])

    with pytest.raises(TypeError):
        register_score_rule("tokens", -0.5, warning=1)  # type: ignore[arg-type]

    assert score_chunks([PROSE]) == before


def test_register_scorer_rejects_out_of_range_weight():
    with pytest.raises(ValueError, match="weight must be between 0"):
        register_scorer("x", weight=0)
    with pytest.raises(ValueError, match="weight must be between 0"):
        register_scorer("x", weight=1.5)


def test_custom_scorer_that_raises_counts_as_neutral_and_warns_once():
    base = score_chunks([PROSE, PROSE])[0].score

    @register_scorer("broken", weight=0.5)
    def _broken(text: str) -> float:
        raise RuntimeError("boom")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scored = score_chunks([PROSE, PROSE])

    assert [chunk.score for chunk in scored] == [round(0.5 * base + 0.25, 3)] * 2
    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    assert "'broken'" in str(caught[0].message)
    assert "RuntimeError: boom" in str(caught[0].message)


def test_scorer_registered_while_scoring_applies_from_the_next_call():
    base = score_chunks([PROSE])[0].score

    def _one(text: str) -> float:
        return 1.0

    @register_scorer("registers_another", weight=0.5)
    def _zero(text: str) -> float:
        if not registered:
            registered.append(register_scorer("late", weight=0.5)(_one))
        return 0.0

    registered: list[object] = []

    assert score_chunks([PROSE])[0].score == round(0.5 * base, 3)
    assert score_chunks([PROSE])[0].score == 0.5


class _HuggingFaceLikeTokenizer:
    """Returns a mapping of encodings, like a transformers tokenizer's __call__."""

    def __call__(self, text: str) -> UserDict:
        ids = list(range(len(text.split())))
        return UserDict(input_ids=ids, attention_mask=[1] * len(ids))


def test_tokenizer_returning_a_mapping_is_rejected_with_usage_hint():
    with pytest.raises(TypeError, match=r"hf_tokenizer\.tokenize"):
        score_chunks([PROSE], tokenizer=_HuggingFaceLikeTokenizer())


@pytest.mark.parametrize("flag", ["exact", "normalized", "near_duplicates"])
def test_dedupe_chunks_rejects_non_boolean_flags(flag):
    with pytest.raises(TypeError, match=f"{flag} must be a boolean"):
        dedupe_chunks(["a", "a"], **{flag: 1})


def test_clearing_score_rules_while_scoring_uses_the_rules_matched(monkeypatch):
    import preembed.preembed_core as core

    native = core.PatternSet

    class ClearsWhileMatching:
        """Runs clear_score_rules() between matching and applying, like a thread."""

        def __init__(self, patterns: list[str]) -> None:
            self.inner = native(patterns)

        def matches(self, texts: list[str]) -> list[list[int]]:
            found = self.inner.matches(texts)
            clear_score_rules()
            return found

    monkeypatch.setattr(core, "PatternSet", ClearsWhileMatching)
    register_score_rule("recovery tokens", -0.5, warning="matched")
    baseline = score_chunks([PROSE])[0]  # the call that clears the rules

    [chunk] = score_chunks([PROSE])
    assert "matched" in baseline.warnings
    assert "matched" not in chunk.warnings
