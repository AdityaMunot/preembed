import json
from pathlib import Path

import pytest

from preembed import Pipeline, ScoreConfig, score_chunks

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "score_golden.json"
CORPUS = Path(__file__).resolve().parent.parent / "examples" / "sample_corpus"


def _words(count: int) -> str:
    return " ".join(f"distinctword{i}" for i in range(count))


def _edge_chunks() -> list[str]:
    chunks = [
        "",
        "short",
        _words(100),
        _words(1000),
        "status " * 30,
        "Home Login Contact Privacy Policy Terms of Service Copyright",
        "# Heading\n\n- item one\n- item two",
        "```python\nprint('x')\n```",
        "Ünïcödé text ÄÖÜ " * 10,
    ]
    return chunks + chunks[:3]


def _corpus_chunks() -> list[str]:
    paragraphs = []
    for path in sorted(CORPUS.rglob("*")):
        if path.is_file():
            paragraphs += path.read_text(errors="ignore").split("\n\n")
    assert paragraphs
    return paragraphs


def test_default_scores_match_pre_config_golden():
    # Recorded with the scorer as it was before ScoreConfig existed.
    golden = json.loads((GOLDEN).read_text(encoding="utf-8"))
    chunks = [case["text"] for case in golden]
    for scored in (
        score_chunks(chunks),
        score_chunks(chunks, config=ScoreConfig()),
    ):
        actual = [(c.score, c.tokens, c.warnings) for c in scored]
        assert actual == [(g["score"], g["tokens"], g["warnings"]) for g in golden]


@pytest.mark.parametrize("make", [_corpus_chunks, _edge_chunks])
def test_default_config_equals_no_config(make):
    chunks = make()
    for config in (ScoreConfig(), ScoreConfig.default()):
        assert score_chunks(chunks, config=config) == score_chunks(chunks)


def test_custom_weights_change_scores():
    chunks = [_words(100)]
    structure_only = ScoreConfig(
        length_weight=0, density_weight=0, duplicate_weight=0, structure_weight=1
    )
    assert score_chunks(chunks, config=structure_only)[0].score == 0.75
    assert score_chunks(chunks)[0].score != 0.75


def test_thresholds_change_length_warnings():
    chunks = [_words(30)]
    assert score_chunks(chunks)[0].warnings == []
    config = ScoreConfig(
        too_short_below=50, ideal_min=60, ideal_max=70, too_long_above=25 + 50
    )
    assert "too_short" in score_chunks(chunks, config=config)[0].warnings
    config = ScoreConfig(too_short_below=2, ideal_min=3, ideal_max=4, too_long_above=20)
    assert "too_long" in score_chunks(chunks, config=config)[0].warnings


def test_density_threshold_controls_warning():
    chunks = ["status " * 30]
    assert "low_information_density" in score_chunks(chunks)[0].warnings
    config = ScoreConfig(low_density_threshold=0.01)
    assert (
        "low_information_density" not in score_chunks(chunks, config=config)[0].warnings
    )


def test_extra_boilerplate_terms_trigger_warning():
    chunk = f"{_words(40)} subscribe newsletter unsubscribe advertisement"
    assert "boilerplate" not in score_chunks([chunk])[0].warnings
    config = ScoreConfig().with_extra_boilerplate(
        ["Subscribe", "newsletter", "unsubscribe", "advertisement"]
    )
    assert "boilerplate" in score_chunks([chunk], config=config)[0].warnings


def test_boilerplate_terms_can_be_replaced():
    chunk = "Home Login Contact Copyright " + _words(40)
    config = ScoreConfig(boilerplate_terms=["zzz"])
    assert "boilerplate" not in score_chunks([chunk], config=config)[0].warnings


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length_weight": -0.1},
        {"density_weight": float("nan")},
        {
            "length_weight": 0,
            "density_weight": 0,
            "duplicate_weight": 0,
            "structure_weight": 0,
        },
        {"too_short_below": 0},
        {"too_short_below": 100},
        {"ideal_max": 50},
        {"ideal_max": 2000},
        {"low_density_threshold": 1.5},
        {"duplicate_score": -1},
        {"boilerplate_terms": ["ok", " "]},
        {"boilerplate_penalty": -0.1},
    ],
)
def test_invalid_config_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        ScoreConfig(**kwargs)


def test_config_type_is_checked():
    with pytest.raises(TypeError):
        score_chunks(["x"], config={"length_weight": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Pipeline(score_config={"length_weight": 1}).run("text")  # type: ignore[arg-type]


def test_pipeline_passes_config_to_run_and_stream(tmp_path):
    (tmp_path / "a.md").write_text(_words(30))
    config = ScoreConfig(
        too_short_below=50, ideal_min=60, ideal_max=70, too_long_above=80
    )

    default = Pipeline(chunk_size=200, overlap=0).run(str(tmp_path))
    tuned = Pipeline(chunk_size=200, overlap=0, score_config=config).run(str(tmp_path))
    assert "too_short" not in default.scored_chunks[0].warnings
    assert "too_short" in tuned.scored_chunks[0].warnings

    streamed = [
        chunk
        for batch in Pipeline(chunk_size=200, overlap=0, score_config=config).stream(
            str(tmp_path)
        )
        for chunk in batch.scored_chunks
    ]
    assert "too_short" in streamed[0].warnings


def test_bare_string_boilerplate_terms_rejected():
    with pytest.raises(TypeError):
        ScoreConfig(boilerplate_terms="subscribe")  # type: ignore[arg-type]


def test_repeated_boilerplate_terms_count_once():
    chunk = f"{_words(40)} home"
    config = ScoreConfig(
        boilerplate_terms=["HOME", "home", "Home"], boilerplate_min_matches=2
    )
    assert "boilerplate" not in score_chunks([chunk], config=config)[0].warnings


def test_duplicate_warning_independent_of_duplicate_score():
    chunks = [_words(100), _words(100)]
    config = ScoreConfig(duplicate_score=1.0)
    tuned = score_chunks(chunks, config=config)
    assert "duplicate_likelihood" in tuned[0].warnings
    assert tuned[0].score < 1.0
    assert tuned[0].score < score_chunks([_words(100)], config=config)[0].score
