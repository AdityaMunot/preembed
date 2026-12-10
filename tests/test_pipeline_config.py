import json
import sys

import pytest
from preembed import (
    Pipeline,
    ScoreConfig,
    __version__,
    clear_cleaners,
    clear_score_rules,
    clear_scorers,
    register_cleaner,
    register_score_rule,
    chunk_text,
    register_scorer,
)
from preembed.cli import main

PROSE = (
    "Vector databases store dense embeddings so that semantic search can find "
    "related passages even when the exact keywords differ. Careful chunking keeps "
    "each passage focused on one idea, which improves retrieval precision."
)


def _custom() -> Pipeline:
    return Pipeline(
        clean=False,
        chunk_size=200,
        overlap=10,
        dedupe=False,
        keep="newest",
        on_error="collect",
        frontmatter="keep",
        chunk_mode="semantic",
        max_workers=4,
        near_duplicate_threshold=0.75,
        near_duplicates=False,
        score_config=ScoreConfig.code().with_extra_boilerplate(["sponsored"]),
    )


@pytest.mark.parametrize("pipeline", [Pipeline(), _custom()], ids=["default", "custom"])
def test_config_round_trips_through_dict_and_json(pipeline, tmp_path):
    config = pipeline.to_config()
    path = tmp_path / "pipeline.json"
    pipeline.save_config(path)

    assert config["preembed_version"] == __version__
    assert Pipeline.from_config(config) == pipeline
    assert Pipeline.from_config(json.loads(json.dumps(config))) == pipeline
    assert Pipeline.from_config(path) == pipeline
    assert Pipeline.from_config(str(path)) == pipeline


def test_config_round_trips_through_yaml(tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "pipeline.yaml"
    _custom().save_config(path)

    assert "sponsored" in path.read_text()
    assert Pipeline.from_config(path) == _custom()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="tomllib needs Python 3.11")
def test_config_loads_toml(tmp_path):
    path = tmp_path / "pipeline.toml"
    path.write_text(
        'chunk_size = 200\noverlap = 10\nkeep = "newest"\n\n'
        "[score_config]\nideal_min = 40\nboilerplate_terms = ['sponsored']\n"
    )

    assert Pipeline.from_config(path) == Pipeline(
        chunk_size=200,
        overlap=10,
        keep="newest",
        score_config=ScoreConfig(ideal_min=40, boilerplate_terms=("sponsored",)),
    )


@pytest.mark.parametrize(
    "config, name",
    [({"chunk_sise": 100}, "chunk_sise"), ({"score_config": {"weight": 1}}, "weight")],
)
def test_from_config_rejects_unknown_keys(config, name):
    with pytest.raises(ValueError, match=f"unknown .*keys: {name}"):
        Pipeline.from_config(config)


def test_from_config_validates_values():
    with pytest.raises(ValueError, match="overlap must be smaller"):
        Pipeline.from_config({"chunk_size": 10, "overlap": 10})


def test_from_config_warns_on_version_mismatch():
    with pytest.warns(UserWarning, match="saved by preembed 0.0.1"):
        pipeline = Pipeline.from_config({"preembed_version": "0.0.1", "overlap": 3})

    assert pipeline == Pipeline(overlap=3)


def test_to_config_rejects_callables_unless_not_strict():
    pipeline = Pipeline(chunk_size=99, keep=lambda info: info.name, group=len)

    with pytest.raises(ValueError, match=r"Pipeline\.keep"):
        pipeline.to_config()
    with pytest.warns(UserWarning, match="keep, group"):
        config = pipeline.to_config(strict=False)

    assert "keep" not in config
    assert "group" not in config
    assert config["chunk_size"] == 99


@pytest.mark.parametrize(
    ("register", "clear", "name"),
    [
        (lambda: register_cleaner(r"Page \d+"), clear_cleaners, "register_cleaner"),
        (
            lambda: register_score_rule("cookie", -0.3),
            clear_score_rules,
            "register_score_rule",
        ),
        (
            lambda: register_scorer("constant")(lambda text: 1.0),
            clear_scorers,
            "register_scorer",
        ),
    ],
)
def test_to_config_rejects_process_wide_registrations(register, clear, name):
    register()
    try:
        with pytest.raises(ValueError, match=name):
            Pipeline().to_config()
        with pytest.warns(UserWarning, match=name):
            config = Pipeline().to_config(strict=False)
    finally:
        clear()

    assert Pipeline.from_config(config) == Pipeline()


def test_from_config_loads_group_function_from_file(tmp_path):
    module = tmp_path / "policy.py"
    module.write_text("def by_stem(info):\n    return info.name.split('.')[0]\n")

    pipeline = Pipeline.from_config({"group": f"{module}:by_stem"})

    assert pipeline.group is not None
    assert pipeline.group.__name__ == "by_stem"


def test_config_function_files_are_relative_to_the_config(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delitem(sys.modules, "_preembed_group_policy", raising=False)
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "policy.py").write_text(
        "def by_stem(info):\n    return info.name.split('.')[0]\n"
    )
    (configs / "pipeline.json").write_text('{"group": "policy.py:by_stem"}')
    (tmp_path / "rank.py").write_text("def rank(info):\n    return info.name\n")
    (tmp_path / "doc.md").write_text("Some words about retrieval and chunking.")
    monkeypatch.chdir(tmp_path)

    pipeline = Pipeline.from_config("configs/pipeline.json")
    assert pipeline.group is not None and pipeline.group.__name__ == "by_stem"
    # A --keep flag still names a file relative to the current directory.
    args = ["--config", "configs/pipeline.json", "--keep", "rank.py:rank"]
    assert main(["check", "doc.md", *args]) != 2, capsys.readouterr().err


def test_save_config_rejects_unwritable_suffix(tmp_path):
    with pytest.raises(ValueError, match="unsupported pipeline config suffix"):
        Pipeline().save_config(tmp_path / "pipeline.toml")


def test_cli_config_dump_applies_only_given_flags(tmp_path, capsys):
    base = tmp_path / "base.json"
    Pipeline(chunk_size=100, overlap=7, frontmatter="keep").save_config(base)
    out = tmp_path / "out.json"

    code = main(["config", "dump", "--config", str(base), "--chunk-size", "50"])
    printed = json.loads(capsys.readouterr().out)
    assert main(["config", "dump", "--chunk-size", "80", "-o", str(out)]) == 0

    assert code == 0
    assert Pipeline.from_config(printed) == Pipeline(
        chunk_size=50, overlap=7, frontmatter="keep"
    )
    assert Pipeline.from_config(out) == Pipeline(chunk_size=80)


def test_cli_workers_overrides_config_only_when_given(tmp_path, capsys):
    base = tmp_path / "base.json"
    Pipeline(max_workers=2).save_config(base)

    assert main(["config", "dump", "--config", str(base)]) == 0
    kept = json.loads(capsys.readouterr().out)
    assert main(["config", "dump", "--config", str(base), "--workers", "3"]) == 0
    overridden = json.loads(capsys.readouterr().out)

    assert kept["max_workers"] == 2
    assert overridden["max_workers"] == 3


def test_cli_near_duplicate_flags_override_config(tmp_path, capsys):
    base = tmp_path / "base.json"
    Pipeline(near_duplicate_threshold=0.7, near_duplicates=False).save_config(base)

    near_on = tmp_path / "near_on.json"
    Pipeline(near_duplicate_threshold=0.7).save_config(near_on)
    flags = ["--near-threshold", "0.8", "--no-near-dupes"]

    assert main(["config", "dump", "--config", str(base)]) == 0
    kept = Pipeline.from_config(json.loads(capsys.readouterr().out))
    assert main(["config", "dump", "--config", str(near_on), *flags]) == 0
    overridden = Pipeline.from_config(json.loads(capsys.readouterr().out))

    assert kept == Pipeline(near_duplicate_threshold=0.7, near_duplicates=False)
    assert overridden == Pipeline(near_duplicate_threshold=0.8, near_duplicates=False)


@pytest.mark.parametrize("value", ["0", "1.5", "high"])
def test_cli_rejects_bad_near_threshold(value, capsys):
    assert main(["config", "dump", "--near-threshold", value]) == 2
    assert "--near-threshold" in capsys.readouterr().err


def test_cli_export_uses_config_and_flags_override_it(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text(" ".join([PROSE] * 4), encoding="utf-8")
    config = tmp_path / "pipeline.json"
    Pipeline(chunk_size=10, overlap=0).save_config(config)

    def max_tokens(*flags: str) -> int:
        out = tmp_path / "out.jsonl"
        args = ["export", str(doc), "--config", str(config), "-o", str(out), *flags]
        assert main(args) == 0
        lines = out.read_text().splitlines()
        return max(json.loads(line)["tokens"] for line in lines)

    assert max_tokens() == 10
    assert max_tokens("--chunk-size", "30") == 30


def test_cli_rejects_bad_config(tmp_path, capsys):
    config = tmp_path / "pipeline.json"
    config.write_text('{"chunk_sise": 5}')

    code = main(["check", str(tmp_path), "--config", str(config)])

    assert code == 2
    assert "chunk_sise" in capsys.readouterr().err


def test_cli_check_scores_even_when_config_disables_scoring(tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(PROSE, encoding="utf-8")
    config = tmp_path / "pipeline.json"
    Pipeline(score=False).save_config(config)

    code = main(["check", str(doc), "--config", str(config), "--format", "json"])

    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary["worst_chunks"][0]["score"] is not None


@pytest.mark.parametrize(
    "config, message",
    [
        ({"clean": "false"}, "clean must be a boolean"),
        ({"score": 1}, "score must be a boolean"),
        ({"chunk_size": 100.5}, "chunk_size must be an integer"),
        ({"overlap": True}, "overlap must be an integer"),
        ({"max_workers": "4"}, "max_workers must be an integer"),
    ],
)
def test_from_config_rejects_wrong_primitive_types(config, message):
    with pytest.raises(TypeError, match=message):
        Pipeline.from_config(config)


def test_chunk_size_too_large_for_the_native_core_is_a_value_error():
    with pytest.raises(ValueError, match="chunk_size must be at most"):
        chunk_text("a b", 2**70, 0)
    with pytest.raises(ValueError, match="chunk_size must be at most"):
        Pipeline(chunk_size=2**70).run("a b")


@pytest.mark.parametrize("batch_size", [True, 2.0, "2"])
def test_stream_rejects_non_integer_batch_size(batch_size):
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        next(Pipeline().stream("a b", batch_size=batch_size))


def test_cli_reports_malformed_yaml_config(tmp_path, capsys):
    pytest.importorskip("yaml")
    config = tmp_path / "pipeline.yaml"
    config.write_text("chunk_size: [1, 2\n")

    code = main(["check", str(tmp_path), "--config", str(config)])

    assert code == 2
    assert "invalid YAML" in capsys.readouterr().err
