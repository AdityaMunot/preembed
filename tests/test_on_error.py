import pytest
from preembed import DocumentError, Pipeline, PreembedError, __all__
from preembed import pipeline as pipeline_module
from preembed.cli import main
from preembed.readers import DEFAULT_READERS

TEXT = "Vector databases store embeddings for semantic search. " * 5


def _folder(root, names=("a.md", "b.md", "c.md")):
    for i, name in enumerate(names):
        (root / name).write_text(f"Document {i}. {TEXT}", encoding="utf-8")
    return root


@pytest.fixture
def broken_b(monkeypatch):
    real = DEFAULT_READERS[".md"]

    def read(path):
        if path.name == "b.md":
            raise PermissionError(13, "Permission denied")
        return real(path)

    monkeypatch.setitem(DEFAULT_READERS, ".md", read)


def test_document_error_is_exported():
    assert "DocumentError" in __all__


def test_invalid_on_error_is_rejected():
    with pytest.raises(ValueError, match="on_error"):
        Pipeline(on_error="ignore").run("text")


def test_raise_is_default(tmp_path, broken_b):
    with pytest.raises(PermissionError):
        Pipeline().run(str(_folder(tmp_path)))


def test_skip_continues_with_warning(tmp_path, broken_b):
    result = Pipeline(on_error="skip").run(str(_folder(tmp_path)))
    sources = {m.source_document for m in result.chunk_metadata}
    assert sources == {"a.md", "c.md"}
    assert result.stats.total_documents == 2
    assert result.errors == []
    assert any(
        w.startswith("skipped_failed_documents: 1 (b.md: PermissionError)")
        for w in result.warnings
    )


def test_collect_records_errors(tmp_path, broken_b):
    result = Pipeline(on_error="collect").run(str(_folder(tmp_path)))
    assert result.errors == [
        DocumentError("b.md", "PermissionError", "[Errno 13] Permission denied")
    ]


def test_native_error_is_skipped(tmp_path, monkeypatch):
    real = pipeline_module.chunk_spans

    def chunk_spans(text, **kwargs):
        if "Document 1" in text:
            raise PreembedError("boom")
        return real(text, **kwargs)

    monkeypatch.setattr(pipeline_module, "chunk_spans", chunk_spans)
    folder = str(_folder(tmp_path))
    with pytest.raises(PreembedError):
        Pipeline().run(folder)
    result = Pipeline(on_error="collect").run(folder)
    assert [(e.name, e.error_type) for e in result.errors] == [
        ("b.md", "PreembedError")
    ]


def test_stream_reports_errors_on_their_batch(tmp_path, broken_b):
    folder = str(_folder(tmp_path))
    batches = list(
        Pipeline(on_error="collect", dedupe=False).stream(folder, batch_size=1)
    )
    assert [len(b.errors) for b in batches] == [0, 1]
    assert [b.stats.total_documents for b in batches] == [1, 1]
    assert "skipped_failed_documents" in batches[1].warnings[0]
    with pytest.raises(PermissionError):
        list(Pipeline().stream(folder, batch_size=1))


def test_stream_carries_failures_from_empty_batch(tmp_path, broken_b):
    folder = str(_folder(tmp_path, ("b.md",)))
    batches = list(Pipeline(on_error="collect").stream(folder))
    assert len(batches) == 1
    assert [e.name for e in batches[0].errors] == ["b.md"]
    assert batches[0].stats.total_documents == 0


def test_cli_on_error_skip(tmp_path, broken_b, capsys):
    folder = str(_folder(tmp_path))
    out = tmp_path.parent / "out.jsonl"
    assert main(["export", folder, "-o", str(out), "--on-error", "skip"]) == 0
    assert "skipped b.md: PermissionError" in capsys.readouterr().err
    assert main(["check", folder, "--on-error", "skip"]) in (0, 1)
    assert "skipped_failed_documents" in capsys.readouterr().out
    assert main(["export", folder, "-o", str(out)]) == 2


def test_cli_on_error_skip_is_dumped_as_skip(capsys):
    assert main(["config", "dump", "--on-error", "skip"]) == 0
    assert '"on_error": "skip"' in capsys.readouterr().out


def test_cli_reports_failures_when_config_file_says_skip(tmp_path, broken_b, capsys):
    (tmp_path / "docs").mkdir()
    folder = _folder(tmp_path / "docs")
    config = tmp_path / "config.json"
    Pipeline(on_error="skip").save_config(config)
    out = tmp_path / "out.jsonl"
    assert main(["export", str(folder), "-o", str(out), "--config", str(config)]) == 0
    assert "skipped b.md: PermissionError" in capsys.readouterr().err
