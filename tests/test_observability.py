import io
import logging
import os
import sys
import time

import pytest
from preembed import Pipeline
from preembed.cli import main


def _corpus(root):
    (root / "a.txt").write_text("one two three", encoding="utf-8")
    (root / "b.txt").write_text("one two three", encoding="utf-8")
    (root / "c.txt").write_text("four five six seven eight", encoding="utf-8")
    return root


def test_run_metrics_for_known_input(tmp_path):
    metrics = Pipeline().run(str(_corpus(tmp_path))).metrics

    for stage in ("load", "clean", "chunk", "dedupe", "score"):
        assert getattr(metrics, f"{stage}_seconds") >= 0.0
    assert metrics.total_seconds > 0.0
    assert metrics.input_documents == 3
    assert metrics.output_chunks == 2
    assert metrics.dedupe_removal_rate == pytest.approx(1 / 3)
    assert (metrics.chunk_chars_min, metrics.chunk_chars_max) == (13, 25)
    assert metrics.chunk_chars_mean == 19.0
    assert (metrics.chunk_chars_p50, metrics.chunk_chars_p95) == (13, 25)


def test_stream_metrics_cover_each_batch(tmp_path):
    batches = list(Pipeline().stream(str(_corpus(tmp_path)), batch_size=2))

    assert sum(b.metrics.input_documents for b in batches) == 3
    assert [b.metrics.output_chunks for b in batches] == [1, 1]
    assert batches[0].metrics.dedupe_removal_rate == 0.5
    assert batches[1].metrics.chunk_chars_max == 25


@pytest.mark.parametrize("streaming", [False, True])
def test_progress_reports_elapsed_and_remaining(tmp_path, streaming):
    events = []

    def progress(stage, current, total, *, elapsed, remaining):
        events.append((stage, elapsed, remaining))

    pipe = Pipeline()
    if streaming:
        list(pipe.stream(str(_corpus(tmp_path)), batch_size=1, progress=progress))
    else:
        pipe.run(str(_corpus(tmp_path)), progress=progress)

    assert all(elapsed >= 0.0 for _, elapsed, _ in events)
    remaining = [r for _, _, r in events if r is not None]
    assert remaining and all(r >= 0.0 for r in remaining)
    # Only the completion event after scoring reports nothing left.
    assert events[-1][0] == "score" and events[-1][2] == 0.0
    assert all(r != 0.0 for _, _, r in events[:-1])


def test_failed_document_time_counts_toward_load(tmp_path):
    def slow_failing_read(path):
        time.sleep(0.02)
        raise PermissionError(13, "Permission denied")

    pipeline = Pipeline(on_error="skip", readers={".txt": slow_failing_read})
    result = pipeline.run(str(_corpus(tmp_path)))
    assert result.metrics.load_seconds >= 0.06


def test_stream_reports_trailing_empty_batches_in_metrics(tmp_path):
    (tmp_path / "a.txt").write_text("one two three", encoding="utf-8")
    (tmp_path / "b.txt").write_text("", encoding="utf-8")

    batches = list(Pipeline().stream(str(tmp_path), batch_size=1))

    assert sum(b.metrics.input_documents for b in batches) == 2
    assert batches[-1].chunks == [] and batches[-1].metrics.input_documents == 1


def test_stream_logs_each_batch_and_one_summary(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="preembed")
    list(Pipeline().stream(str(_corpus(tmp_path)), batch_size=1))

    events = [getattr(r, "event", None) for r in caplog.records]
    assert events.count("batch_finished") == 3
    [summary] = [
        r for r in caplog.records if getattr(r, "event", "") == "pipeline_finished"
    ]
    assert (summary.input_documents, summary.output_chunks) == (3, 2)
    assert summary.dedupe_removal_rate == pytest.approx(1 / 3)


def test_markdown_report_includes_metrics(tmp_path):
    report = tmp_path / "out" / "report.md"
    Pipeline().run(str(_corpus(tmp_path))).save_report(str(report))
    text = report.read_text(encoding="utf-8")
    assert "## Metrics" in text
    assert "- Input documents: 3" in text
    assert "min 13, p50 13, p95 25, max 25" in text


def test_three_argument_progress_callback_still_works(tmp_path):
    events = []
    Pipeline().run(str(_corpus(tmp_path)), progress=lambda *a: events.append(a))
    assert events[0] == ("clean", 1, 3)


def test_duplicate_removal_is_logged_with_fields(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger="preembed")
    Pipeline().run(str(_corpus(tmp_path)))

    [record] = [
        r for r in caplog.records if getattr(r, "event", "") == "duplicate_removed"
    ]
    assert record.name == "preembed"
    assert (record.kind, record.document, record.chunk_index) == ("exact", "b.txt", 0)
    assert (record.kept_document, record.kept_chunk_index) == ("a.txt", 0)


def test_superseded_and_failed_documents_are_logged(tmp_path, caplog):
    def read(path):
        raise PermissionError(13, "Permission denied")

    caplog.set_level(logging.INFO, logger="preembed")
    Pipeline(group=lambda doc: "same", on_error="skip", readers={".txt": read}).run(
        str(_corpus(tmp_path))
    )

    fields = [
        (r.event, r.document, getattr(r, "kept_document", None))
        for r in caplog.records
        if r.event in ("document_superseded", "document_error")
    ]
    assert ("document_superseded", "b.txt", "a.txt") in fields
    assert ("document_error", "a.txt", None) in fields


def test_cli_verbose_prints_log_lines(tmp_path, capsys):
    corpus = str(_corpus(tmp_path))

    main(["check", corpus])
    assert "preembed: INFO" not in capsys.readouterr().err

    main(["check", corpus, "-vv"])
    err = capsys.readouterr().err
    assert "preembed: INFO: processed 3 documents into 2 chunks" in err
    assert "preembed: DEBUG: removed exact duplicate b.txt#0 (kept a.txt#0" in err
    assert not logging.getLogger("preembed").handlers[1:]


def test_tqdm_progress_draws_bar(tmp_path):
    pytest.importorskip("tqdm")
    from preembed.progress import tqdm_progress

    out = io.StringIO()
    with tqdm_progress(file=out) as bar:
        Pipeline().run(str(_corpus(tmp_path)), progress=bar)
    assert "score" in out.getvalue() and "3/3" in out.getvalue()


def test_tqdm_progress_without_tqdm_raises(monkeypatch):
    from preembed.progress import tqdm_progress

    monkeypatch.setitem(sys.modules, "tqdm", None)
    with pytest.raises(ImportError, match="pip install tqdm"):
        tqdm_progress()


def test_legacy_callback_with_eta_like_names_stays_legacy(tmp_path):
    events = []

    def progress(stage, elapsed, remaining):
        events.append((stage, elapsed, remaining))

    Pipeline().run(str(_corpus(tmp_path)), progress=progress)
    assert events[0] == ("clean", 1, 3)


def test_progress_callback_types_accept_both_forms():
    mypy_api = pytest.importorskip("mypy.api")
    program = """
from preembed import Pipeline

def legacy(stage: str, current: int, total: int) -> None: ...

def with_eta(
    stage: str, current: int, total: int, *, elapsed: float, remaining: float | None
) -> None: ...

Pipeline().run("text", progress=legacy)
Pipeline().run("text", progress=with_eta)
"""
    stdout, _, status = mypy_api.run(
        ["--strict", "--cache-dir", os.devnull, "-c", program]
    )
    assert status == 0, stdout


def test_html_report_includes_metrics(tmp_path):
    report = tmp_path / "out" / "report.html"
    Pipeline().run(str(_corpus(tmp_path))).save_report(str(report))
    text = report.read_text(encoding="utf-8")
    assert "<tr><th>Input documents</th><td>3</td></tr>" in text
    assert "min 13, p50 13, p95 25, max 25" in text


class _FakeBar:
    """Records what TqdmProgress does to a tqdm bar, without needing tqdm."""

    created: list["_FakeBar"] = []

    def __init__(self, total, **options):
        self.total, self.n, self.options = total, 0, options
        self.descriptions: list[str] = []
        self.postfixes: list[str] = []
        self.refreshes = self.closes = 0
        _FakeBar.created.append(self)

    def set_description_str(self, text, refresh=True):
        self.descriptions.append(text)

    def set_postfix_str(self, text, refresh=True):
        self.postfixes.append(text)

    def refresh(self):
        self.refreshes += 1

    def close(self):
        self.closes += 1


def test_tqdm_progress_drives_one_bar_per_run_and_closes_it(tmp_path):
    from preembed.progress import TqdmProgress

    _FakeBar.created = []
    with TqdmProgress(_FakeBar, {"leave": False}) as progress:
        Pipeline().run(str(_corpus(tmp_path)), progress=progress)
        progress.close()

    [bar] = _FakeBar.created
    assert bar.options == {"leave": False}
    assert (bar.n, bar.total) == (3, 3)
    assert {"clean", "dedupe", "score"} <= set(bar.descriptions)
    assert bar.postfixes and all(p.startswith("eta ") for p in bar.postfixes)
    assert bar.refreshes == len(bar.descriptions)
    assert bar.closes == 1

    progress("clean", 1, 2)
    assert len(_FakeBar.created) == 2


@pytest.mark.parametrize("streaming", [False, True])
def test_wall_seconds_includes_time_outside_stages(tmp_path, caplog, streaming):
    caplog.set_level(logging.INFO, logger="preembed")
    calls = []

    def slow_progress(*args):
        calls.append(args)
        time.sleep(0.02)

    pipe = Pipeline()
    source = str(_corpus(tmp_path))
    if streaming:
        batches = list(pipe.stream(source, batch_size=1, progress=slow_progress))
        wall = sum(b.metrics.wall_seconds for b in batches)
    else:
        wall = pipe.run(source, progress=slow_progress).metrics.wall_seconds

    assert wall >= 0.02 * len(calls)
    [summary] = [
        r for r in caplog.records if getattr(r, "event", "") == "pipeline_finished"
    ]
    assert summary.wall_seconds >= 0.02 * len(calls)
    assert summary.getMessage().endswith(f"in {summary.wall_seconds:.2f}s")


def test_stream_completion_callback_counts_in_last_batch(tmp_path):
    def slow_finish(stage, current, total, *, elapsed, remaining):
        if remaining == 0.0:
            time.sleep(0.05)

    batches = list(
        Pipeline().stream(str(_corpus(tmp_path)), batch_size=1, progress=slow_finish)
    )

    assert batches[-1].chunks
    assert batches[-1].metrics.wall_seconds >= 0.05


def test_stream_wall_seconds_include_building_the_batch_stats(tmp_path, monkeypatch):
    import preembed.pipeline as pipeline_module

    average_words = pipeline_module._average_words

    def slow_average_words(*args):
        time.sleep(0.05)
        return average_words(*args)

    monkeypatch.setattr(pipeline_module, "_average_words", slow_average_words)
    [batch] = Pipeline().stream(str(_corpus(tmp_path)))

    assert batch.metrics.wall_seconds >= 0.05
