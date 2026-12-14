import sys
import types
from pathlib import Path

import pytest
from preembed import Pipeline
from preembed.cli import main
from preembed.web import clean_main_content, extract_main_content

ARTICLE = "Refunds are issued within fourteen days of a return reaching the warehouse."
PAGE = (
    "<html><body><nav>Home About Login</nav><article><h1>Refunds</h1>"
    f"<p>{ARTICLE}</p></article><div class='comments'>Great post!</div></body></html>"
)


@pytest.fixture
def fake_trafilatura(monkeypatch):
    """A trafilatura stand-in returning the article as Markdown, or None on request."""
    module = types.ModuleType("trafilatura")
    calls: list[str] = []

    def extract(html, **options):
        calls.append(html)
        assert options["output_format"] == "markdown"
        if "no-article" in html:
            return None
        if "markup-article" in html:
            return "# HTML tips\n\nPut <script> tags last & keep &amp; literal."
        return f"# Refunds\n\n{ARTICLE}"

    module.extract = extract
    module.calls = calls
    monkeypatch.setitem(sys.modules, "trafilatura", module)
    return module


def _folder(tmp_path: Path) -> Path:
    (tmp_path / "page.html").write_text(PAGE, encoding="utf-8")
    (tmp_path / "notes.md").write_text("# Notes\n\nPlain Markdown stays.", "utf-8")
    return tmp_path


def test_html_extractor_replaces_only_html_files(tmp_path, fake_trafilatura):
    result = Pipeline(html_extractor="trafilatura", dedupe=False).run(
        str(_folder(tmp_path))
    )

    assert sorted(result.chunks) == [
        "# Notes\n\nPlain Markdown stays.",
        f"# Refunds\n\n{ARTICLE}",
    ]
    assert len(fake_trafilatura.calls) == 1


def test_html_extractor_falls_back_to_the_whole_page(tmp_path, fake_trafilatura):
    (tmp_path / "index.html").write_text(
        "<p>no-article: a list of links</p>", encoding="utf-8"
    )

    result = Pipeline(html_extractor="trafilatura").run(str(tmp_path))

    assert result.chunks == ["no-article: a list of links"]


def test_extracted_text_is_cleaned_as_text(tmp_path, fake_trafilatura):
    (tmp_path / "tips.html").write_text("<p>markup-article</p>", encoding="utf-8")
    expected = "# HTML tips\n\nPut <script> tags last & keep &amp; literal."

    result = Pipeline(html_extractor="trafilatura").run(str(tmp_path))

    assert result.chunks == [expected]
    assert clean_main_content("<p>markup-article</p>") == expected
    assert clean_main_content("<p>no-article</p><script>x()</script>") == "no-article"


def test_html_extractor_requires_cleaning():
    with pytest.raises(ValueError, match="requires clean=True"):
        Pipeline(html_extractor="trafilatura", clean=False).to_config()


def test_raw_text_input_is_not_extracted(fake_trafilatura):
    Pipeline(html_extractor="trafilatura").run(PAGE)

    assert fake_trafilatura.calls == []


def test_html_extractor_is_validated_and_saved_in_config():
    with pytest.raises(ValueError, match="html_extractor must be one of"):
        Pipeline(html_extractor="bogus").to_config()

    config = Pipeline(html_extractor="resiliparse").to_config()

    assert config["html_extractor"] == "resiliparse"
    assert Pipeline.from_config(config).html_extractor == "resiliparse"


def test_missing_extractor_names_the_extra(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "trafilatura", None)

    with pytest.raises(ImportError, match=r"preembed\[trafilatura\]"):
        extract_main_content(PAGE)
    assert (
        main(["check", str(_folder(tmp_path)), "--html-extractor", "trafilatura"]) == 2
    )
    assert 'pip install "preembed[trafilatura]"' in capsys.readouterr().err


def test_compare_baseline_reads_raw_html(tmp_path, fake_trafilatura):
    from preembed.compare import compare, load_queries

    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"query": "refunds"}\n', encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()

    compare(
        str(_folder(docs)),
        load_queries(queries),
        Pipeline(html_extractor="trafilatura", score=False),
    )

    # Only the pipeline side extracts; the baseline windows the raw files.
    assert len(fake_trafilatura.calls) == 1


@pytest.mark.parametrize("extractor", ["trafilatura", "resiliparse"])
def test_real_extractors_drop_page_chrome(extractor):
    pytest.importorskip(extractor)
    page = (
        "<html><body><nav><a href='/'>Home</a> <a href='/about'>About</a></nav>"
        "<main><article><h1>Refund policy</h1>"
        + f"<p>{ARTICLE} Store credit is issued for opened items.</p>" * 6
        + "</article></main><footer>Copyright 2024 Example Inc.</footer></body></html>"
    )

    content = extract_main_content(page, extractor)

    assert ARTICLE in content
    assert "Copyright 2024" not in content
