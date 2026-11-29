import asyncio
import importlib
import subprocess
import sys

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_text_splitters")

from langchain_core.documents import Document  # noqa: E402
from langchain_text_splitters import TextSplitter  # noqa: E402

from preembed.integrations.langchain import (  # noqa: E402
    PreembedDocumentTransformer,
    PreembedTextSplitter,
)

GOOD = (
    "Retrieval augmented generation combines a search index with a language model "
    "so answers can cite relevant passages from a private document collection."
)
OTHER = (
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and "
    "oxygen inside the chloroplasts of green plant cells."
)


def test_importing_preembed_does_not_import_frameworks():
    code = (
        "import sys, preembed, preembed.integrations; "
        "print(any(m.split('.')[0] in {'langchain_core', 'langchain_text_splitters', "
        "'llama_index'} for m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


def test_missing_langchain_raises_helpful_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_text_splitters", None)
    monkeypatch.delitem(sys.modules, "preembed.integrations.langchain")

    with pytest.raises(ImportError, match=r'pip install "preembed\[langchain\]"'):
        importlib.import_module("preembed.integrations.langchain")


def test_splitter_is_a_langchain_text_splitter_with_word_limits():
    splitter = PreembedTextSplitter(chunk_size=20, chunk_overlap=5)
    words = [f"word{i}" for i in range(100)]

    chunks = splitter.split_text(" ".join(words))

    assert isinstance(splitter, TextSplitter)
    assert len(chunks) > 1
    assert all(len(chunk.split()) <= 20 for chunk in chunks)
    assert chunks[0].split()[0] == "word0"
    assert chunks[-1].split()[-1] == "word99"


def test_splitter_cleans_html_by_default_and_can_skip_cleaning():
    raw = "<p>Tom &amp; Jerry</p><script>alert(1)</script>"

    cleaned = PreembedTextSplitter().split_text(raw)
    uncleaned = PreembedTextSplitter(clean=False).split_text(raw)

    assert " ".join(cleaned).split() == ["Tom", "&", "Jerry"]
    assert "<script>alert(1)</script>" in " ".join(uncleaned)


def test_splitter_returns_no_chunks_for_blank_text():
    assert PreembedTextSplitter().split_text("<p>  </p>") == []


def test_split_documents_preserves_metadata():
    splitter = PreembedTextSplitter(chunk_size=10, chunk_overlap=2)
    docs = [
        Document(page_content=" ".join(["alpha"] * 30), metadata={"source": "a"}),
        Document(page_content=GOOD, metadata={"source": "b"}),
    ]

    chunks = splitter.split_documents(docs)

    assert {d.metadata["source"] for d in chunks} == {"a", "b"}
    assert all(len(d.page_content.split()) <= 10 for d in chunks)


def test_splitter_token_mode_uses_tokenizer():
    def char_tokenizer(text: str) -> list[str]:
        return list(text.replace(" ", ""))

    splitter = PreembedTextSplitter(
        chunk_size=12, chunk_overlap=0, mode="token", tokenizer=char_tokenizer
    )

    chunks = splitter.split_text("abcd efgh ijkl mnop qrst")

    assert len(chunks) > 1
    assert all(len(char_tokenizer(chunk)) <= 12 for chunk in chunks)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"chunk_size": 0}, ValueError),
        ({"chunk_size": 10, "chunk_overlap": 10}, ValueError),
        ({"mode": "chars"}, ValueError),
        ({"mode": "token"}, TypeError),
        ({"clean": "yes"}, TypeError),
    ],
)
def test_splitter_rejects_bad_config(kwargs, error):
    with pytest.raises(error):
        PreembedTextSplitter(**kwargs)


def test_transformer_dedupes_across_documents_and_keeps_first_metadata():
    docs = [
        Document(page_content=GOOD, metadata={"source": "first"}, id="1"),
        Document(page_content=OTHER, metadata={"source": "other"}),
        Document(page_content=GOOD, metadata={"source": "copy"}),
    ]

    result = PreembedDocumentTransformer().transform_documents(docs)

    assert [d.metadata["source"] for d in result] == ["first", "other"]
    assert result[0].id == "1"
    assert "preembed_score" not in docs[0].metadata


def test_transformer_attaches_scores_and_warnings():
    docs = [Document(page_content=GOOD), Document(page_content="ok")]

    result = PreembedDocumentTransformer().transform_documents(docs)

    assert all(0.0 <= d.metadata["preembed_score"] <= 1.0 for d in result)
    assert all(isinstance(d.metadata["preembed_warnings"], list) for d in result)
    assert "too_short" in result[1].metadata["preembed_warnings"]


def test_transformer_min_score_drops_low_quality_documents():
    docs = [Document(page_content=GOOD), Document(page_content="ok")]
    scores = [
        d.metadata["preembed_score"]
        for d in PreembedDocumentTransformer().transform_documents(docs)
    ]
    threshold = (scores[0] + scores[1]) / 2
    assert scores[1] < threshold < scores[0]

    result = PreembedDocumentTransformer(min_score=threshold).transform_documents(docs)

    assert [d.page_content for d in result] == [GOOD]


def test_transformer_toggles_disable_dedupe_and_scoring():
    docs = [Document(page_content=GOOD), Document(page_content=GOOD)]

    result = PreembedDocumentTransformer(dedupe=False, score=False).transform_documents(
        docs
    )

    assert len(result) == 2
    assert all("preembed_score" not in d.metadata for d in result)


def test_transformer_rejects_min_score_without_scoring():
    with pytest.raises(ValueError):
        PreembedDocumentTransformer(score=False, min_score=0.5)


def test_transformer_async_matches_sync():
    docs = [Document(page_content=GOOD), Document(page_content=GOOD)]

    result = asyncio.run(PreembedDocumentTransformer().atransform_documents(docs))

    assert len(result) == 1
    assert "preembed_score" in result[0].metadata


def test_splitter_and_transformer_chain():
    docs = [
        Document(page_content=f"<p>{GOOD}</p>", metadata={"source": "a.html"}),
        Document(page_content=GOOD, metadata={"source": "b.txt"}),
    ]

    chunks = PreembedTextSplitter(chunk_size=64, chunk_overlap=8).split_documents(docs)
    result = PreembedDocumentTransformer().transform_documents(chunks)

    assert [d.metadata["source"] for d in result] == ["a.html"]
