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
        ({"chunk_size": True}, TypeError),
        ({"chunk_size": 8.0}, TypeError),
        ({"chunk_overlap": False}, TypeError),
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


def test_from_tiktoken_encoder_budgets_chunks_in_tokens():
    tiktoken = pytest.importorskip("tiktoken")
    encoding = tiktoken.get_encoding("cl100k_base")
    text = "Administrators rotate recovery tokens after confirming identity. " * 40

    splitter = PreembedTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=32, chunk_overlap=4
    )
    chunks = splitter.split_text(text)

    assert isinstance(splitter, PreembedTextSplitter)
    assert len(chunks) > 1
    assert all(len(encoding.encode(chunk)) <= 32 for chunk in chunks)


def test_from_tiktoken_encoder_can_allow_special_token_text():
    pytest.importorskip("tiktoken")
    splitter = PreembedTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=32,
        chunk_overlap=4,
        disallowed_special=(),
    )

    assert splitter.split_text("Training ends with <|endoftext|> here.")


def test_from_huggingface_tokenizer_uses_tokenize():
    class FakeHuggingFaceTokenizer:
        def tokenize(self, text: str) -> list[str]:
            return list(text)

    splitter = PreembedTextSplitter.from_huggingface_tokenizer(
        FakeHuggingFaceTokenizer(), chunk_size=20, chunk_overlap=0
    )
    chunks = splitter.split_text("alpha beta gamma delta epsilon zeta eta theta")

    assert len(chunks) > 1
    assert all(len(chunk) <= 20 for chunk in chunks)


def test_from_huggingface_tokenizer_rejects_objects_without_tokenize():
    with pytest.raises(TypeError, match="tokenize"):
        PreembedTextSplitter.from_huggingface_tokenizer(object())


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"dedupe": "yes"}, TypeError, "dedupe must be a boolean"),
        ({"score": 1}, TypeError, "score must be a boolean"),
        ({"min_score": True}, TypeError, "min_score must be a number"),
        ({"min_score": "0.5"}, TypeError, "min_score must be a number"),
        ({"min_score": 1.5}, ValueError, "min_score must be between 0 and 1"),
        ({"near_duplicate_threshold": -0.1}, ValueError, "near_duplicate_threshold"),
        ({"near_duplicate_threshold": 0}, ValueError, "near_duplicate_threshold"),
        (
            {"near_duplicate_threshold": float("nan")},
            ValueError,
            "near_duplicate_threshold",
        ),
        ({"near_duplicate_threshold": True}, TypeError, "near_duplicate_threshold"),
        ({"near_duplicate_threshold": "0.5"}, TypeError, "near_duplicate_threshold"),
    ],
)
def test_transformer_rejects_bad_config(kwargs, error, message):
    with pytest.raises(error, match=message):
        PreembedDocumentTransformer(**kwargs)


def test_splitter_rejects_negative_overlap():
    with pytest.raises(ValueError, match="chunk_overlap must be greater than"):
        PreembedTextSplitter(chunk_size=10, chunk_overlap=-1)
