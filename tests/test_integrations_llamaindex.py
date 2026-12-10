import asyncio
import importlib
import sys

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core import Document  # noqa: E402
from llama_index.core.ingestion import IngestionPipeline  # noqa: E402
from llama_index.core.node_parser import NodeParser  # noqa: E402
from llama_index.core.schema import MetadataMode, NodeRelationship, TextNode  # noqa: E402

from preembed.integrations.llamaindex import (  # noqa: E402
    PreembedFilter,
    PreembedNodeParser,
)

GOOD = (
    "Retrieval augmented generation combines a search index with a language model "
    "so answers can cite relevant passages from a private document collection."
)
OTHER = (
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and "
    "oxygen inside the chloroplasts of green plant cells."
)


def test_missing_llamaindex_raises_helpful_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_index.core.node_parser", None)
    monkeypatch.delitem(sys.modules, "preembed.integrations.llamaindex")

    with pytest.raises(ImportError, match=r'pip install "preembed\[llamaindex\]"'):
        importlib.import_module("preembed.integrations.llamaindex")


def test_node_parser_chunks_documents_and_keeps_source_metadata():
    words = [f"word{i}" for i in range(100)]
    doc = Document(text=" ".join(words), metadata={"source": "a.txt"})

    nodes = PreembedNodeParser(chunk_size=20, chunk_overlap=5).get_nodes_from_documents(
        [doc]
    )

    assert len(nodes) > 1
    assert all(isinstance(node, TextNode) for node in nodes)
    assert all(len(node.get_content().split()) <= 20 for node in nodes)
    assert all(node.metadata["source"] == "a.txt" for node in nodes)
    assert all(node.ref_doc_id == doc.doc_id for node in nodes)
    assert NodeRelationship.NEXT in nodes[0].relationships
    assert nodes[-1].get_content().split()[-1] == "word99"


def test_node_parser_cleans_html_unless_disabled():
    doc = Document(text="<p>Tom &amp; Jerry</p><script>alert(1)</script>")

    cleaned = PreembedNodeParser().get_nodes_from_documents([doc])
    raw = PreembedNodeParser(clean=False).get_nodes_from_documents([doc])

    assert cleaned[0].get_content().split() == ["Tom", "&", "Jerry"]
    assert "<script>" in raw[0].get_content()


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
    ],
)
def test_node_parser_rejects_bad_config(kwargs, error):
    with pytest.raises(error):
        PreembedNodeParser(**kwargs)


def test_filter_dedupes_scores_and_hides_metadata_from_embeddings():
    nodes = [
        TextNode(text=GOOD, metadata={"source": "first"}),
        TextNode(text=OTHER, metadata={"source": "other"}),
        TextNode(text=GOOD, metadata={"source": "copy"}),
    ]

    result = PreembedFilter()(nodes)

    assert [n.metadata["source"] for n in result] == ["first", "other"]
    for node in result:
        assert 0.0 <= node.metadata["preembed_score"] <= 1.0
        assert isinstance(node.metadata["preembed_warnings"], list)
        assert "preembed_score" not in node.get_content(MetadataMode.EMBED)
        assert "preembed_warnings" not in node.get_content(MetadataMode.LLM)


def test_filter_min_score_drops_low_quality_nodes():
    nodes = [TextNode(text=GOOD), TextNode(text="ok")]
    scores = [n.metadata["preembed_score"] for n in PreembedFilter()(nodes)]
    threshold = (scores[0] + scores[1]) / 2
    assert scores[1] < threshold < scores[0]

    result = PreembedFilter(min_score=threshold)(
        [TextNode(text=GOOD), TextNode(text="ok")]
    )

    assert [n.get_content() for n in result] == [GOOD]


def test_filter_toggles_disable_dedupe_and_scoring():
    nodes = [TextNode(text=GOOD), TextNode(text=GOOD)]

    result = PreembedFilter(dedupe=False, score=False)(nodes)

    assert len(result) == 2
    assert all("preembed_score" not in n.metadata for n in result)


@pytest.mark.parametrize(
    "threshold, error",
    [
        (0, ValueError),
        (-0.1, ValueError),
        (float("nan"), ValueError),
        # Pydantic would coerce these to valid floats.
        (True, TypeError),
        ("0.5", TypeError),
    ],
)
def test_filter_rejects_bad_threshold(threshold, error):
    with pytest.raises(error, match="near_duplicate_threshold"):
        PreembedFilter(near_duplicate_threshold=threshold)


def test_filter_rejects_min_score_without_scoring():
    with pytest.raises(ValueError):
        PreembedFilter(score=False, min_score=0.5)


def test_ingestion_pipeline_runs_parser_and_filter():
    docs = [
        Document(text=f"<p>{GOOD}</p>", metadata={"source": "a.html"}),
        Document(text=GOOD, metadata={"source": "b.txt"}),
        Document(text=OTHER, metadata={"source": "c.txt"}),
    ]
    parser = PreembedNodeParser(chunk_size=64, chunk_overlap=8)
    pipeline = IngestionPipeline(transformations=[parser, PreembedFilter()])

    nodes = pipeline.run(documents=docs)

    assert isinstance(parser, NodeParser)
    assert [n.metadata["source"] for n in nodes] == ["a.html", "c.txt"]
    assert nodes[0].ref_doc_id == docs[0].doc_id
    assert all("preembed_score" in n.metadata for n in nodes)


def test_ingestion_pipeline_async_run():
    docs = [Document(text=GOOD), Document(text=GOOD)]
    pipeline = IngestionPipeline(
        transformations=[
            PreembedNodeParser(chunk_size=64, chunk_overlap=8),
            PreembedFilter(),
        ]
    )

    nodes = asyncio.run(pipeline.arun(documents=docs))

    assert len(nodes) == 1
