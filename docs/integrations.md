---
description: Use preembed as a text splitter or node parser inside LangChain and LlamaIndex pipelines.
---

# Framework integrations

Adapters for [LangChain](https://python.langchain.com/) and
[LlamaIndex](https://docs.llamaindex.ai/) that clean, chunk, dedupe, and score inside
existing pipelines. They stop before embedding.

```bash
pip install "preembed[langchain]"   # langchain-core + langchain-text-splitters
pip install "preembed[llamaindex]"  # llama-index-core
```

The frameworks are imported only when you import an adapter module.

## LangChain

- `PreembedTextSplitter(chunk_size=512, chunk_overlap=64, *, clean=True, preserve_headings=True, mode="word", tokenizer=None)`:
  a `TextSplitter` that cleans and chunks text. Sizes are words, or tokens with
  `mode="token"` and a `tokenizer`. Chunks keep their source document's metadata.
- `PreembedDocumentTransformer(*, dedupe=True, score=True, min_score=None, near_duplicate_threshold=0.9)`:
  a `BaseDocumentTransformer` that dedupes documents (first occurrence wins), adds
  `preembed_score` and `preembed_warnings` metadata, and drops documents below
  `min_score`. Sync and async.

```python
from langchain_core.documents import Document

from preembed.integrations.langchain import (
    PreembedDocumentTransformer,
    PreembedTextSplitter,
)

docs = [
    Document(
        page_content="<h1>Refunds</h1><p>Refunds are issued within 14 days of a "
        "return being received at our warehouse.</p>",
        metadata={"source": "faq.html"},
    ),
    Document(
        page_content="Refunds are issued within 14 days of a return being received "
        "at our warehouse.",
        metadata={"source": "policy.txt"},
    ),
]

splitter = PreembedTextSplitter(chunk_size=256, chunk_overlap=32)
chunks = splitter.split_documents(docs)

quality = PreembedDocumentTransformer(min_score=0.3)
for doc in quality.transform_documents(chunks):
    print(doc.metadata["source"], doc.metadata["preembed_score"], doc.page_content)
```

The `policy.txt` copy is removed as a near duplicate of the `faq.html` chunk.

LangChain's tokenizer factories switch the splitter to token mode:

```python
splitter = PreembedTextSplitter.from_tiktoken_encoder(  # pip install "preembed[tiktoken]"
    encoding_name="cl100k_base", chunk_size=512, chunk_overlap=64
)
splitter = PreembedTextSplitter.from_huggingface_tokenizer(hf_tokenizer, chunk_size=512)
```

`from_tiktoken_encoder` keeps LangChain's special-token defaults; pass
`disallowed_special=()` to treat text like `<|endoftext|>` as plain text.

## LlamaIndex

- `PreembedNodeParser(chunk_size=512, chunk_overlap=64, clean=True, preserve_headings=True, mode="word", tokenizer=None)`:
  a node parser that cleans and chunks documents into `TextNode`s, keeping metadata
  and source and prev/next relationships.
- `PreembedFilter(dedupe=True, score=True, min_score=None, near_duplicate_threshold=0.9)`:
  a `TransformComponent` that dedupes nodes, adds `preembed_score` and
  `preembed_warnings` metadata (excluded from embedding and LLM text), and drops
  nodes below `min_score`.

Both work as `IngestionPipeline` transformations, sync or async:

```python
from llama_index.core import Document
from llama_index.core.ingestion import IngestionPipeline

from preembed.integrations.llamaindex import PreembedFilter, PreembedNodeParser

docs = [
    Document(
        text="<h1>Refunds</h1><p>Refunds are issued within 14 days of a return "
        "being received at our warehouse.</p>",
        metadata={"source": "faq.html"},
    ),
    Document(
        text="Refunds are issued within 14 days of a return being received at "
        "our warehouse.",
        metadata={"source": "policy.txt"},
    ),
]

pipeline = IngestionPipeline(
    transformations=[
        PreembedNodeParser(chunk_size=256, chunk_overlap=32),
        PreembedFilter(min_score=0.3),
        # add your embedding model here
    ]
)
for node in pipeline.run(documents=docs):
    print(node.metadata["source"], node.metadata["preembed_score"], node.ref_doc_id)
```

Only the `faq.html` node remains.
