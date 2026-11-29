# Framework integrations

preembed ships thin adapters for [LangChain](https://python.langchain.com/) and
[LlamaIndex](https://docs.llamaindex.ai/) so you can clean, chunk, dedupe, and score
text inside the pipelines you already have. The adapters stop before embedding: pass
their output to whatever embedder, retriever, or vector store you use.

The frameworks are optional and are only imported when you import the adapter module
(`import preembed` never pulls them in). Install the extra you need:

```bash
pip install "preembed[langchain]"   # langchain-core + langchain-text-splitters
pip install "preembed[llamaindex]"  # llama-index-core
```

Importing an adapter without its framework raises an `ImportError` that includes the
install command above.

## LangChain

`preembed.integrations.langchain` provides:

- `PreembedTextSplitter(chunk_size=512, chunk_overlap=64, *, clean=True, preserve_headings=True, mode="word", tokenizer=None)`:
  a `langchain_text_splitters.TextSplitter`. `split_text` runs
  `clean_text(text, preserve_structure=True)` (unless `clean=False`) and then
  `chunk_text`. `chunk_size`/`chunk_overlap` are measured in words, or in tokens
  when `mode="token"` with a `tokenizer` callable. `split_documents` and
  `create_documents` copy each source document's metadata onto its chunks.
- `PreembedDocumentTransformer(*, dedupe=True, score=True, min_score=None, near_duplicate_threshold=0.9)`:
  a `langchain_core` `BaseDocumentTransformer`. `transform_documents` dedupes
  `page_content` across the whole batch (the first occurrence wins and keeps its
  metadata), adds `preembed_score` and `preembed_warnings` to the metadata, and drops
  documents scoring below `min_score`. Input documents are not modified.
  `atransform_documents` works too.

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

Output (scores may vary between releases):

```text
faq.html 0.642 Refunds

Refunds are issued within 14 days of a return being received at our warehouse.
```

The copy from `policy.txt` is dropped as a near-duplicate of the `faq.html` chunk.

### Token budgets with LangChain's factory methods

LangChain's tokenizer factories work and switch the splitter to token mode, so
`chunk_size`/`chunk_overlap` are counted in that tokenizer's tokens:

```python
splitter = PreembedTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=512, chunk_overlap=64
)
splitter = PreembedTextSplitter.from_huggingface_tokenizer(hf_tokenizer, chunk_size=512)
```

`from_tiktoken_encoder` keeps LangChain's special-token defaults; pass
`disallowed_special=()` to treat text like `<|endoftext|>` as plain text.

## LlamaIndex

`preembed.integrations.llamaindex` provides:

- `PreembedNodeParser(chunk_size=512, chunk_overlap=64, clean=True, preserve_headings=True, mode="word", tokenizer=None)`:
  a `llama_index.core` node parser (a `TextSplitter` subclass). It cleans and chunks
  each document into `TextNode`s that keep the document's metadata, the `SOURCE`
  relationship (`ref_doc_id`), and prev/next relationships.
- `PreembedFilter(dedupe=True, score=True, min_score=None, near_duplicate_threshold=0.9)`:
  a `TransformComponent` that dedupes nodes (first occurrence wins), writes
  `preembed_score` and `preembed_warnings` to node metadata, and drops nodes scoring
  below `min_score`. Those two keys are added to the node's excluded embed/LLM
  metadata keys so they never leak into embedded or prompted text.

Both work as `IngestionPipeline` transformations (sync `run` and async `arun`):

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

Output (scores may vary between releases; the last column is the source document id):

```text
faq.html 0.642 <doc id>
```

`PreembedNodeParser` also works on its own:
`PreembedNodeParser().get_nodes_from_documents(docs)`.
