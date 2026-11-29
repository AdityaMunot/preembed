"""LangChain adapters: a preembed text splitter and a dedupe/score document filter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from ..types import Tokenizer
from ._common import (
    SCORE_KEY,
    WARNINGS_KEY,
    missing_dependency,
    select,
    split,
    validate_filter_config,
    validate_split_config,
)

try:
    from langchain_core.documents import BaseDocumentTransformer, Document
    from langchain_text_splitters import TextSplitter
except ImportError as error:
    raise missing_dependency(
        "langchain-core and langchain-text-splitters", "langchain"
    ) from error

__all__ = ["PreembedDocumentTransformer", "PreembedTextSplitter"]


class PreembedTextSplitter(TextSplitter):
    """LangChain text splitter that cleans and chunks text with preembed."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        *,
        clean: bool = True,
        preserve_headings: bool = True,
        mode: Literal["word", "token"] = "word",
        tokenizer: Tokenizer | None = None,
    ) -> None:
        validate_split_config(chunk_size, chunk_overlap, mode, tokenizer)
        if not isinstance(clean, bool):
            raise TypeError("clean must be a boolean.")
        self._clean = clean
        self._preserve_headings = preserve_headings
        self._mode = mode
        self._tokenizer = tokenizer
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._length,
        )

    def _length(self, text: str) -> int:
        if self._mode == "token" and self._tokenizer is not None:
            return len(list(self._tokenizer(text)))
        return len(text.split())

    def split_text(self, text: str) -> list[str]:
        """Clean (optionally) and chunk ``text`` into preembed chunks."""
        return split(
            text,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            clean=self._clean,
            preserve_headings=self._preserve_headings,
            mode=self._mode,
            tokenizer=self._tokenizer,
        )


class PreembedDocumentTransformer(BaseDocumentTransformer):
    """LangChain document transformer that dedupes and scores documents with preembed."""

    def __init__(
        self,
        *,
        dedupe: bool = True,
        score: bool = True,
        min_score: float | None = None,
        near_duplicate_threshold: float = 0.9,
    ) -> None:
        validate_filter_config(dedupe, score, min_score, near_duplicate_threshold)
        self.dedupe = dedupe
        self.score = score
        self.min_score = min_score
        self.near_duplicate_threshold = near_duplicate_threshold

    def transform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> Sequence[Document]:
        """Drop duplicate documents across the batch and attach preembed scores."""
        docs = list(documents)
        selections = select(
            [doc.page_content for doc in docs],
            dedupe=self.dedupe,
            score=self.score,
            min_score=self.min_score,
            near_duplicate_threshold=self.near_duplicate_threshold,
        )
        output: list[Document] = []
        for selection in selections:
            doc = docs[selection.index]
            metadata = dict(doc.metadata)
            if self.score:
                metadata[SCORE_KEY] = selection.score
                metadata[WARNINGS_KEY] = selection.warnings
            output.append(doc.model_copy(update={"metadata": metadata}))
        return output
