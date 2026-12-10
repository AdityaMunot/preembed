"""LlamaIndex adapters: a preembed node parser and a dedupe/score node filter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

from ._common import (
    SCORE_KEY,
    WARNINGS_KEY,
    missing_dependency,
    select,
    split,
    validate_filter_config,
    validate_integer,
    validate_threshold,
    validate_split_config,
)

try:
    from llama_index.core.bridge.pydantic import (
        Field,
        ValidationInfo,
        field_validator,
        model_validator,
    )
    from llama_index.core.node_parser import TextSplitter
    from llama_index.core.schema import BaseNode, MetadataMode, TransformComponent
except ImportError as error:
    raise missing_dependency("llama-index-core", "llamaindex") from error

__all__ = ["PreembedFilter", "PreembedNodeParser"]


class PreembedNodeParser(TextSplitter):
    """LlamaIndex node parser that cleans and chunks documents into TextNodes."""

    chunk_size: int = Field(default=512, description="Max words/tokens per chunk.")
    chunk_overlap: int = Field(default=64, description="Words/tokens of overlap.")
    clean: bool = Field(default=True, description="Clean text before chunking.")
    preserve_headings: bool = Field(
        default=True, description="Start new chunks at Markdown headings."
    )
    mode: Literal["word", "token"] = Field(
        default="word", description="Measure chunk_size in words or tokens."
    )
    tokenizer: Callable[[str], Any] | None = Field(
        default=None, description="Tokenizer callable used when mode='token'."
    )

    @field_validator("chunk_size", "chunk_overlap", mode="before")
    @classmethod
    def _check_integer(cls, value: Any, info: ValidationInfo) -> Any:
        # Before coercion: Pydantic would turn True or 8.0 into a valid int.
        validate_integer(str(info.field_name), value)
        return value

    @model_validator(mode="after")
    def _check_config(self) -> PreembedNodeParser:
        validate_split_config(
            self.chunk_size, self.chunk_overlap, self.mode, self.tokenizer
        )
        return self

    @classmethod
    def class_name(cls) -> str:
        """Return the LlamaIndex serialization name."""
        return "PreembedNodeParser"

    def split_text(self, text: str) -> list[str]:
        """Clean (optionally) and chunk ``text`` into preembed chunks."""
        return split(
            text,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            clean=self.clean,
            preserve_headings=self.preserve_headings,
            mode=self.mode,
            tokenizer=self.tokenizer,
        )


class PreembedFilter(TransformComponent):
    """LlamaIndex transform that dedupes nodes and attaches preembed quality scores."""

    dedupe: bool = Field(default=True, description="Drop duplicate nodes.")
    score: bool = Field(default=True, description="Attach preembed scores.")
    min_score: float | None = Field(
        default=None, description="Drop nodes scoring below this value."
    )
    near_duplicate_threshold: float = Field(
        default=0.9, description="Similarity at which nodes count as duplicates."
    )

    @field_validator("near_duplicate_threshold", mode="before")
    @classmethod
    def _check_threshold(cls, value: Any) -> Any:
        # Before coercion: Pydantic would turn True or "0.5" into a valid float.
        validate_threshold(value)
        return value

    @model_validator(mode="after")
    def _check_config(self) -> PreembedFilter:
        validate_filter_config(
            self.dedupe, self.score, self.min_score, self.near_duplicate_threshold
        )
        return self

    @classmethod
    def class_name(cls) -> str:
        """Return the LlamaIndex serialization name."""
        return "PreembedFilter"

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[BaseNode]:
        """Drop duplicate nodes, attach scores, and filter by ``min_score``."""
        node_list = list(nodes)
        selections = select(
            [node.get_content(metadata_mode=MetadataMode.NONE) for node in node_list],
            dedupe=self.dedupe,
            score=self.score,
            min_score=self.min_score,
            near_duplicate_threshold=self.near_duplicate_threshold,
        )
        kept: list[BaseNode] = []
        for selection in selections:
            node = node_list[selection.index]
            if self.score:
                node.metadata[SCORE_KEY] = selection.score
                node.metadata[WARNINGS_KEY] = selection.warnings
                _exclude_from_prompts(node)
            kept.append(node)
        return kept


def _exclude_from_prompts(node: BaseNode) -> None:
    # Keep preembed bookkeeping out of the text LlamaIndex embeds or sends to LLMs.
    for excluded in (
        node.excluded_embed_metadata_keys,
        node.excluded_llm_metadata_keys,
    ):
        for key in (SCORE_KEY, WARNINGS_KEY):
            if key not in excluded:
                excluded.append(key)
