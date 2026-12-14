"""Main-content extraction for web pages, before preembed cleans and chunks them.

preembed's own cleaner strips tags and removes page chrome it can recognize by tag,
class, id, or role. Arbitrary web pages often carry menus, link lists, and comments
that need layout analysis to tell apart from the article. These optional extractors
keep only the main content; preembed then cleans, chunks, dedupes, and scores it.

Experimental: see docs/API_STABILITY.md.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from pathlib import Path

__all__ = ["HTML_EXTRACTORS", "clean_main_content", "extract_main_content"]

HTML_EXTRACTORS = ("trafilatura", "resiliparse")
# Files whose content an extractor replaces; other suffixes are read as usual.
HTML_SUFFIXES = (".html", ".htm", ".xhtml")


def extract_main_content(html: str, extractor: str = "trafilatura") -> str:
    """Return the main content of a web page as text.

    ``"trafilatura"`` (``pip install "preembed[trafilatura]"``) returns Markdown, so
    headings, lists, tables, and code blocks survive for preembed's structure-aware
    chunker. ``"resiliparse"`` (``pip install "preembed[resiliparse]"``) is about 10x
    faster and returns plain text. If the extractor finds no main content (an index
    page, for example), the whole page is returned so preembed cleans it as usual.
    """
    if not isinstance(html, str):
        raise TypeError("extract_main_content() expects a string.")
    content = _extractor(extractor)(html)
    return content if content and content.strip() else html


def clean_main_content(html: str, extractor: str = "trafilatura") -> str:
    """Extract the main content of a web page and clean it, as
    ``Pipeline(html_extractor=extractor)`` does for HTML files.

    The extracted text is cleaned as text, so a literal ``<script>`` in an article
    stays; if nothing is found, the whole page is cleaned as HTML. Line and paragraph
    breaks are kept, ready for ``chunk_text``.
    """
    from .text import clean_text

    if not isinstance(html, str):
        raise TypeError("clean_main_content() expects a string.")
    content = _extractor(extractor)(html)
    if content and content.strip():
        return clean_text(_as_text(content), preserve_structure=True)
    return clean_text(html, preserve_structure=True)


def _as_text(content: str) -> str:
    # Extracted text is decoded text, not HTML: escape it so the cleaner keeps markup
    # characters as text. Cleaning decodes the references again.
    return escape(content, quote=False)


def _extractor(name: str) -> Callable[[str], str | None]:
    if name == "trafilatura":
        try:
            import trafilatura
        except ImportError as error:
            raise ImportError(
                'html_extractor="trafilatura" requires trafilatura: '
                'pip install "preembed[trafilatura]"'
            ) from error

        def extract(html: str) -> str | None:
            result: str | None = trafilatura.extract(
                html,
                output_format="markdown",
                include_comments=False,
                include_tables=True,
            )
            return result

        return extract
    if name == "resiliparse":
        try:
            from resiliparse.extract.html2text import extract_plain_text
        except ImportError as error:
            raise ImportError(
                'html_extractor="resiliparse" requires resiliparse: '
                'pip install "preembed[resiliparse]"'
            ) from error

        def extract_plain(html: str) -> str | None:
            result: str = extract_plain_text(html, main_content=True)
            return result

        return extract_plain
    raise ValueError(
        f"html_extractor must be one of {', '.join(HTML_EXTRACTORS)}, got {name!r}"
    )


def require_html_extractor(name: str) -> None:
    """Raise ImportError (with the extra to install) if ``name`` is not installed."""
    _extractor(name)


def main_content_reader(
    reader: Callable[[Path], str], extractor: str
) -> Callable[[Path], str]:
    """Wrap a file reader so HTML files yield their main content, escaped for the
    cleaner (which decodes it again). Only valid when the pipeline cleans."""
    extract = _extractor(extractor)

    def read(path: Path) -> str:
        html = reader(path)
        if not isinstance(html, str):
            return html  # the pipeline reports the reader's wrong return type
        content = extract(html)
        # The raw page is cleaned as HTML; extracted text is escaped so it is cleaned
        # as text.
        return _as_text(content) if content and content.strip() else html

    return read
