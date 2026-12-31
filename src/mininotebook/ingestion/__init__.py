"""Gói ingestion: đọc tài liệu (.pdf, .md, .txt) và cắt chunk theo mục."""

from mininotebook.ingestion.base import (
    BaseParser,
    EmptyDocumentError,
    IngestionError,
    ParserRegistry,
    ScannedPdfError,
)
from mininotebook.ingestion.chunker import SectionAwareChunker
from mininotebook.ingestion.markdown_parser import MarkdownParser
from mininotebook.ingestion.pdf_parser import PdfParser


def default_parser_registry() -> ParserRegistry:
    """Tạo ParserRegistry mặc định với PDF và Markdown/TXT."""
    registry = ParserRegistry()
    registry.register(MarkdownParser())
    registry.register(PdfParser())
    return registry


__all__ = [
    "BaseParser",
    "EmptyDocumentError",
    "IngestionError",
    "MarkdownParser",
    "ParserRegistry",
    "PdfParser",
    "ScannedPdfError",
    "SectionAwareChunker",
    "default_parser_registry",
]
