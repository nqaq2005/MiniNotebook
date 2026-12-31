"""Lớp cơ sở, ngoại lệ và registry cho các parser tài liệu."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from mininotebook.schemas import CanonicalDocument


class IngestionError(ValueError):
    """Lỗi chung trong quá trình đọc/parse tài liệu."""


class EmptyDocumentError(IngestionError):
    """Tài liệu không chứa nội dung văn bản hợp lệ."""


class ScannedPdfError(IngestionError):
    """Tệp PDF có dấu hiệu là bản scan (không đủ lớp chữ)."""


class BaseParser(ABC):
    """Interface cơ sở cho mọi parser tài liệu."""

    supported_extensions: tuple[str, ...] = ()

    @abstractmethod
    def parse(self, file_path: Path, original_filename: str | None = None) -> CanonicalDocument:
        """Đọc và chuẩn hóa tài liệu thành CanonicalDocument."""


class ParserRegistry:
    """Đăng ký và điều phối parser theo phần mở rộng tệp."""

    def __init__(self) -> None:
        self._parsers: dict[str, BaseParser] = {}

    def register(self, parser: BaseParser) -> None:
        for ext in parser.supported_extensions:
            normalized_ext = ext.lower()
            if not normalized_ext.startswith("."):
                normalized_ext = f".{normalized_ext}"
            self._parsers[normalized_ext] = parser

    def get_parser(self, filename_or_ext: str) -> BaseParser:
        ext = (
            filename_or_ext.lower()
            if filename_or_ext.startswith(".") and "/" not in filename_or_ext
            else Path(filename_or_ext).suffix.lower()
        )
        parser = self._parsers.get(ext)
        if parser is None:
            supported = ", ".join(sorted(self._parsers.keys())) or "(trống)"
            raise IngestionError(
                f"Định dạng tệp không được hỗ trợ: {ext or '(không có phần mở rộng)'}. "
                f"Hiện chỉ hỗ trợ: {supported}."
            )
        return parser

    def parse(self, file_path: Path, original_filename: str | None = None) -> CanonicalDocument:
        effective_name = original_filename or file_path.name
        parser = self.get_parser(effective_name)
        return parser.parse(file_path, original_filename=effective_name)
