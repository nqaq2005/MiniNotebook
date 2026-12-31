"""Parser cho tệp PDF có lớp chữ sử dụng PyMuPDF4LLM."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pymupdf4llm

from mininotebook.ingestion.base import (
    BaseParser,
    EmptyDocumentError,
    IngestionError,
    ScannedPdfError,
)
from mininotebook.ingestion.markdown_parser import split_markdown_sections
from mininotebook.schemas import CanonicalDocument, CanonicalSection, normalize_text

MIN_AVG_CHARS_PER_PAGE = 50
MIN_PDF_SECTION_CHARS = 180


def _format_fragment_with_heading(
    fragment_hp: list[str],
    target_hp: list[str],
    body: str,
) -> str:
    if fragment_hp:
        leaf = fragment_hp[-1]
        if leaf and leaf not in target_hp:
            return f"{leaf}\n{body}"
    return body


def _coalesce_page_sections(
    page_sections: list[tuple[list[str], str]],
    min_chars: int = MIN_PDF_SECTION_CHARS,
) -> list[tuple[list[str], str]]:
    """Gộp các mảnh tiêu đề giả/chú thích ngắn trên cùng một trang PDF để tránh băm vụn chunk."""
    if len(page_sections) <= 1:
        return page_sections

    coalesced: list[tuple[list[str], str]] = []
    pending: list[tuple[list[str], str]] = []

    for heading_path, body in page_sections:
        if len(body) < min_chars:
            pending.append((heading_path, body))
            continue

        if pending:
            prefix_parts = [
                _format_fragment_with_heading(p_hp, heading_path, p_body)
                for p_hp, p_body in pending
            ]
            pending.clear()
            merged_body = "\n\n".join([*prefix_parts, body])
            coalesced.append((heading_path, merged_body))
        else:
            coalesced.append((heading_path, body))

    if pending:
        if coalesced:
            last_hp, last_body = coalesced[-1]
            suffix_parts = [
                _format_fragment_with_heading(p_hp, last_hp, p_body)
                for p_hp, p_body in pending
            ]
            coalesced[-1] = (last_hp, "\n\n".join([last_body, *suffix_parts]))
        else:
            anchor_hp = next((hp for hp, _ in pending if hp), [])
            merged_all = "\n\n".join(
                _format_fragment_with_heading(p_hp, anchor_hp, p_body)
                for p_hp, p_body in pending
            )
            coalesced.append((anchor_hp, merged_all))

    return coalesced


class PdfParser(BaseParser):
    """Parser cho tài liệu .pdf (từ chối PDF scan ít hơn 50 ký tự/trang)."""

    supported_extensions = (".pdf",)

    def parse(self, file_path: Path, original_filename: str | None = None) -> CanonicalDocument:
        effective_name = original_filename or file_path.name

        try:
            doc = pymupdf.open(file_path)
        except Exception as exc:
            raise IngestionError(f"Không thể mở tệp PDF {effective_name}: {exc}") from exc

        try:
            page_count = len(doc)
            if page_count == 0:
                raise ScannedPdfError("Tệp PDF không có trang nào.")

            raw_non_ws = ["".join(page.get_text("text").split()) for page in doc]
            avg_chars = sum(len(s) for s in raw_non_ws) / page_count
            if avg_chars < MIN_AVG_CHARS_PER_PAGE:
                raise ScannedPdfError(
                    f"PDF có dấu hiệu là bản scan (trung bình {avg_chars:.1f} ký tự/trang < "
                    f"{MIN_AVG_CHARS_PER_PAGE}). Chưa hỗ trợ OCR."
                )

            page_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
            pdf_title = normalize_text(str((doc.metadata or {}).get("title") or "")).strip()
        finally:
            doc.close()

        heading_stack: list[tuple[int, str]] = []
        first_h1: str | None = None
        sections: list[CanonicalSection] = []

        for idx, item in enumerate(page_chunks):
            metadata = item.get("metadata") or {}
            page_num = int(metadata.get("page_number") or (idx + 1))
            page_text = normalize_text(str(item.get("text") or ""))
            if not page_text.strip():
                continue

            heading_stack, page_h1, page_sections = split_markdown_sections(
                page_text,
                initial_stack=heading_stack,
            )
            if first_h1 is None and page_h1:
                first_h1 = page_h1

            for heading_path, body in _coalesce_page_sections(page_sections):
                sections.append(
                    CanonicalSection(
                        heading_path=heading_path,
                        content=body,
                        page_start=page_num,
                        page_end=page_num,
                    )
                )

        if not sections:
            raise EmptyDocumentError(
                f"Tệp PDF {effective_name} không trích xuất được nội dung văn bản."
            )

        fallback_title = normalize_text(Path(effective_name).stem).strip() or "Untitled"
        doc_title = pdf_title or first_h1 or fallback_title

        return CanonicalDocument(
            title=doc_title,
            source_filename=effective_name,
            page_count=page_count,
            sections=sections,
        )
