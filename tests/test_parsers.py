"""Unit test cho MarkdownParser, PdfParser và ParserRegistry."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pymupdf
import pytest

from mininotebook.ingestion import (
    EmptyDocumentError,
    IngestionError,
    MarkdownParser,
    PdfParser,
    ScannedPdfError,
    default_parser_registry,
)
from mininotebook.schemas import CHUNK_MARKER

FIXTURES_DIR = Path(__file__).parent / "fixtures"
DEJAVU_FONT = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")


def _create_pdf(path: Path, pages: list[str], title: str = "") -> Path:
    doc = pymupdf.open()
    if title:
        doc.set_metadata({"title": title})
    for text in pages:
        page = doc.new_page()
        if DEJAVU_FONT.exists():
            page.insert_font(fontname="dv", fontfile=str(DEJAVU_FONT))
            page.insert_textbox(
                pymupdf.Rect(50, 50, 545, 780),
                text,
                fontname="dv",
                fontsize=12,
            )
        else:
            page.insert_textbox(
                pymupdf.Rect(50, 50, 545, 780),
                text,
                fontsize=12,
            )
    doc.save(path)
    doc.close()
    return path


def test_markdown_parser_respects_code_fences_and_normalizes_nfc() -> None:
    parser = MarkdownParser()
    doc = parser.parse(FIXTURES_DIR / "sample_guide.md")

    assert doc.title == "Kiến trúc Hệ thống Hải Đăng"
    assert doc.page_count is None
    assert len(doc.sections) == 3

    heading_paths = [s.heading_path for s in doc.sections]
    assert heading_paths == [
        ["Kiến trúc Hệ thống Hải Đăng"],
        ["Kiến trúc Hệ thống Hải Đăng", "Lưu trữ Dữ liệu"],
        ["Kiến trúc Hệ thống Hải Đăng", "Lưu trữ Dữ liệu", "Bảng thông số dịch vụ"],
    ]

    storage_content = doc.sections[1].content
    assert "# comment trong code bash" in storage_content
    assert "## không phải tiêu đề" in storage_content
    assert "# comment trong code python" in storage_content

    for sec in doc.sections:
        assert unicodedata.is_normalized("NFC", sec.content)
        assert CHUNK_MARKER not in sec.content


def test_markdown_parser_txt_is_single_section() -> None:
    parser = MarkdownParser()
    doc = parser.parse(FIXTURES_DIR / "sample_notes.txt")

    assert doc.title == "sample_notes"
    assert doc.page_count is None
    assert len(doc.sections) == 1
    assert doc.sections[0].heading_path == []
    assert "# Dòng bắt đầu bằng dấu thăng" in doc.sections[0].content


def test_markdown_parser_empty_file_raises(tmp_path: Path) -> None:
    empty = tmp_path / "blank.md"
    empty.write_text("   \n\t\n", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        MarkdownParser().parse(empty)


def test_pdf_parser_extracts_vietnamese_pages_with_page_numbers(tmp_path: Path) -> None:
    page1 = (
        "Chương 1: Tổng quan Dự án Hải Đăng\n\n"
        "Dự án Hải Đăng triển khai hệ thống truy xuất đồ thị tri thức bằng LightRAG "
        "và Gemini API tại trung tâm dữ liệu Đà Nẵng, phục vụ tra cứu tài liệu nội bộ "
        "nhanh chóng và chính xác có trích dẫn."
    )
    page2 = (
        "Chương 2: Quy trình Vận hành\n\n"
        "Mọi thay đổi cấu hình phải được kiểm duyệt bởi kỹ sư trực ca, ghi nhận "
        "trên hệ thống quản lý sự cố và sao lưu định kỳ mỗi đêm nhằm bảo đảm mục tiêu "
        "RPO 15 phút và RTO 60 phút."
    )
    pdf_path = _create_pdf(tmp_path / "huong_dan.pdf", [page1, page2], title="Hướng dẫn Hải Đăng")

    doc = PdfParser().parse(pdf_path)
    assert doc.title == "Hướng dẫn Hải Đăng"
    assert doc.page_count == 2
    assert len(doc.sections) >= 2
    pages_seen = {sec.page_start for sec in doc.sections}
    assert pages_seen == {1, 2}
    for sec in doc.sections:
        assert unicodedata.is_normalized("NFC", sec.content)
        assert CHUNK_MARKER not in sec.content


def test_pdf_parser_rejects_scanned_low_text_pdf(tmp_path: Path) -> None:
    pdf_path = _create_pdf(tmp_path / "scan.pdf", ["Trang 1", "Trang 2"])
    with pytest.raises(ScannedPdfError):
        PdfParser().parse(pdf_path)


def test_parser_registry_dispatch_and_rejection(tmp_path: Path) -> None:
    registry = default_parser_registry()
    assert isinstance(registry.get_parser("REPORT.PDF"), PdfParser)
    assert isinstance(registry.get_parser("notes.MD"), MarkdownParser)
    assert isinstance(registry.get_parser("readme.txt"), MarkdownParser)

    with pytest.raises(IngestionError):
        registry.get_parser("legacy.docx")
    with pytest.raises(IngestionError):
        registry.get_parser("page.html")


def test_pdf_parser_coalesces_tiny_same_page_fragments_without_losing_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Các tiêu đề giả/mảnh vụn ngắn trên cùng trang PDF được gộp gọn để không băm vụn chunk."""
    import pymupdf4llm

    pdf_path = _create_pdf(
        tmp_path / "paper.pdf",
        [
            "Academic body text long enough to pass scanned PDF threshold easily. " * 6,
        ],
        title="Science Paper",
    )

    noisy_markdown = (
        "#### **REPORTS**\n\n"
        "505 28 JULY 2006 VOL 313 SCIENCE\n\n"
        "# **Reducing the Dimensionality of Data with Neural Networks**\n\n"
        "##### **G. E. Hinton and R. R. Salakhutdinov**\n\n"
        "Department of Computer Science, University of Toronto.\n\n"
        "## **1. Pretraining Deep Autoencoders**\n\n"
        + ("High-dimensional data can be converted to low-dimensional codes using RBMs. " * 5)
        + "\n\n###### **W1**\n\n2000 -> 1000 -> 500 -> 30\n\n"
        "###### **Supporting Online Material**\n\n"
        "www.sciencemag.org/cgi/content/full/313/5786/504/DC1\n"
    )
    monkeypatch.setattr(
        pymupdf4llm,
        "to_markdown",
        lambda _doc, page_chunks=True: [{"metadata": {"page_number": 1}, "text": noisy_markdown}],
    )

    parsed = PdfParser().parse(pdf_path)
    assert len(parsed.sections) <= 2
    combined = "\n".join(sec.content for sec in parsed.sections)
    assert "University of Toronto" in combined
    assert "2000 -> 1000 -> 500 -> 30" in combined
    assert "Supporting Online Material" in combined
    assert all(sec.page_start == 1 for sec in parsed.sections)
