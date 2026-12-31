"""Unit test cho SectionAwareChunker và helper citations."""

from __future__ import annotations

from mininotebook.ingestion import SectionAwareChunker
from mininotebook.rag.citations import (
    build_sources,
    could_still_be_not_found_prefix,
    is_not_found_response,
    parse_contextual_prefix,
    reconcile_citations,
)
from mininotebook.schemas import CanonicalDocument, CanonicalSection, RetrievedChunk


def test_contextual_prefix_for_md_and_pdf() -> None:
    chunker = SectionAwareChunker(max_chars=1000, overlap_chars=150, min_chars=150)

    md_doc = CanonicalDocument(
        title="Tài liệu Aurora",
        source_filename="aurora.md",
        sections=[
            CanonicalSection(
                heading_path=["Kiến trúc", "Lưu trữ"],
                content="Nội dung mô tả cấu trúc lưu trữ chính của hệ thống Aurora.",
            )
        ],
    )
    md_chunks = chunker.chunk(md_doc)
    assert len(md_chunks) == 1
    assert md_chunks[0].text.startswith("[Doc: Tài liệu Aurora | Section: Kiến trúc > Lưu trữ]\n")

    pdf_doc = CanonicalDocument(
        title="Quy chế 2026",
        source_filename="quy_che.pdf",
        page_count=3,
        sections=[
            CanonicalSection(
                heading_path=["Điều 1"],
                content="Quy định trực ca áp dụng cho trung tâm dữ liệu Đà Nẵng.",
                page_start=2,
                page_end=2,
            )
        ],
    )
    pdf_chunks = chunker.chunk(pdf_doc)
    assert len(pdf_chunks) == 1
    assert pdf_chunks[0].text.startswith("[Doc: Quy chế 2026 | Section: Điều 1 | p.2]\n")


def test_oversized_markdown_table_repeats_header() -> None:
    header = "| Mã dịch vụ | Tên thành phần | SLA | Mô tả |"
    sep = "| --- | --- | --- | --- |"
    rows = [
        f"| SVC-{i:02d} | Thành phần số {i:02d} | {100 + i}ms | Mô tả vận hành chuẩn cho dịch vụ {i:02d} |"
        for i in range(1, 36)
    ]
    table = "\n".join([header, sep, *rows])
    doc = CanonicalDocument(
        title="Bảng Dịch Vụ",
        source_filename="services.md",
        sections=[CanonicalSection(heading_path=["Danh mục"], content=table)],
    )

    chunker = SectionAwareChunker(max_chars=600, overlap_chars=100, min_chars=80)
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 3
    for c in chunks:
        assert len(c.text) <= 600
        body = c.text.split("\n", 1)[1]
        assert body.startswith(f"{header}\n{sep}\n")


def test_oversized_code_block_and_unbroken_token_respect_max_chars() -> None:
    long_code = "```python\n" + "\n".join(
        f"value_{i} = 'cau_hinh_he_thong_so_{i:04d}'  # ghi chu cau hinh" for i in range(60)
    ) + "\n```"
    unbroken = "A" * 3500

    doc = CanonicalDocument(
        title="Tài liệu rất dài " * 20,
        source_filename="huge.md",
        sections=[
            CanonicalSection(
                heading_path=["H1 Rất Dài", "H2 Rất Dài", "H3 Rất Dài", "H4 Rất Dài", "H5 Rất Dài"],
                content=f"{long_code}\n\n{unbroken}",
            )
        ],
    )

    chunker = SectionAwareChunker(max_chars=250, overlap_chars=50, min_chars=40)
    chunks = chunker.chunk(doc)

    assert len(chunks) > 20
    for c in chunks:
        assert len(c.text) <= 250


def test_overlap_stays_within_same_section_and_not_across_sections() -> None:
    p1 = "ALPHA_START " + ("đoạn một nội dung kỹ thuật chi tiết về kiến trúc " * 8) + "ALPHA_BRIDGE_END."
    p2 = "ALPHA_SECOND " + ("đoạn hai tiếp tục giải thích cơ chế đồng bộ dữ liệu " * 8) + "ALPHA_TAIL."
    s2 = "BETA_UNIQUE " + ("phần này thuộc một mục hoàn toàn khác không liên quan " * 8)

    doc = CanonicalDocument(
        title="Overlap Test",
        source_filename="overlap.md",
        sections=[
            CanonicalSection(heading_path=["Mục A"], content=f"{p1}\n\n{p2}"),
            CanonicalSection(heading_path=["Mục B"], content=s2),
        ],
    )

    chunker = SectionAwareChunker(max_chars=750, overlap_chars=150, min_chars=100)
    chunks = chunker.chunk(doc)

    sec_a_chunks = [c for c in chunks if c.section_path == "Mục A"]
    sec_b_chunks = [c for c in chunks if c.section_path == "Mục B"]

    assert len(sec_a_chunks) >= 2
    assert len(sec_b_chunks) == 1
    assert "ALPHA_BRIDGE_END." in sec_a_chunks[0].text
    assert "ALPHA_BRIDGE_END." in sec_a_chunks[1].text
    assert "ALPHA_" not in sec_b_chunks[0].text


def test_short_tail_merges_into_previous_chunk_when_fitting() -> None:
    p1 = "Nội dung chính của đoạn một. " * 20
    p2 = "Dòng kết ngắn."
    doc = CanonicalDocument(
        title="Tail Merge",
        source_filename="tail.md",
        sections=[CanonicalSection(heading_path=["Tổng quan"], content=f"{p1}\n\n{p2}")],
    )

    chunker = SectionAwareChunker(max_chars=700, overlap_chars=100, min_chars=150)
    chunks = chunker.chunk(doc)

    assert len(chunks) == 1
    assert "Dòng kết ngắn." in chunks[0].text


def test_citation_prefix_not_found_and_reconciliation_helpers() -> None:
    raw = "[Doc: Quy chế 2026 | Section: Trực ca > Escalation | p.2]\nThời gian RTO là 60 phút."
    parsed = parse_contextual_prefix(raw)
    assert parsed.doc_title == "Quy chế 2026"
    assert parsed.section == "Trực ca > Escalation"
    assert parsed.page == 2
    assert parsed.body == "Thời gian RTO là 60 phút."

    sources = build_sources(
        [
            RetrievedChunk(chunk_id="c1", content=raw, file_path="doc1.pdf"),
            RetrievedChunk(
                chunk_id="c2",
                content="[Doc: Aurora | Section: SLA]\nĐộ trễ tối đa 150ms.",
                file_path="doc2.md",
            ),
        ],
        resolve=lambda fp: {"doc1.pdf": "quy_che_2026.pdf"}.get(fp),
    )
    assert sources[0].filename == "quy_che_2026.pdf"
    assert sources[1].filename == "Aurora"

    assert is_not_found_response("NOT_FOUND")
    assert is_not_found_response("`NOT_FOUND`.")
    assert is_not_found_response('  "NOT_FOUND"\n')
    assert is_not_found_response("NOT_FOUND.\nTài liệu không đề cập đến thông tin này.")
    assert is_not_found_response("NOT_FOUND: Không có dữ liệu.")
    assert not is_not_found_response("Không tìm thấy trong mục này [S1]")
    assert not is_not_found_response("`NOT_FOUND` là mã lỗi HTTP 404 trong hệ thống [S1].")
    assert not is_not_found_response("NOT_FOUND_ERROR xảy ra khi thiếu cấu hình.")

    assert could_still_be_not_found_prefix("  `NOT")
    assert could_still_be_not_found_prefix("`NOT_FOUND`.")
    assert could_still_be_not_found_prefix("NOT_FOUND. Tài liệu không đề cập")
    assert not could_still_be_not_found_prefix("`NOT_FOUND` là mã lỗi [S1]")
    assert not could_still_be_not_found_prefix("NOT_FOUND_ERROR")
    assert not could_still_be_not_found_prefix("Dự án")

    cleaned, cited, updated = reconcile_citations(
        "RTO là 60 phút [S1, S9] và độ trễ 150ms [S2].",
        sources,
    )
    assert "[S9]" not in cleaned
    assert "[S1]" in cleaned and "[S2]" in cleaned
    assert [c.source_id for c in cited] == ["S1", "S2"]
    assert all(s.cited_in_answer for s in updated)
