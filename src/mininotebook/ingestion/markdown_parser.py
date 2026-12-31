"""Parser cho tệp Markdown (.md) và văn bản thuần (.txt)."""

from __future__ import annotations

import re
from pathlib import Path

from mininotebook.ingestion.base import BaseParser, EmptyDocumentError, IngestionError
from mininotebook.schemas import CanonicalDocument, CanonicalSection, normalize_text

FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
INLINE_EMPHASIS_WRAP_RE = re.compile(r"^(\*{1,3}|_{1,3})(.+?)\1$")


def _clean_heading_title(raw_title: str) -> str:
    """Làm sạch tiêu đề Markdown: bỏ dấu nhấn bao quanh và gộp khoảng trắng."""
    title = raw_title.strip()
    while True:
        match = INLINE_EMPHASIS_WRAP_RE.match(title)
        if not match:
            break
        title = match.group(2).strip()
    # Bỏ ** hoặc __ còn sót do trích xuất PDF theo từng cụm chữ (vd: "**V** ậ **n**").
    title = re.sub(r"\*{2,}|_{2,}", "", title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    stripped = stripped.rstrip()
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def split_markdown_sections(
    text: str,
    initial_stack: list[tuple[int, str]] | None = None,
) -> tuple[list[tuple[int, str]], str | None, list[tuple[list[str], str]]]:
    """Tách văn bản Markdown thành các mục theo heading, tôn trọng code fence.

    Trả về:
        - stack tiêu đề cập nhật sau khi quét xong `text`
        - tiêu đề H1 đầu tiên gặp trong đoạn (hoặc None)
        - danh sách (heading_path, body_content)
    """
    stack: list[tuple[int, str]] = list(initial_stack or [])
    sections: list[tuple[list[str], str]] = []
    buffer: list[str] = []
    first_h1: str | None = None
    seen_headings: list[str] = []

    fence_char: str | None = None
    fence_len = 0

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if body:
            sections.append(([h for _, h in stack], body))

    for line in text.split("\n"):
        if fence_char is not None:
            buffer.append(line)
            if _is_closing_fence(line, fence_char, fence_len):
                fence_char = None
                fence_len = 0
            continue

        fence_match = FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            buffer.append(line)
            continue

        heading_match = ATX_HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = _clean_heading_title(heading_match.group(2))
            if title:
                flush()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                seen_headings.append(title)
                if level == 1 and first_h1 is None:
                    first_h1 = title
                continue

        buffer.append(line)

    flush()

    if not sections and seen_headings:
        # Tài liệu chỉ có dòng tiêu đề, không có thân bài.
        sections.append(([h for _, h in stack], "\n".join(seen_headings)))

    return stack, first_h1, sections


class MarkdownParser(BaseParser):
    """Parser cho tài liệu .md và .txt."""

    supported_extensions = (".md", ".txt")

    def parse(self, file_path: Path, original_filename: str | None = None) -> CanonicalDocument:
        try:
            raw = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise IngestionError(
                f"Không thể đọc tệp {original_filename or file_path.name} theo mã hóa UTF-8."
            ) from exc
        except OSError as exc:
            raise IngestionError(
                f"Không thể mở tệp {original_filename or file_path.name}: {exc}"
            ) from exc

        cleaned = normalize_text(raw)
        if not cleaned.strip():
            raise EmptyDocumentError(
                f"Tệp {original_filename or file_path.name} rỗng hoặc chỉ chứa khoảng trắng."
            )

        effective_name = original_filename or file_path.name
        ext = Path(effective_name).suffix.lower()
        fallback_title = normalize_text(Path(effective_name).stem).strip() or "Untitled"

        if ext == ".txt":
            return CanonicalDocument(
                title=fallback_title,
                source_filename=effective_name,
                page_count=None,
                sections=[CanonicalSection(heading_path=[], content=cleaned.strip())],
            )

        _, first_h1, raw_sections = split_markdown_sections(cleaned)
        if not raw_sections:
            raise EmptyDocumentError(
                f"Tệp {effective_name} không có nội dung sau khi tách mục."
            )

        sections = [
            CanonicalSection(heading_path=heading_path, content=body)
            for heading_path, body in raw_sections
        ]
        return CanonicalDocument(
            title=first_h1 or fallback_title,
            source_filename=effective_name,
            page_count=None,
            sections=sections,
        )
