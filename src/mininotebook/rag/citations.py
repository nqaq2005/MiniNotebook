"""Xử lý Contextual Prefix, nhận diện NOT_FOUND và đối chiếu trích dẫn [S#]."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mininotebook.schemas import Citation, RetrievedChunk

CONTEXT_PREFIX_RE = re.compile(
    r"^\[Doc:\s*(?P<doc>[^|\]]+?)\s*\|\s*Section:\s*(?P<section>[^|\]]+?)"
    r"(?:\s*\|\s*p\.(?P<page>\d+))?\]\s*\n?"
)
GROUPED_CITE_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)+)\]")
SINGLE_CITE_RE = re.compile(r"\[S(\d+)\]")
_ANY_CITE_RE = re.compile(r"\[S\d+(?:\s*,\s*S\d+)*\]")
NOT_FOUND_TOKEN = "NOT_FOUND"
_STRIP_CHARS = " \t\r\n'\"“”‘’`."
_LEADING_NOT_FOUND_RE = re.compile(
    r"^[\s'\"“”‘’`]*NOT_FOUND(?=$|[\s'\"“”‘’`.,:;!?\-—)\]])",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ParsedPrefix:
    """Thông tin trích ra từ Contextual Prefix ở đầu chunk."""

    doc_title: str
    section: str
    page: int | None
    body: str


def parse_contextual_prefix(content: str) -> ParsedPrefix:
    """Tách metadata [Doc: ... | Section: ... | p.X] ra khỏi phần nội dung chunk."""
    match = CONTEXT_PREFIX_RE.match(content)
    if not match:
        return ParsedPrefix(doc_title="", section="", page=None, body=content.strip())
    page_raw = match.group("page")
    return ParsedPrefix(
        doc_title=match.group("doc").strip(),
        section=match.group("section").strip(),
        page=int(page_raw) if page_raw else None,
        body=content[match.end() :].strip(),
    )


def build_sources(
    chunks: Sequence[RetrievedChunk],
    resolve: Callable[[str], str | None] | None = None,
) -> list[Citation]:
    """Đánh nhãn [S1], [S2], ... cho danh sách chunk và resolve tên tệp qua callback."""
    sources: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        parsed = parse_contextual_prefix(chunk.content)
        resolved_name = resolve(chunk.file_path) if resolve else None
        filename = resolved_name or parsed.doc_title or chunk.file_path or "unknown"
        sources.append(
            Citation(
                source_id=f"S{idx}",
                index=idx,
                filename=filename,
                doc_title=parsed.doc_title or filename,
                section=parsed.section or "Tổng quan",
                page=parsed.page,
                file_path=chunk.file_path,
                snippet=parsed.body or chunk.content.strip(),
                cited_in_answer=False,
            )
        )
    return sources


def normalize_for_not_found(text: str) -> str:
    """Loại khoảng trắng, xuống dòng, dấu nháy, backtick và dấu chấm ở hai đầu."""
    return text.strip(_STRIP_CHARS)


def is_not_found_response(text: str) -> bool:
    """Kiểm tra phản hồi hoàn chỉnh có phải là tín hiệu từ chối NOT_FOUND."""
    if normalize_for_not_found(text).upper() == NOT_FOUND_TOKEN:
        return True
    return bool(_LEADING_NOT_FOUND_RE.match(text) and not _ANY_CITE_RE.search(text))


def could_still_be_not_found_prefix(
    buffer: str,
    max_buffer_chars: int = 32,
    max_trailing_chars: int = 256,
) -> bool:
    """Xác định bộ đệm đầu luồng còn khả năng kết thúc thành NOT_FOUND hay không."""
    if _LEADING_NOT_FOUND_RE.match(buffer):
        if _ANY_CITE_RE.search(buffer):
            return False
        return len(buffer) < max_trailing_chars

    if len(buffer) >= max_buffer_chars:
        return False
    cleaned = normalize_for_not_found(buffer).upper()
    if not cleaned:
        return True
    return NOT_FOUND_TOKEN.startswith(cleaned)


def _expand_grouped_citations(text: str) -> str:
    """Chuẩn hóa [S1, S2] thành [S1][S2] để dễ đối chiếu và hiển thị."""

    def repl(match: re.Match[str]) -> str:
        tags = [tag.strip() for tag in match.group(1).split(",")]
        return "".join(f"[{tag}]" for tag in tags if tag)

    return GROUPED_CITE_RE.sub(repl, text)


def reconcile_citations(
    answer: str,
    sources: Sequence[Citation],
) -> tuple[str, list[Citation], list[Citation]]:
    """Đối chiếu nhãn [S#] trong câu trả lời, lọc nhãn ngoài phạm vi 1..N."""
    max_index = len(sources)
    normalized_answer = _expand_grouped_citations(answer)
    cited_order: list[int] = []
    cited_set: set[int] = set()

    def repl(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if 1 <= idx <= max_index:
            if idx not in cited_set:
                cited_set.add(idx)
                cited_order.append(idx)
            return f"[S{idx}]"
        return ""

    cleaned = SINGLE_CITE_RE.sub(repl, normalized_answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned)
    cleaned = cleaned.strip()

    updated_sources = [
        src.model_copy(update={"cited_in_answer": src.index in cited_set})
        for src in sources
    ]
    source_by_idx = {src.index: src for src in updated_sources}
    cited_sources = [source_by_idx[idx] for idx in cited_order if idx in source_by_idx]

    return cleaned, cited_sources, updated_sources
