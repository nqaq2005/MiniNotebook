"""SectionAwareChunker: cắt văn bản theo mục, lặp header bảng, gắn Contextual Prefix."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from mininotebook.schemas import CanonicalDocument, CanonicalSection, DocumentChunk

FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
TABLE_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{2,}:?(?:\s*\|\s*:?-{2,}:?)+\s*\|?\s*$"
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass(slots=True)
class _Block:
    kind: Literal["prose", "table", "code"]
    lines: list[str]

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    stripped = stripped.rstrip()
    return len(stripped) >= fence_len and set(stripped) == {fence_char}


def _sanitize_meta(value: str) -> str:
    cleaned = value.replace("\r", " ").replace("\n", " ")
    cleaned = cleaned.replace("|", "/").replace("[", "(").replace("]", ")")
    return re.sub(r"\s+", " ", cleaned).strip()


def _truncate_text(value: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    if limit <= 3:
        return value[:limit]
    return value[: limit - 1].rstrip() + "…"


def _parse_blocks(content: str) -> list[_Block]:
    """Tách nội dung một mục thành các khối có thứ tự: prose, table, code."""
    lines = content.split("\n")
    blocks: list[_Block] = []
    i = 0
    n = len(lines)
    prose_buf: list[str] = []

    def flush_prose() -> None:
        nonlocal prose_buf
        if prose_buf:
            # Tách thành từng đoạn theo dòng trống.
            current: list[str] = []
            for ln in prose_buf:
                if not ln.strip():
                    if current:
                        blocks.append(_Block("prose", current))
                        current = []
                else:
                    current.append(ln)
            if current:
                blocks.append(_Block("prose", current))
            prose_buf = []

    while i < n:
        line = lines[i]

        # 1. Fenced code block
        fence_match = FENCE_OPEN_RE.match(line)
        if fence_match:
            flush_prose()
            marker = fence_match.group(1)
            fence_char, fence_len = marker[0], len(marker)
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                if _is_closing_fence(lines[i], fence_char, fence_len):
                    i += 1
                    break
                i += 1
            blocks.append(_Block("code", code_lines))
            continue

        # 2. Markdown table (header row + separator row + >=1 data row or header-only)
        if (
            "|" in line
            and i + 1 < n
            and TABLE_SEPARATOR_RE.match(lines[i + 1])
        ):
            flush_prose()
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < n and lines[i].strip() and "|" in lines[i]:
                table_lines.append(lines[i])
                i += 1
            blocks.append(_Block("table", table_lines))
            continue

        prose_buf.append(line)
        i += 1

    flush_prose()
    return [b for b in blocks if b.text]


def _hard_slice(text: str, max_len: int, overlap: int = 0) -> list[str]:
    """Cắt cứng theo ký tự khi một khối đơn lẻ vượt quá max_len."""
    if max_len <= 0:
        return [text]
    if len(text) <= max_len:
        return [text]
    effective_overlap = min(max(0, overlap), max_len // 3)
    step = max(1, max_len - effective_overlap)
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_len)
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return pieces


def _extract_overlap_tail(text: str, overlap_chars: int, body_budget: int) -> str:
    """Lấy phần đuôi overlap trong cùng một mục, ưu tiên cắt tại ranh giới khoảng trắng."""
    if overlap_chars <= 0 or not text:
        return ""
    limit = min(overlap_chars, max(0, body_budget // 2 - 1))
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    tail = text[-limit:]
    # Tìm khoảng trắng/xuống dòng đầu tiên để không cắt giữa từ.
    ws_match = re.search(r"[\s\n]+", tail)
    if ws_match and ws_match.end() < len(tail) - 10:
        tail = tail[ws_match.end() :]
    return tail.strip()


def _split_oversized_prose(text: str, budget: int, overlap_chars: int) -> list[str]:
    """Tách đoạn văn bản vượt quá `budget` theo câu -> dòng -> từ -> cắt cứng."""
    if len(text) <= budget:
        return [text]

    # Thử tách theo câu; nếu câu vẫn dài thì tách tiếp theo dòng/từ/ký tự.
    raw_units: list[str] = []
    for line in text.split("\n"):
        if len(line) <= budget:
            raw_units.append(line)
        else:
            sentences = SENTENCE_SPLIT_RE.split(line)
            for sent in sentences:
                if len(sent) <= budget:
                    raw_units.append(sent)
                else:
                    words = sent.split(" ")
                    for word in words:
                        if len(word) <= budget:
                            raw_units.append(word)
                        else:
                            raw_units.extend(_hard_slice(word, budget, overlap_chars))

    pieces: list[str] = []
    current = ""
    for unit in raw_units:
        if not unit:
            continue
        sep = " " if current else ""
        candidate = f"{current}{sep}{unit}"
        if len(candidate) <= budget:
            current = candidate
            continue

        if current:
            pieces.append(current)
            tail = _extract_overlap_tail(current, overlap_chars, budget)
            if tail and len(f"{tail} {unit}") <= budget:
                current = f"{tail} {unit}"
            else:
                current = unit
        else:
            pieces.extend(_hard_slice(unit, budget, overlap_chars))
            current = ""

    if current:
        pieces.append(current)
    return pieces


def _split_table_block(block: _Block, budget: int) -> list[str]:
    """Chia bảng Markdown dài, lặp lại 2 dòng header ở mỗi chunk nối tiếp."""
    full_text = block.text
    if len(full_text) <= budget:
        return [full_text]

    if len(block.lines) < 2:
        return _hard_slice(full_text, budget)

    header_block = f"{block.lines[0]}\n{block.lines[1]}"
    data_rows = block.lines[2:]

    # Nếu riêng header đã chiếm hơn nửa budget thì cắt cứng tránh vòng lặp/phình chunk.
    if len(header_block) + 2 >= budget or len(header_block) >= budget // 2:
        return _hard_slice(full_text, budget)

    if not data_rows:
        return [header_block]

    row_budget = budget - len(header_block) - 1
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in data_rows:
        if len(row) > row_budget:
            if current_rows:
                chunks.append(header_block + "\n" + "\n".join(current_rows))
                current_rows = []
                current_len = len(header_block)
            for row_slice in _hard_slice(row, row_budget):
                chunks.append(f"{header_block}\n{row_slice}")
            continue

        if current_len + 1 + len(row) <= budget:
            current_rows.append(row)
            current_len += 1 + len(row)
        else:
            if current_rows:
                chunks.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_block) + 1 + len(row)

    if current_rows:
        chunks.append(header_block + "\n" + "\n".join(current_rows))

    return chunks


def _split_code_block(block: _Block, budget: int) -> list[str]:
    """Chia code block dài theo dòng, giữ fence nếu còn đủ không gian."""
    full_text = block.text
    if len(full_text) <= budget:
        return [full_text]

    lines = block.lines
    open_fence = lines[0] if FENCE_OPEN_RE.match(lines[0]) else ""
    fence_marker = ""
    if open_fence:
        m = FENCE_OPEN_RE.match(open_fence)
        fence_marker = m.group(1) if m else "```"
    has_closing = (
        bool(fence_marker)
        and len(lines) >= 2
        and _is_closing_fence(lines[-1], fence_marker[0], len(fence_marker))
    )
    inner_lines = lines[1:-1] if (open_fence and has_closing) else (lines[1:] if open_fence else lines)
    wrap_fence = bool(open_fence) and (len(open_fence) + len(fence_marker) + 10 < budget // 3)

    if wrap_fence:
        inner_budget = budget - len(open_fence) - len(fence_marker) - 2
    else:
        inner_budget = budget
        inner_lines = lines

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    def emit(buf: list[str]) -> None:
        if not buf:
            return
        body = "\n".join(buf)
        chunks.append(f"{open_fence}\n{body}\n{fence_marker}" if wrap_fence else body)

    for line in inner_lines:
        if len(line) > inner_budget:
            if cur:
                emit(cur)
                cur = []
                cur_len = 0
            for part in _hard_slice(line, inner_budget):
                emit([part])
            continue

        added = len(line) if not cur else len(line) + 1
        if cur_len + added <= inner_budget:
            cur.append(line)
            cur_len += added
        else:
            emit(cur)
            cur = [line]
            cur_len = len(line)

    emit(cur)
    return chunks


class SectionAwareChunker:
    """Cắt CanonicalDocument thành các chunk giữ cấu trúc mục và độ dài <= max_chars."""

    def __init__(
        self,
        max_chars: int = 1000,
        overlap_chars: int = 150,
        min_chars: int = 150,
    ) -> None:
        if max_chars < 200:
            raise ValueError("max_chars phải >= 200.")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars phải nằm trong khoảng [0, max_chars).")
        if min_chars < 1 or min_chars > max_chars:
            raise ValueError("min_chars phải nằm trong khoảng [1, max_chars].")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.min_chars = min_chars

    def _build_prefix(self, doc_title: str, section: CanonicalSection) -> tuple[str, str]:
        """Xây Contextual Prefix và giới hạn độ dài để body luôn còn >= max_chars // 2."""
        safe_title = _sanitize_meta(doc_title) or "Untitled"
        raw_section = (
            " > ".join(_sanitize_meta(h) for h in section.heading_path if _sanitize_meta(h))
            or "Tổng quan"
        )
        page_suffix = f" | p.{section.page_start}" if section.page_start is not None else ""
        max_prefix_len = min(320, self.max_chars // 2 - 10)
        # Overhead cố định: "[Doc: " + " | Section: " + page_suffix + "]\n"
        fixed_len = len("[Doc: ") + len(" | Section: ") + len(page_suffix) + len("]\n")
        avail = max(16, max_prefix_len - fixed_len)

        if len(safe_title) + len(raw_section) > avail:
            title_cap = max(8, min(len(safe_title), avail // 2))
            section_cap = max(8, avail - title_cap)
            safe_title = _truncate_text(safe_title, title_cap)
            raw_section = _truncate_text(raw_section, section_cap)

        prefix = f"[Doc: {safe_title} | Section: {raw_section}{page_suffix}]\n"
        return prefix, raw_section

    def _chunk_section(self, section: CanonicalSection, body_budget: int) -> list[str]:
        blocks = _parse_blocks(section.content)
        if not blocks:
            return []

        bodies: list[str] = []
        overlaps: list[str] = []
        current = ""
        current_overlap = ""

        def flush(reset_overlap: bool = False) -> str:
            nonlocal current, current_overlap
            if not current:
                return ""
            flushed = current
            bodies.append(flushed)
            overlaps.append(current_overlap)
            current = ""
            current_overlap = ""
            if reset_overlap:
                return ""
            return _extract_overlap_tail(flushed, self.overlap_chars, body_budget)

        for block in blocks:
            b_text = block.text
            if not b_text:
                continue

            if block.kind == "prose":
                if not current:
                    if len(b_text) <= body_budget:
                        current = b_text
                        current_overlap = ""
                    else:
                        parts = _split_oversized_prose(b_text, body_budget, self.overlap_chars)
                        for p in parts[:-1]:
                            bodies.append(p)
                            overlaps.append("")
                        current = parts[-1]
                        current_overlap = ""
                    continue

                candidate = f"{current}\n\n{b_text}"
                if len(candidate) <= body_budget:
                    current = candidate
                    continue

                tail = flush(reset_overlap=False)
                if tail and len(f"{tail}\n\n{b_text}") <= body_budget:
                    current = f"{tail}\n\n{b_text}"
                    current_overlap = tail
                elif len(b_text) <= body_budget:
                    current = b_text
                    current_overlap = ""
                else:
                    parts = _split_oversized_prose(b_text, body_budget, self.overlap_chars)
                    for p in parts[:-1]:
                        bodies.append(p)
                        overlaps.append("")
                    current = parts[-1]
                    current_overlap = ""

            elif block.kind == "table":
                if current and len(f"{current}\n\n{b_text}") <= body_budget:
                    current = f"{current}\n\n{b_text}"
                    continue

                flush(reset_overlap=True)
                if len(b_text) <= body_budget:
                    current = b_text
                    current_overlap = ""
                else:
                    for part in _split_table_block(block, body_budget):
                        bodies.append(part)
                        overlaps.append("")

            else:  # code
                if current and len(f"{current}\n\n{b_text}") <= body_budget:
                    current = f"{current}\n\n{b_text}"
                    continue

                flush(reset_overlap=True)
                if len(b_text) <= body_budget:
                    current = b_text
                    current_overlap = ""
                else:
                    for part in _split_code_block(block, body_budget):
                        bodies.append(part)
                        overlaps.append("")

        flush(reset_overlap=True)

        # Gộp mảnh đuôi ngắn (< min_chars) vào chunk liền trước trong cùng mục nếu đủ chỗ.
        if len(bodies) >= 2 and len(bodies[-1]) < self.min_chars:
            last_body = bodies[-1]
            last_ov = overlaps[-1]
            unique_tail = (
                last_body[len(last_ov) :].lstrip("\n")
                if last_ov and last_body.startswith(last_ov)
                else last_body
            )
            if unique_tail and len(bodies[-2]) + 2 + len(unique_tail) <= body_budget:
                bodies[-2] = f"{bodies[-2]}\n\n{unique_tail}"
                bodies.pop()
                overlaps.pop()

        return bodies

    def chunk(self, document: CanonicalDocument) -> list[DocumentChunk]:
        """Cắt toàn bộ tài liệu thành danh sách DocumentChunk."""
        result: list[DocumentChunk] = []
        chunk_index = 0

        for section in document.sections:
            if not section.content.strip():
                continue
            prefix, section_label = self._build_prefix(document.title, section)
            body_budget = self.max_chars - len(prefix)
            bodies = self._chunk_section(section, body_budget)

            for body in bodies:
                full_text = f"{prefix}{body}"
                # Bảo vệ cuối cùng đảm bảo bất biến len <= max_chars.
                if len(full_text) > self.max_chars:
                    for piece in _hard_slice(body, body_budget):
                        result.append(
                            DocumentChunk(
                                index=chunk_index,
                                text=f"{prefix}{piece}",
                                doc_title=document.title,
                                section_path=section_label,
                                page=section.page_start,
                            )
                        )
                        chunk_index += 1
                    continue

                result.append(
                    DocumentChunk(
                        index=chunk_index,
                        text=full_text,
                        doc_title=document.title,
                        section_path=section_label,
                        page=section.page_start,
                    )
                )
                chunk_index += 1

        return result
