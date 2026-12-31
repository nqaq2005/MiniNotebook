"""Các schema dữ liệu và hàm chuẩn hóa dùng chung cho MiniNotebook v2."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field

CHUNK_MARKER = "<<<CHUNK>>>"
CHUNK_DELIMITER = "\n<<<CHUNK>>>\n"
NOTEBOOK_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

QueryMode = Literal["mix", "naive"]


def normalize_text(text: str) -> str:
    """Chuẩn hóa văn bản về NFC, thống nhất xuống dòng, loại null byte và marker chunk."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\x00", "")
    normalized = normalized.replace(CHUNK_MARKER, "")
    return normalized


def validate_notebook_id(notebook_id: str) -> str:
    """Kiểm tra tính hợp lệ của notebook_id."""
    if not NOTEBOOK_ID_PATTERN.match(notebook_id):
        raise ValueError(
            f"notebook_id không hợp lệ: {notebook_id!r}. "
            "Chỉ chấp nhận chữ thường a-z, số 0-9, dấu '_' hoặc '-', tối đa 64 ký tự."
        )
    return notebook_id


def validate_question(question: str) -> str:
    """Chuẩn hóa và kiểm tra câu hỏi đầu vào hợp lệ trước khi truy vấn RAG."""
    clean = normalize_text(question).strip()
    if not clean:
        raise ValueError("Câu hỏi không được để trống.")
    if not any(ch.isalnum() for ch in clean):
        raise ValueError("Câu hỏi phải chứa ít nhất một ký tự chữ hoặc số.")
    weight = sum(2 if ord(ch) >= 0x2E80 else 1 for ch in clean)
    if weight < 2:
        raise ValueError("Câu hỏi quá ngắn; vui lòng nhập ít nhất 2 ký tự.")
    return clean


class CanonicalSection(BaseModel):
    """Một mục nội dung đã tách cấu trúc từ tài liệu gốc."""

    heading_path: list[str] = Field(default_factory=list)
    content: str
    page_start: int | None = None
    page_end: int | None = None


class CanonicalDocument(BaseModel):
    """Biểu diễn chuẩn hóa của một tài liệu sau khi parse."""

    title: str
    source_filename: str
    page_count: int | None = None
    sections: list[CanonicalSection]


class DocumentChunk(BaseModel):
    """Một chunk sẵn sàng đưa vào LightRAG (đã gắn Contextual Prefix)."""

    index: int
    text: str
    doc_title: str
    section_path: str
    page: int | None = None


class EntityItem(BaseModel):
    """Một thực thể trích xuất từ đồ thị tri thức."""

    name: str
    entity_type: str = "UNKNOWN"
    description: str = ""
    file_path: str = ""


class RelationItem(BaseModel):
    """Một quan hệ giữa hai thực thể trong đồ thị tri thức."""

    source: str
    target: str
    description: str = ""
    keywords: str = ""
    weight: float = 1.0
    file_path: str = ""


class RetrievedChunk(BaseModel):
    """Một đoạn văn bản trả về từ LightRAG aquery_data."""

    chunk_id: str = ""
    content: str
    file_path: str = ""


class RetrievalData(BaseModel):
    """Kết quả truy xuất có cấu trúc từ LightRAG."""

    mode: QueryMode
    entities: list[EntityItem] = Field(default_factory=list)
    relationships: list[RelationItem] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)


class Citation(BaseModel):
    """Thông tin một nguồn trích dẫn [S#]."""

    source_id: str
    index: int
    filename: str
    doc_title: str
    section: str
    page: int | None = None
    file_path: str = ""
    snippet: str = ""
    cited_in_answer: bool = False


class GraphContext(BaseModel):
    """Tóm tắt ngữ cảnh đồ thị (thực thể + quan hệ) đã dùng cho câu hỏi."""

    entities: list[EntityItem] = Field(default_factory=list)
    relationships: list[RelationItem] = Field(default_factory=list)


class NotebookGraphData(BaseModel):
    """Đồ thị tri thức tổng quan của toàn bộ một notebook."""

    notebook_id: str
    entities: list[EntityItem] = Field(default_factory=list)
    relationships: list[RelationItem] = Field(default_factory=list)
    total_entities: int = 0
    total_relationships: int = 0
    truncated: bool = False


class ChatHistoryTurn(BaseModel):
    """Một lượt hỏi-đáp trước đó trong lịch sử chat."""

    question: str
    answer: str


class QueryResult(BaseModel):
    """Kết quả cuối cùng của một truy vấn hỏi đáp."""

    question: str
    rewritten_question: str
    answer: str
    mode: QueryMode
    abstained: bool
    citations: list[Citation] = Field(default_factory=list)
    sources: list[Citation] = Field(default_factory=list)
    graph: GraphContext = Field(default_factory=GraphContext)
    turn_id: str | None = None


class StreamEvent(BaseModel):
    """Sự kiện SSE phát ra từ QueryService.ask_stream."""

    event: Literal["status", "sources", "token", "done", "error"]
    data: dict[str, Any]


class NotebookRecord(BaseModel):
    """Bản ghi notebook lưu trong SQLite."""

    notebook_id: str
    name: str
    created_at: str
    document_count: int = 0


class DocumentRecord(BaseModel):
    """Bản ghi tài liệu đã nạp thành công lưu trong SQLite."""

    doc_id: str
    notebook_id: str
    filename: str
    sha256: str
    page_count: int | None = None
    chunk_count: int
    created_at: str


class ChatTurnRecord(BaseModel):
    """Một lượt hỏi đáp đầy đủ lưu trong bảng chat_turns."""

    turn_id: str
    notebook_id: str
    question: str
    rewritten_question: str
    answer: str
    mode: QueryMode
    citations: list[Citation] = Field(default_factory=list)
    sources: list[Citation] = Field(default_factory=list)
    graph: GraphContext = Field(default_factory=GraphContext)
    abstained: bool
    created_at: str

    def to_history_turn(self) -> ChatHistoryTurn:
        """Chuyển đổi sang ChatHistoryTurn gọn để phục vụ viết lại câu hỏi."""
        return ChatHistoryTurn(question=self.question, answer=self.answer)


class IngestResult(BaseModel):
    """Kết quả thao tác nạp tài liệu đồng bộ."""

    status: Literal["created", "skipped"]
    document: DocumentRecord
