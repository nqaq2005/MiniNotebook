"""Các repository SQLite cho notebooks, documents và chat_turns."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import uuid4

import aiosqlite

from mininotebook.schemas import (
    ChatHistoryTurn,
    ChatTurnRecord,
    Citation,
    DocumentRecord,
    GraphContext,
    NotebookRecord,
    QueryMode,
    normalize_text,
    validate_notebook_id,
)
from mininotebook.storage.database import Database


class StorageError(Exception):
    """Ngoại lệ cơ sở cho tầng lưu trữ SQLite."""


class NotebookAlreadyExistsError(StorageError):
    """Notebook với ID này đã tồn tại."""


class NotebookNotFoundError(StorageError):
    """Không tìm thấy notebook yêu cầu."""


class DocumentNotFoundError(StorageError):
    """Không tìm thấy tài liệu yêu cầu trong notebook."""


class DuplicateFilenameError(StorageError):
    """Tên tệp đã tồn tại trong cùng notebook (phải xóa bản cũ trước)."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_notebook(row: aiosqlite.Row) -> NotebookRecord:
    return NotebookRecord(
        notebook_id=str(row["notebook_id"]),
        name=str(row["name"]),
        created_at=str(row["created_at"]),
        document_count=int(row["document_count"]),
    )


def _row_to_document(row: aiosqlite.Row) -> DocumentRecord:
    raw_page = row["page_count"]
    return DocumentRecord(
        doc_id=str(row["doc_id"]),
        notebook_id=str(row["notebook_id"]),
        filename=str(row["filename"]),
        sha256=str(row["sha256"]),
        page_count=int(raw_page) if raw_page is not None else None,
        chunk_count=int(row["chunk_count"]),
        created_at=str(row["created_at"]),
    )


def _row_to_chat_turn(row: aiosqlite.Row) -> ChatTurnRecord:
    raw_citations = json.loads(str(row["citations_json"]))
    citations = [Citation.model_validate(item) for item in raw_citations]
    raw_sources = json.loads(str(row["sources_json"] or "[]"))
    abstained = bool(row["abstained"])
    if abstained:
        sources: list[Citation] = []
    elif raw_sources:
        sources = [Citation.model_validate(item) for item in raw_sources]
    else:
        sources = list(citations)
    graph = GraphContext.model_validate_json(str(row["graph_json"]))
    mode = cast(QueryMode, str(row["mode"]))
    return ChatTurnRecord(
        turn_id=str(row["turn_id"]),
        notebook_id=str(row["notebook_id"]),
        question=str(row["question"]),
        rewritten_question=str(row["rewritten_question"]),
        answer=str(row["answer"]),
        mode=mode,
        citations=citations,
        sources=sources,
        graph=graph,
        abstained=abstained,
        created_at=str(row["created_at"]),
    )


class NotebookRepository:
    """Thao tác CRUD cơ bản cho bảng notebooks."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def create(self, notebook_id: str, name: str) -> NotebookRecord:
        validate_notebook_id(notebook_id)
        clean_name = normalize_text(name).strip()
        if not clean_name:
            raise ValueError("Tên notebook không được để trống.")
        created_at = _utc_now_iso()

        async with self.db.connect() as conn:
            try:
                await conn.execute(
                    "INSERT INTO notebooks (notebook_id, name, created_at) VALUES (?, ?, ?)",
                    (notebook_id, clean_name, created_at),
                )
                await conn.commit()
            except aiosqlite.IntegrityError as exc:
                raise NotebookAlreadyExistsError(
                    f"Notebook {notebook_id!r} đã tồn tại."
                ) from exc

        return NotebookRecord(
            notebook_id=notebook_id,
            name=clean_name,
            created_at=created_at,
            document_count=0,
        )

    async def get(self, notebook_id: str) -> NotebookRecord | None:
        async with self.db.connect() as conn, conn.execute(
            """
                SELECT
                    n.notebook_id,
                    n.name,
                    n.created_at,
                    COUNT(d.doc_id) AS document_count
                FROM notebooks n
                LEFT JOIN documents d ON d.notebook_id = n.notebook_id
                WHERE n.notebook_id = ?
                GROUP BY n.notebook_id
                """,
            (notebook_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_notebook(row) if row is not None else None

    async def list_all(self) -> list[NotebookRecord]:
        async with self.db.connect() as conn, conn.execute(
            """
                SELECT
                    n.notebook_id,
                    n.name,
                    n.created_at,
                    COUNT(d.doc_id) AS document_count
                FROM notebooks n
                LEFT JOIN documents d ON d.notebook_id = n.notebook_id
                GROUP BY n.notebook_id
                ORDER BY n.created_at DESC, n.rowid DESC
                """
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_notebook(row) for row in rows]

    async def exists(self, notebook_id: str) -> bool:
        async with self.db.connect() as conn, conn.execute(
            "SELECT 1 FROM notebooks WHERE notebook_id = ? LIMIT 1",
            (notebook_id,),
        ) as cursor:
            return (await cursor.fetchone()) is not None

    async def delete(self, notebook_id: str) -> bool:
        async with self.db.connect() as conn:
            cursor = await conn.execute(
                "DELETE FROM notebooks WHERE notebook_id = ?",
                (notebook_id,),
            )
            await conn.commit()
            return cursor.rowcount > 0


class DocumentRepository:
    """Thao tác lưu trữ và tra cứu metadata tài liệu trong bảng documents."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def create(
        self,
        *,
        doc_id: str,
        notebook_id: str,
        filename: str,
        sha256: str,
        page_count: int | None,
        chunk_count: int,
    ) -> DocumentRecord:
        clean_filename = normalize_text(filename).strip()
        created_at = _utc_now_iso()

        async with self.db.connect() as conn:
            try:
                await conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, notebook_id, filename, sha256,
                        page_count, chunk_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        notebook_id,
                        clean_filename,
                        sha256,
                        page_count,
                        chunk_count,
                        created_at,
                    ),
                )
                await conn.commit()
            except aiosqlite.IntegrityError as exc:
                msg = str(exc).lower()
                if "foreign key" in msg:
                    raise NotebookNotFoundError(
                        f"Không tìm thấy notebook {notebook_id!r}."
                    ) from exc
                if "filename" in msg:
                    raise DuplicateFilenameError(
                        f"Tệp {clean_filename!r} đã tồn tại trong notebook {notebook_id!r}. "
                        "Hãy xóa bản cũ trước khi tải lên lại."
                    ) from exc
                raise StorageError(f"Không thể ghi bản ghi tài liệu {doc_id!r}: {exc}") from exc

        return DocumentRecord(
            doc_id=doc_id,
            notebook_id=notebook_id,
            filename=clean_filename,
            sha256=sha256,
            page_count=page_count,
            chunk_count=chunk_count,
            created_at=created_at,
        )

    async def get(self, notebook_id: str, doc_id: str) -> DocumentRecord | None:
        async with self.db.connect() as conn, conn.execute(
            """
                SELECT doc_id, notebook_id, filename, sha256, page_count, chunk_count, created_at
                FROM documents
                WHERE notebook_id = ? AND doc_id = ?
                """,
            (notebook_id, doc_id),
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_document(row) if row is not None else None

    async def get_by_sha256(self, notebook_id: str, sha256: str) -> DocumentRecord | None:
        async with self.db.connect() as conn, conn.execute(
            """
                SELECT doc_id, notebook_id, filename, sha256, page_count, chunk_count, created_at
                FROM documents
                WHERE notebook_id = ? AND sha256 = ?
                """,
            (notebook_id, sha256),
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_document(row) if row is not None else None

    async def get_by_filename(self, notebook_id: str, filename: str) -> DocumentRecord | None:
        clean_filename = normalize_text(filename).strip()
        async with self.db.connect() as conn, conn.execute(
            """
                SELECT doc_id, notebook_id, filename, sha256, page_count, chunk_count, created_at
                FROM documents
                WHERE notebook_id = ? AND filename = ?
                """,
            (notebook_id, clean_filename),
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_document(row) if row is not None else None

    async def list_by_notebook(self, notebook_id: str) -> list[DocumentRecord]:
        async with self.db.connect() as conn, conn.execute(
            """
                SELECT doc_id, notebook_id, filename, sha256, page_count, chunk_count, created_at
                FROM documents
                WHERE notebook_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
            (notebook_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_document(row) for row in rows]

    async def count_by_notebook(self, notebook_id: str) -> int:
        async with self.db.connect() as conn, conn.execute(
            "SELECT COUNT(*) AS cnt FROM documents WHERE notebook_id = ?",
            (notebook_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return int(row["cnt"]) if row is not None else 0

    async def build_filename_resolver(self, notebook_id: str) -> Callable[[str], str | None]:
        """Xây callback ánh xạ file_path nội bộ (<doc_id>.<ext>) sang tên tệp gốc."""
        async with self.db.connect() as conn, conn.execute(
            "SELECT doc_id, filename FROM documents WHERE notebook_id = ?",
            (notebook_id,),
        ) as cursor:
            rows = await cursor.fetchall()

        lookup: dict[str, str] = {}
        for row in rows:
            doc_id = str(row["doc_id"])
            filename = str(row["filename"])
            ext = Path(filename).suffix.lower()
            lookup[doc_id] = filename
            lookup[f"{doc_id}{ext}"] = filename

        def _resolve(file_path: str) -> str | None:
            raw = (file_path or "").strip()
            if not raw or raw == "unknown_source":
                return None
            if "<SEP>" in raw:
                seg = next((part.strip() for part in raw.split("<SEP>") if part.strip()), "")
            else:
                seg = raw
            if not seg or seg == "unknown_source":
                return None
            if seg in lookup:
                return lookup[seg]
            seg_path = Path(seg)
            if seg_path.name in lookup:
                return lookup[seg_path.name]
            return lookup.get(seg_path.stem)

        return _resolve

    async def delete(self, notebook_id: str, doc_id: str) -> bool:
        async with self.db.connect() as conn:
            cursor = await conn.execute(
                "DELETE FROM documents WHERE notebook_id = ? AND doc_id = ?",
                (notebook_id, doc_id),
            )
            await conn.commit()
            return cursor.rowcount > 0


class ChatHistoryRepository:
    """Thao tác lưu, truy vấn và xóa lịch sử hỏi đáp trong bảng chat_turns."""

    def __init__(self, db: Database) -> None:
        self.db = db

    async def add_turn(
        self,
        *,
        notebook_id: str,
        question: str,
        rewritten_question: str,
        answer: str,
        mode: QueryMode,
        citations: Sequence[Citation],
        graph: GraphContext,
        abstained: bool,
        sources: Sequence[Citation] | None = None,
        turn_id: str | None = None,
    ) -> ChatTurnRecord:
        effective_turn_id = turn_id or uuid4().hex
        created_at = _utc_now_iso()
        effective_citations = [] if abstained else list(citations)
        if abstained:
            effective_sources: list[Citation] = []
        elif sources is not None:
            effective_sources = list(sources)
        else:
            effective_sources = list(effective_citations)

        citations_json = json.dumps(
            [c.model_dump() for c in effective_citations],
            ensure_ascii=False,
        )
        sources_json = json.dumps(
            [s.model_dump() for s in effective_sources],
            ensure_ascii=False,
        )
        graph_json = graph.model_dump_json()

        async with self.db.connect() as conn:
            try:
                await conn.execute(
                    """
                    INSERT INTO chat_turns (
                        turn_id, notebook_id, question, rewritten_question,
                        answer, mode, citations_json, sources_json, graph_json,
                        abstained, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        effective_turn_id,
                        notebook_id,
                        question,
                        rewritten_question,
                        answer,
                        mode,
                        citations_json,
                        sources_json,
                        graph_json,
                        1 if abstained else 0,
                        created_at,
                    ),
                )
                await conn.commit()
            except aiosqlite.IntegrityError as exc:
                if "foreign key" in str(exc).lower():
                    raise NotebookNotFoundError(
                        f"Không tìm thấy notebook {notebook_id!r}."
                    ) from exc
                raise StorageError(
                    f"Không thể lưu lượt hội thoại {effective_turn_id!r}: {exc}"
                ) from exc

        return ChatTurnRecord(
            turn_id=effective_turn_id,
            notebook_id=notebook_id,
            question=question,
            rewritten_question=rewritten_question,
            answer=answer,
            mode=mode,
            citations=effective_citations,
            sources=effective_sources,
            graph=graph,
            abstained=abstained,
            created_at=created_at,
        )

    async def list_by_notebook(
        self,
        notebook_id: str,
        *,
        limit: int | None = None,
    ) -> list[ChatTurnRecord]:
        async with self.db.connect() as conn:
            if limit is None:
                async with conn.execute(
                    """
                    SELECT
                        turn_id, notebook_id, question, rewritten_question,
                        answer, mode, citations_json, sources_json, graph_json,
                        abstained, created_at
                    FROM chat_turns
                    WHERE notebook_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (notebook_id,),
                ) as cursor:
                    rows = await cursor.fetchall()
            elif limit <= 0:
                return []
            else:
                async with conn.execute(
                    """
                    SELECT
                        turn_id, notebook_id, question, rewritten_question,
                        answer, mode, citations_json, sources_json, graph_json,
                        abstained, created_at
                    FROM chat_turns
                    WHERE notebook_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (notebook_id, limit),
                ) as cursor:
                    rows = list(reversed(await cursor.fetchall()))
        return [_row_to_chat_turn(row) for row in rows]

    async def list_recent_history_turns(
        self,
        notebook_id: str,
        *,
        limit: int,
    ) -> list[ChatHistoryTurn]:
        """Lấy tối đa `limit` lượt gần nhất có câu trả lời hợp lệ (abstained = 0)."""
        if limit <= 0:
            return []
        async with self.db.connect() as conn, conn.execute(
            """
            SELECT question, answer
            FROM chat_turns
            WHERE notebook_id = ? AND abstained = 0
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (notebook_id, limit),
        ) as cursor:
            rows = list(reversed(await cursor.fetchall()))
        return [
            ChatHistoryTurn(question=str(row["question"]), answer=str(row["answer"]))
            for row in rows
        ]

    async def clear_by_notebook(self, notebook_id: str) -> int:
        async with self.db.connect() as conn:
            cursor = await conn.execute(
                "DELETE FROM chat_turns WHERE notebook_id = ?",
                (notebook_id,),
            )
            await conn.commit()
            return cursor.rowcount
