"""Quản lý kết nối và khởi tạo lược đồ SQLite (aiosqlite) cho MiniNotebook v2."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS notebooks (
    notebook_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    notebook_id TEXT NOT NULL REFERENCES notebooks(notebook_id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    page_count INTEGER,
    chunk_count INTEGER NOT NULL CHECK (chunk_count >= 0),
    created_at TEXT NOT NULL,
    UNIQUE(notebook_id, sha256),
    UNIQUE(notebook_id, filename)
);

CREATE INDEX IF NOT EXISTS idx_documents_notebook_created
    ON documents(notebook_id, created_at);

CREATE TABLE IF NOT EXISTS chat_turns (
    turn_id TEXT PRIMARY KEY,
    notebook_id TEXT NOT NULL REFERENCES notebooks(notebook_id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    rewritten_question TEXT NOT NULL,
    answer TEXT NOT NULL,
    mode TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    graph_json TEXT NOT NULL,
    abstained INTEGER NOT NULL CHECK (abstained IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_turns_notebook_created
    ON chat_turns(notebook_id, created_at);
"""


class Database:
    """Lớp quản lý tệp SQLite cục bộ theo mô hình mở kết nối ngắn hạn theo từng thao tác."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    async def initialize(self) -> None:
        """Tạo thư mục cha, bật WAL và khởi tạo đủ 3 bảng cùng index."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        try:
            await conn.execute("PRAGMA journal_mode = WAL;")
            await conn.execute("PRAGMA synchronous = NORMAL;")
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.executescript(SCHEMA_SQL)
            async with conn.execute("PRAGMA table_info(chat_turns);") as cur:
                cols = {str(row[1]) for row in await cur.fetchall()}
            if "sources_json" not in cols:
                await conn.execute(
                    "ALTER TABLE chat_turns ADD COLUMN sources_json TEXT NOT NULL DEFAULT '[]';"
                )
            await conn.commit()
        finally:
            await conn.close()

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[aiosqlite.Connection]:
        """Mở kết nối SQLite đã bật foreign_keys và busy_timeout."""
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        try:
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
        finally:
            await conn.close()

    async def close(self) -> None:
        """Dọn dẹp vòng đời đồng nhất (no-op với mô hình connection-per-context)."""
        return
