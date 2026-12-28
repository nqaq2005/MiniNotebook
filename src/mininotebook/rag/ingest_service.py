"""Quản lý vòng đời notebook, nạp tài liệu đồng bộ, chống trùng, xóa và rollback lỗi."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from mininotebook.config import Settings
from mininotebook.ingestion import (
    EmptyDocumentError,
    IngestionError,
    ParserRegistry,
    SectionAwareChunker,
    default_parser_registry,
)
from mininotebook.rag.engine import LightRAGEngine
from mininotebook.schemas import (
    CanonicalDocument,
    DocumentChunk,
    DocumentRecord,
    IngestResult,
    NotebookRecord,
    normalize_text,
    validate_notebook_id,
)
from mininotebook.storage import (
    DocumentNotFoundError,
    DocumentRepository,
    DuplicateFilenameError,
    NotebookNotFoundError,
    NotebookRepository,
)

logger = logging.getLogger(__name__)

_FILE_READ_CHUNK_BYTES = 64 * 1024


class FileTooLargeError(IngestionError):
    """Tệp tải lên vượt quá giới hạn dung lượng MAX_UPLOAD_MB."""


class IngestBusyError(RuntimeError):
    """Hệ thống đang thực hiện thao tác nạp hoặc xóa khác."""


def cleanup_tmp_dir(tmp_dir: Path) -> int:
    """Tạo thư mục tạm nếu thiếu và xóa sạch mọi tệp/thư mục con còn sót."""
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    removed = 0
    for entry in tmp_dir.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink(missing_ok=True)
        removed += 1
    return removed


def _sanitize_filename(filename: str) -> str:
    normalized = normalize_text(filename).replace("\\", "/")
    cleaned = Path(normalized).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise IngestionError(f"Tên tệp không hợp lệ: {filename!r}.")
    return cleaned


async def _iter_bytes_chunks(content: bytes) -> AsyncIterator[bytes]:
    if content:
        yield content


async def _iter_file_chunks(file_path: Path, chunk_size: int = _FILE_READ_CHUNK_BYTES) -> AsyncIterator[bytes]:
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            yield chunk


class IngestService:
    """Điều phối tạo/xóa notebook và nạp/xóa tài liệu có khóa ghi dùng chung."""

    def __init__(
        self,
        settings: Settings,
        engine: LightRAGEngine,
        notebook_repo: NotebookRepository,
        doc_repo: DocumentRepository,
        *,
        parser_registry: ParserRegistry | None = None,
        chunker: SectionAwareChunker | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.notebook_repo = notebook_repo
        self.doc_repo = doc_repo
        self.parser_registry = parser_registry or default_parser_registry()
        self.chunker = chunker or SectionAwareChunker(
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
            min_chars=settings.chunk_min_chars,
        )
        self._write_lock = asyncio.Lock()

    def cleanup_tmp_dir(self) -> int:
        """Xóa sạch thư mục data/tmp/ khi khởi động server."""
        return cleanup_tmp_dir(self.settings.tmp_dir)

    @asynccontextmanager
    async def _acquire_write_lock(self, *, wait: bool = True) -> AsyncIterator[None]:
        if not wait and self._write_lock.locked():
            raise IngestBusyError("Đang có thao tác nạp/xóa khác, vui lòng thử lại sau.")
        async with self._write_lock:
            yield

    def _parse_and_chunk(
        self,
        file_path: Path,
        original_filename: str,
    ) -> tuple[CanonicalDocument, list[DocumentChunk]]:
        canonical_doc = self.parser_registry.parse(file_path, original_filename=original_filename)
        chunks = self.chunker.chunk(canonical_doc)
        return canonical_doc, chunks

    async def create_notebook(self, notebook_id: str, name: str) -> NotebookRecord:
        """Tạo notebook mới trong SQLite dưới khóa ghi."""
        async with self._acquire_write_lock(wait=True):
            return await self.notebook_repo.create(notebook_id, name)

    async def create_notebook_auto_slug(
        self,
        name: str,
        slugify_fn: Callable[[str], str],
    ) -> NotebookRecord:
        """Tự sinh notebook_id không trùng dưới khóa ghi rồi tạo notebook mới."""
        base_slug = slugify_fn(name)
        async with self._acquire_write_lock(wait=True):
            target_id = base_slug
            while await self.notebook_repo.exists(target_id):
                target_id = f"{base_slug}-{uuid4().hex[:4]}"
            return await self.notebook_repo.create(target_id, name)

    async def delete_notebook(self, notebook_id: str, *, wait_for_lock: bool = True) -> None:
        """Xóa workspace LightRAG (giữ anchor), thư mục uploads và bản ghi SQLite."""
        validate_notebook_id(notebook_id)
        async with self._acquire_write_lock(wait=wait_for_lock):
            if not await self.notebook_repo.exists(notebook_id):
                raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")

            await self.engine.delete_notebook(notebook_id)

            uploads_dir = self.settings.uploads_dir / notebook_id
            if uploads_dir.exists():
                shutil.rmtree(uploads_dir)

            await self.notebook_repo.delete(notebook_id)

    async def ingest_stream(
        self,
        notebook_id: str,
        filename: str,
        stream: AsyncIterator[bytes],
    ) -> IngestResult:
        """Nạp đồng bộ một luồng byte: chống trùng SHA-256/filename, parse, chunk, LightRAG."""
        validate_notebook_id(notebook_id)
        clean_filename = _sanitize_filename(filename)
        self.parser_registry.get_parser(clean_filename)
        ext = Path(clean_filename).suffix.lower()

        if not await self.notebook_repo.exists(notebook_id):
            raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        self.settings.tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.settings.tmp_dir / f"{uuid4().hex}{ext}"

        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            with tmp_path.open("wb") as handle:
                async for piece in stream:
                    if not piece:
                        continue
                    total_bytes += len(piece)
                    if total_bytes > max_bytes:
                        raise FileTooLargeError(
                            f"Tệp {clean_filename!r} vượt quá giới hạn "
                            f"{self.settings.max_upload_mb} MB."
                        )
                    hasher.update(piece)
                    handle.write(piece)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        if total_bytes == 0:
            tmp_path.unlink(missing_ok=True)
            raise EmptyDocumentError(f"Tệp {clean_filename!r} rỗng (0 byte).")

        sha256_hex = hasher.hexdigest()

        try:
            async with self._acquire_write_lock(wait=True):
                doc_id = ""
                dest_path: Path | None = None
                lightrag_attempted = False
                try:
                    if not await self.notebook_repo.exists(notebook_id):
                        raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")

                    existing_sha = await self.doc_repo.get_by_sha256(notebook_id, sha256_hex)
                    if existing_sha is not None:
                        return IngestResult(status="skipped", document=existing_sha)

                    existing_name = await self.doc_repo.get_by_filename(notebook_id, clean_filename)
                    if existing_name is not None:
                        raise DuplicateFilenameError(
                            f"Tệp {clean_filename!r} đã tồn tại trong notebook {notebook_id!r}. "
                            "Hãy xóa bản cũ trước khi tải lên lại."
                        )

                    canonical_doc, chunks = await asyncio.to_thread(
                        self._parse_and_chunk,
                        tmp_path,
                        clean_filename,
                    )
                    if not chunks:
                        raise EmptyDocumentError(
                            f"Tài liệu {clean_filename!r} không tạo ra chunk hợp lệ nào."
                        )

                    doc_id = uuid4().hex
                    file_label = f"{doc_id}{ext}"
                    dest_path = self.settings.uploads_dir / notebook_id / file_label

                    lightrag_attempted = True
                    await self.engine.insert_chunks(notebook_id, doc_id, file_label, chunks)

                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(tmp_path), str(dest_path))

                    record = await self.doc_repo.create(
                        doc_id=doc_id,
                        notebook_id=notebook_id,
                        filename=clean_filename,
                        sha256=sha256_hex,
                        page_count=canonical_doc.page_count,
                        chunk_count=len(chunks),
                    )
                    return IngestResult(status="created", document=record)
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    if dest_path is not None:
                        dest_path.unlink(missing_ok=True)
                    if lightrag_attempted and doc_id:
                        try:
                            await asyncio.shield(
                                self.engine.delete_document(
                                    notebook_id,
                                    doc_id,
                                    allow_not_found=True,
                                )
                            )
                        except Exception as cleanup_exc:  # noqa: BLE001
                            logger.warning(
                                "Không thể rollback tài liệu dở %s trong notebook %s: %s",
                                doc_id,
                                notebook_id,
                                cleanup_exc,
                            )
                    raise
        finally:
            tmp_path.unlink(missing_ok=True)

    async def ingest_bytes(
        self,
        notebook_id: str,
        filename: str,
        content: bytes,
    ) -> IngestResult:
        """Tiện ích nạp trực tiếp từ vùng nhớ bytes."""
        return await self.ingest_stream(notebook_id, filename, _iter_bytes_chunks(content))

    async def ingest_file(
        self,
        notebook_id: str,
        file_path: Path,
        *,
        filename: str | None = None,
    ) -> IngestResult:
        """Tiện ích nạp tài liệu từ một đường dẫn tệp cục bộ."""
        effective_name = filename or Path(file_path).name
        return await self.ingest_stream(
            notebook_id,
            effective_name,
            _iter_file_chunks(Path(file_path)),
        )

    async def delete_document(
        self,
        notebook_id: str,
        doc_id: str,
        *,
        wait_for_lock: bool = True,
    ) -> DocumentRecord:
        """Xóa tài liệu: adelete_by_doc_id thành công trước, rồi mới xóa SQLite và tệp."""
        validate_notebook_id(notebook_id)
        async with self._acquire_write_lock(wait=wait_for_lock):
            if not await self.notebook_repo.exists(notebook_id):
                raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")

            doc = await self.doc_repo.get(notebook_id, doc_id)
            if doc is None:
                raise DocumentNotFoundError(
                    f"Không tìm thấy tài liệu {doc_id!r} trong notebook {notebook_id!r}."
                )

            await self.engine.delete_document(notebook_id, doc_id, allow_not_found=False)

            await self.doc_repo.delete(notebook_id, doc_id)
            ext = Path(doc.filename).suffix.lower()
            upload_path = self.settings.uploads_dir / notebook_id / f"{doc_id}{ext}"
            upload_path.unlink(missing_ok=True)
            return doc
