"""Unit test offline cho storage/, IngestService, chống trùng, rollback và xóa."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pymupdf
import pytest

from mininotebook.config import Settings
from mininotebook.ingestion import EmptyDocumentError, IngestionError
from mininotebook.rag import (
    DocumentNotFoundError,
    DuplicateFilenameError,
    FileTooLargeError,
    IngestService,
    LightRAGEngine,
    NotebookAlreadyExistsError,
    NotebookNotFoundError,
    SimpleCharTokenizer,
    cleanup_tmp_dir,
)
from mininotebook.schemas import GraphContext
from mininotebook.storage import (
    ChatHistoryRepository,
    Database,
    DocumentRepository,
    NotebookRepository,
)

EMBED_DIM = 128
DEJAVU_FONT = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="fake-test-key",
        data_dir=tmp_path / "data",
        embedding_dim=EMBED_DIM,
        cosine_threshold=0.05,
        entity_extract_max_gleaning=0,
        llm_max_async=1,
        embedding_max_async=1,
        **overrides,
    )


async def _fake_embed_func(
    texts: list[str],
    context: str = "document",
    **kwargs: Any,
) -> np.ndarray:
    _ = context, kwargs
    matrix = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    for idx, text in enumerate(texts):
        tokens = re.findall(r"\w+", text.lower()) or ["empty"]
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % EMBED_DIM
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            matrix[idx, bucket] += sign
        norm = float(np.linalg.norm(matrix[idx]))
        if norm > 0.0:
            matrix[idx] /= norm
    return matrix


async def _fake_llm_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[Any] | None = None,
    **kwargs: Any,
) -> str:
    _ = history_messages
    if kwargs.get("keyword_extraction") or kwargs.get("response_format") is not None:
        return json.dumps(
            {
                "high_level_keywords": ["Tài liệu nội bộ"],
                "low_level_keywords": ["Hải Đăng", "quy trình"],
            },
            ensure_ascii=False,
        )
    if "<|#|>" in f"{system_prompt or ''}\n{prompt}":
        return (
            "entity<|#|>Hải Đăng<|#|>system<|#|>Hệ thống quản lý tài liệu nội bộ.\n"
            "<|COMPLETE|>"
        )
    return "Tóm tắt ngắn."


def _create_vietnamese_pdf(path: Path, pages: list[str], title: str) -> Path:
    doc = pymupdf.open()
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
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 780), text, fontsize=12)
    doc.save(path)
    doc.close()
    return path


async def _build_stack(tmp_path: Path, **setting_overrides: Any) -> tuple[
    Settings,
    Database,
    NotebookRepository,
    DocumentRepository,
    ChatHistoryRepository,
    LightRAGEngine,
    IngestService,
]:
    settings = _make_settings(tmp_path, **setting_overrides)
    db = Database(settings.db_path)
    await db.initialize()
    nb_repo = NotebookRepository(db)
    doc_repo = DocumentRepository(db)
    chat_repo = ChatHistoryRepository(db)
    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )
    ingest = IngestService(settings, engine, nb_repo, doc_repo)
    return settings, db, nb_repo, doc_repo, chat_repo, engine, ingest


def test_cleanup_tmp_dir_removes_files_and_subdirs(tmp_path: Path) -> None:
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(parents=True)
    (tmp_dir / "orphan.md").write_text("stale", encoding="utf-8")
    nested = tmp_dir / "nested_dir"
    nested.mkdir()
    (nested / "inner.txt").write_text("stale", encoding="utf-8")

    removed = cleanup_tmp_dir(tmp_dir)
    assert removed == 2
    assert list(tmp_dir.iterdir()) == []


async def test_ingest_lifecycle_md_txt_pdf_and_notebook_counts(tmp_path: Path) -> None:
    settings, db, nb_repo, doc_repo, _chat_repo, engine, ingest = await _build_stack(tmp_path)
    try:
        nb = await ingest.create_notebook("du_an_hai_dang", "Dự án Hải Đăng")
        assert nb.document_count == 0

        with pytest.raises(NotebookAlreadyExistsError):
            await ingest.create_notebook("du_an_hai_dang", "Trùng ID")

        md_bytes = (
            "# Kiến trúc Hải Đăng\n\n"
            "Hệ thống Hải Đăng chạy trên máy chủ nội bộ tại Đà Nẵng và sao lưu mỗi đêm.\n"
        ).encode()
        txt_bytes = (
            "Biên bản họp kỹ thuật ngày 25/12: nhóm thống nhất giữ nguyên cấu hình LightRAG.\n"
        ).encode()
        pdf_path = _create_vietnamese_pdf(
            tmp_path / "quy_che.pdf",
            [
                (
                    "Chương 1: Quy chế bảo mật tài liệu\n\n"
                    "Mọi tài liệu kỹ thuật thuộc dự án Hải Đăng phải được phân loại rõ ràng "
                    "trước khi nạp vào kho tri thức phục vụ tra cứu nội bộ."
                ),
                (
                    "Chương 2: Lưu trữ và kiểm soát\n\n"
                    "Bản sao lưu dữ liệu được lưu trữ định kỳ hằng đêm nhằm đảm bảo khả năng "
                    "khôi phục nhanh chóng khi xảy ra sự cố hệ thống."
                ),
            ],
            title="Quy chế Hải Đăng",
        )

        res_md = await ingest.ingest_bytes("du_an_hai_dang", "kien_truc.md", md_bytes)
        res_txt = await ingest.ingest_bytes("du_an_hai_dang", "bien_ban.txt", txt_bytes)
        res_pdf = await ingest.ingest_file("du_an_hai_dang", pdf_path)

        assert res_md.status == "created"
        assert res_txt.status == "created"
        assert res_pdf.status == "created"

        assert res_md.document.page_count is None
        assert res_txt.document.page_count is None
        assert res_pdf.document.page_count == 2
        assert res_md.document.chunk_count >= 1
        assert res_txt.document.chunk_count >= 1
        assert res_pdf.document.chunk_count >= 2

        for res, ext in [(res_md, ".md"), (res_txt, ".txt"), (res_pdf, ".pdf")]:
            stored_file = settings.uploads_dir / "du_an_hai_dang" / f"{res.document.doc_id}{ext}"
            assert stored_file.exists()

        assert list(settings.tmp_dir.iterdir()) == []

        nb_after = await nb_repo.get("du_an_hai_dang")
        assert nb_after is not None
        assert nb_after.document_count == 3
        docs = await doc_repo.list_by_notebook("du_an_hai_dang")
        assert [d.filename for d in docs] == ["kien_truc.md", "bien_ban.txt", "quy_che.pdf"]
    finally:
        await engine.close()
        await db.close()


async def test_ingest_duplicate_sha256_skipped_and_duplicate_filename_conflict(
    tmp_path: Path,
) -> None:
    settings, db, _nb_repo, doc_repo, _chat_repo, engine, ingest = await _build_stack(tmp_path)
    try:
        await ingest.create_notebook("nb_dup", "Chống trùng")
        content_v1 = "# Tài liệu A\n\nNội dung phiên bản một rất rõ ràng.\n".encode()
        content_v2 = "# Tài liệu A\n\nNội dung phiên bản hai đã được cập nhật.\n".encode()

        first = await ingest.ingest_bytes("nb_dup", "tai_lieu.md", content_v1)
        assert first.status == "created"

        # Trùng SHA-256 (kể cả khác tên tệp) -> trả skipped kèm doc_id cũ.
        dup_sha = await ingest.ingest_bytes("nb_dup", "ban_sao.md", content_v1)
        assert dup_sha.status == "skipped"
        assert dup_sha.document.doc_id == first.document.doc_id

        # Khác nội dung nhưng trùng tên tệp -> ném DuplicateFilenameError (409).
        with pytest.raises(DuplicateFilenameError):
            await ingest.ingest_bytes("nb_dup", "tai_lieu.md", content_v2)

        assert await doc_repo.count_by_notebook("nb_dup") == 1
        assert list(settings.tmp_dir.iterdir()) == []
    finally:
        await engine.close()
        await db.close()


async def test_ingest_validation_errors(tmp_path: Path) -> None:
    settings, db, _nb_repo, _doc_repo, _chat_repo, engine, ingest = await _build_stack(
        tmp_path,
        max_upload_mb=1,
    )
    try:
        await ingest.create_notebook("nb_val", "Kiểm tra đầu vào")

        with pytest.raises(NotebookNotFoundError):
            await ingest.ingest_bytes("missing_nb", "note.md", b"# Hello\n\nBody text.")

        with pytest.raises(IngestionError):
            await ingest.ingest_bytes("nb_val", "legacy.docx", b"binary")

        with pytest.raises(EmptyDocumentError):
            await ingest.ingest_bytes("nb_val", "empty.txt", b"")

        oversized = b"a" * (1024 * 1024 + 16)
        with pytest.raises(FileTooLargeError):
            await ingest.ingest_bytes("nb_val", "big.txt", oversized)

        if settings.tmp_dir.exists():
            assert list(settings.tmp_dir.iterdir()) == []
    finally:
        await engine.close()
        await db.close()


async def test_ingest_failure_triggers_rollback_and_cleans_files(tmp_path: Path) -> None:
    settings, db, _nb_repo, doc_repo, _chat_repo, engine, ingest = await _build_stack(tmp_path)
    try:
        await ingest.create_notebook("nb_rb", "Rollback")
        lock_held_during_rollback: list[bool] = []

        async def _delete_spy(
            notebook_id: str,
            doc_id: str,
            *,
            allow_not_found: bool = False,
        ) -> None:
            _ = notebook_id, doc_id, allow_not_found
            lock_held_during_rollback.append(ingest._write_lock.locked())

        insert_mock = AsyncMock(side_effect=RuntimeError("LightRAG boom"))
        delete_mock = AsyncMock(side_effect=_delete_spy)
        engine.insert_chunks = insert_mock  # type: ignore[method-assign]
        engine.delete_document = delete_mock  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="LightRAG boom"):
            await ingest.ingest_bytes(
                "nb_rb",
                "broken.md",
                "# Lỗi\n\nNội dung gây lỗi khi nạp vào LightRAG.".encode(),
            )

        assert insert_mock.await_count == 1
        assert delete_mock.await_count == 1
        assert lock_held_during_rollback == [True]
        assert not ingest._write_lock.locked()
        args, kwargs = delete_mock.await_args
        assert args[0] == "nb_rb"
        assert kwargs.get("allow_not_found") is True
        assert await doc_repo.count_by_notebook("nb_rb") == 0
        assert list(settings.tmp_dir.iterdir()) == []
        nb_uploads = settings.uploads_dir / "nb_rb"
        assert not nb_uploads.exists() or list(nb_uploads.iterdir()) == []
    finally:
        await engine.close()
        await db.close()


async def test_delete_document_order_and_reupload_same_filename(tmp_path: Path) -> None:
    settings, db, _nb_repo, doc_repo, _chat_repo, engine, ingest = await _build_stack(tmp_path)
    try:
        await ingest.create_notebook("nb_rm", "Xóa tài liệu")
        v1 = await ingest.ingest_bytes(
            "nb_rm",
            "policy.md",
            "# Chính sách\n\nPhiên bản 1 của chính sách bảo mật Hải Đăng.".encode(),
        )
        doc_id = v1.document.doc_id
        upload_file = settings.uploads_dir / "nb_rm" / f"{doc_id}.md"
        assert upload_file.exists()

        # Khi engine.delete_document lỗi -> giữ nguyên bản ghi SQLite và tệp vật lý.
        original_delete = engine.delete_document
        engine.delete_document = AsyncMock(side_effect=RuntimeError("delete failed"))  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="delete failed"):
            await ingest.delete_document("nb_rm", doc_id)
        assert await doc_repo.get("nb_rm", doc_id) is not None
        assert upload_file.exists()

        # Khi xóa thành công -> gỡ cả SQLite lẫn tệp, sau đó cho phép nạp lại cùng tên.
        engine.delete_document = original_delete  # type: ignore[method-assign]
        deleted = await ingest.delete_document("nb_rm", doc_id)
        assert deleted.doc_id == doc_id
        assert await doc_repo.get("nb_rm", doc_id) is None
        assert not upload_file.exists()

        with pytest.raises(DocumentNotFoundError):
            await ingest.delete_document("nb_rm", doc_id)

        v2 = await ingest.ingest_bytes(
            "nb_rm",
            "policy.md",
            "# Chính sách\n\nPhiên bản 2 của chính sách bảo mật Hải Đăng.".encode(),
        )
        assert v2.status == "created"
        assert v2.document.doc_id != doc_id
    finally:
        await engine.close()
        await db.close()


async def test_delete_notebook_cleans_workspace_uploads_and_cascades_sqlite(
    tmp_path: Path,
) -> None:
    settings, db, nb_repo, doc_repo, chat_repo, engine, ingest = await _build_stack(tmp_path)
    try:
        await ingest.create_notebook("nb_gone", "Sắp xóa")
        await ingest.ingest_bytes(
            "nb_gone",
            "note.md",
            "# Ghi chú\n\nThông tin dự án Hải Đăng cần xóa sạch.".encode(),
        )
        await chat_repo.add_turn(
            notebook_id="nb_gone",
            question="Hải Đăng là gì?",
            rewritten_question="Hải Đăng là gì?",
            answer="Hệ thống nội bộ.",
            mode="mix",
            citations=[],
            graph=GraphContext(),
            abstained=False,
        )

        anchor_path = settings.lightrag_dir / "config_storage_anchor.json"
        if not anchor_path.exists():
            anchor_path.write_text("{}", encoding="utf-8")

        assert (settings.lightrag_dir / "nb_gone").exists()
        assert (settings.uploads_dir / "nb_gone").exists()
        assert await doc_repo.count_by_notebook("nb_gone") == 1
        assert len(await chat_repo.list_by_notebook("nb_gone")) == 1

        await ingest.delete_notebook("nb_gone")

        assert not (settings.lightrag_dir / "nb_gone").exists()
        assert anchor_path.exists()
        assert not (settings.uploads_dir / "nb_gone").exists()
        assert await nb_repo.get("nb_gone") is None
        assert await doc_repo.count_by_notebook("nb_gone") == 0
        assert await chat_repo.list_by_notebook("nb_gone") == []
    finally:
        await engine.close()
        await db.close()
