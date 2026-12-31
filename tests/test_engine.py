"""Unit test offline cho LightRAGEngine với model và tokenizer giả."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mininotebook.config import Settings
from mininotebook.rag import LightRAGEngine, SimpleCharTokenizer
from mininotebook.schemas import DocumentChunk

EMBED_DIM = 128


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


def _deterministic_embed(texts: list[str], dim: int = EMBED_DIM) -> np.ndarray:
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = re.findall(r"\w+", text.lower()) or ["empty"]
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            matrix[row_idx, bucket] += sign
        norm = float(np.linalg.norm(matrix[row_idx]))
        if norm > 0.0:
            matrix[row_idx] /= norm
    return matrix


async def _fake_embed_func(
    texts: list[str],
    context: str = "document",
    **kwargs: Any,
) -> np.ndarray:
    _ = context, kwargs
    return _deterministic_embed(texts, EMBED_DIM)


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
                "high_level_keywords": ["Hệ thống Hải Đăng", "Kiến trúc"],
                "low_level_keywords": ["Hải Đăng", "Đà Nẵng", "PostgreSQL"],
            },
            ensure_ascii=False,
        )

    combined = f"{system_prompt or ''}\n{prompt}"
    if "<|#|>" in combined or "<|COMPLETE|>" in combined:
        lines = [
            "entity<|#|>Hệ thống Hải Đăng<|#|>system<|#|>Hệ thống truy xuất đồ thị tri thức nội bộ.",
            "entity<|#|>Đà Nẵng<|#|>location<|#|>Trung tâm dữ liệu đặt máy chủ Hải Đăng.",
            "entity<|#|>PostgreSQL<|#|>technology<|#|>Cơ sở dữ liệu lưu metadata tài liệu.",
            (
                "relation<|#|>Hệ thống Hải Đăng<|#|>Đà Nẵng<|#|>triển khai, vị trí<|#|>Hệ thống "
                "Hải Đăng được triển khai tại trung tâm dữ liệu Đà Nẵng."
            ),
            (
                "relation<|#|>Hệ thống Hải Đăng<|#|>PostgreSQL<|#|>sử dụng, lưu trữ<|#|>Hệ thống "
                "Hải Đăng sử dụng PostgreSQL để lưu trữ dữ liệu."
            ),
            "<|COMPLETE|>",
        ]
        return "\n".join(lines)

    return "Tóm tắt tiếng Việt ngắn cho thực thể và quan hệ của hệ thống Hải Đăng."


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            index=0,
            text=(
                "[Doc: Kiến trúc Hải Đăng | Section: Tổng quan]\n"
                "Hệ thống Hải Đăng được triển khai tại trung tâm dữ liệu Đà Nẵng "
                "và sử dụng cơ sở dữ liệu PostgreSQL để lưu trữ metadata."
            ),
            doc_title="Kiến trúc Hải Đăng",
            section_path="Tổng quan",
            page=None,
        ),
        DocumentChunk(
            index=1,
            text=(
                "[Doc: Kiến trúc Hải Đăng | Section: Bảo mật]\n"
                "Mọi truy cập tới Hệ thống Hải Đăng đều yêu cầu mã hóa TLS 1.3 "
                "và ghi nhật ký kiểm toán định kỳ."
            ),
            doc_title="Kiến trúc Hải Đăng",
            section_path="Bảo mật",
            page=None,
        ),
    ]


async def test_engine_insert_and_query_naive_vs_mix(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        assert not await engine.has_documents("nb_demo")

        await engine.insert_chunks("nb_demo", "doc_001", "doc_001.md", _sample_chunks())
        assert await engine.has_documents("nb_demo")

        naive_res = await engine.query_data(
            "nb_demo",
            "Hệ thống Hải Đăng triển khai ở đâu?",
            mode="naive",
        )
        assert naive_res.mode == "naive"
        assert naive_res.chunks
        assert naive_res.entities == []
        assert naive_res.relationships == []

        mix_res = await engine.query_data(
            "nb_demo",
            "Hệ thống Hải Đăng sử dụng cơ sở dữ liệu gì tại Đà Nẵng?",
            mode="mix",
        )
        assert mix_res.mode == "mix"
        assert mix_res.chunks
        assert mix_res.entities
        assert mix_res.relationships
    finally:
        await engine.close()


async def test_engine_insert_raises_when_embedding_fails(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)

    async def _failing_embed(
        texts: list[str],
        context: str = "document",
        **kwargs: Any,
    ) -> np.ndarray:
        _ = texts, context, kwargs
        raise RuntimeError("Giả lập lỗi embedding API")

    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_failing_embed,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        with pytest.raises(RuntimeError, match="không hoàn tất"):
            await engine.insert_chunks("nb_fail", "doc_bad", "doc_bad.md", _sample_chunks())
    finally:
        await engine.close()


async def test_engine_delete_document_and_not_found_behavior(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        await engine.insert_chunks("nb_del", "doc_001", "doc_001.md", _sample_chunks())
        assert await engine.has_documents("nb_del")

        await engine.delete_document("nb_del", "doc_001", allow_not_found=False)
        assert not await engine.has_documents("nb_del")

        with pytest.raises(RuntimeError, match="thất bại"):
            await engine.delete_document("nb_del", "doc_missing", allow_not_found=False)

        await engine.delete_document("nb_del", "doc_missing", allow_not_found=True)
    finally:
        await engine.close()


async def test_engine_delete_notebook_preserves_anchor_and_other_workspace(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        await engine.insert_chunks("nb_one", "doc_1", "doc_1.md", _sample_chunks())
        await engine.insert_chunks("nb_two", "doc_2", "doc_2.md", _sample_chunks())

        anchor_path = settings.lightrag_dir / "config_storage_anchor.json"
        anchor_existed = anchor_path.exists()
        if not anchor_existed:
            anchor_path.write_text("{}", encoding="utf-8")

        await engine.delete_notebook("nb_one")

        assert not (settings.lightrag_dir / "nb_one").exists()
        assert (settings.lightrag_dir / "nb_two").exists()
        assert anchor_path.exists()
        anchor_data = json.loads(anchor_path.read_text(encoding="utf-8"))
        assert "nb_one" not in anchor_data.get("members", [])
        assert "nb_two" in anchor_data.get("members", [])
        assert await engine.has_documents("nb_two")

        # Tạo lại notebook trùng ID nb_one và nạp tài liệu không bị lỗi ConfigurationIdentityError.
        await engine.insert_chunks("nb_one", "doc_1b", "doc_1b.md", _sample_chunks())
        assert await engine.has_documents("nb_one")
        anchor_after = json.loads(anchor_path.read_text(encoding="utf-8"))
        assert set(anchor_after.get("members", [])) == {"nb_one", "nb_two"}

        # Tự phục hồi nếu thư mục workspace bị xóa thủ công chỉ còn file .lock khi vẫn còn tên trong anchor.
        await engine.close()
        shutil.rmtree(settings.lightrag_dir / "nb_one")
        (settings.lightrag_dir / "nb_one").mkdir(parents=True)
        (settings.lightrag_dir / "nb_one" / ".lightrag_storage.lock").write_text(
            "12345\n",
            encoding="utf-8",
        )

        await engine.insert_chunks("nb_one", "doc_1c", "doc_1c.md", _sample_chunks())
        assert await engine.has_documents("nb_one")
    finally:
        await engine.close()


@pytest.mark.parametrize("bad_id", ["", "../evil", "UPPER", "has space", "-dash-start"])
async def test_engine_rejects_invalid_notebook_id(tmp_path: Path, bad_id: str) -> None:
    settings = _make_settings(tmp_path)
    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        with pytest.raises(ValueError, match="notebook_id"):
            await engine.get_or_create(bad_id)
        with pytest.raises(ValueError, match="notebook_id"):
            await engine.has_documents(bad_id)
        with pytest.raises(ValueError, match="notebook_id"):
            await engine.delete_notebook(bad_id)
    finally:
        await engine.close()


async def test_engine_batches_large_pdf_embeddings_under_rpm_budget(tmp_path: Path) -> None:
    """Nạp tài liệu lớn (~32 chunk, >250 thực thể/quan hệ) gom lô embedding <= 12 HTTP requests."""
    settings = _make_settings(tmp_path)
    embed_http_calls = 0

    async def _rpm_capped_embed(
        texts: list[str],
        context: str = "document",
        **kwargs: Any,
    ) -> np.ndarray:
        nonlocal embed_http_calls
        _ = context, kwargs
        embed_http_calls += max(1, (len(texts) + 49) // 50)
        if embed_http_calls > 15:
            raise RuntimeError(f"Quá nhiều request embedding nhỏ lẻ ({embed_http_calls} > 15 RPM)")
        return _deterministic_embed(texts, EMBED_DIM)

    async def _dense_pdf_llm(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[Any] | None = None,
        **kwargs: Any,
    ) -> str:
        _ = history_messages, kwargs
        combined = f"{system_prompt or ''}\n{prompt}"
        if "<|#|>" in combined or "<|COMPLETE|>" in combined:
            tag = hashlib.md5(prompt.encode("utf-8")).hexdigest()[:6]
            lines = [
                f"entity<|#|>Entity_{tag}_{j}<|#|>concept<|#|>Mô tả thực thể khoa học {j} của đoạn {tag}."
                for j in range(5)
            ]
            lines.extend(
                f"relation<|#|>Entity_{tag}_{j}<|#|>Entity_{tag}_{j + 1}<|#|>liên kết<|#|>Quan hệ {j} trong {tag}."
                for j in range(3)
            )
            lines.append("<|COMPLETE|>")
            return "\n".join(lines)
        return "Tóm tắt thực thể."

    chunks = [
        DocumentChunk(
            index=i,
            text=(
                f"[Doc: Paper | Section: Page {(i // 8) + 1} | p.{(i // 8) + 1}]\n"
                f"Scientific paragraph {i} about deep autoencoders and RBMs."
            ),
            doc_title="Paper",
            section_path=f"Page {(i // 8) + 1}",
            page=(i // 8) + 1,
        )
        for i in range(32)
    ]

    engine = LightRAGEngine(
        settings,
        llm_func=_dense_pdf_llm,
        embed_func=_rpm_capped_embed,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        await engine.insert_chunks("nb_pdf", "doc_paper", "doc_paper.pdf", chunks)
        assert await engine.has_documents("nb_pdf")
        assert embed_http_calls <= 12
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_get_notebook_graph_empty_and_populated(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )
    try:
        empty = await engine.get_notebook_graph("empty_graph_nb")
        assert empty.notebook_id == "empty_graph_nb"
        assert empty.entities == []
        assert empty.relationships == []
        assert empty.total_entities == 0
        assert empty.total_relationships == 0
        assert empty.truncated is False
        assert not (settings.lightrag_dir / "empty_graph_nb").exists()

        await engine.insert_chunks("graph_nb", "doc_1", "doc_1.md", _sample_chunks())
        full = await engine.get_notebook_graph("graph_nb")
        assert full.total_entities == 3
        assert full.total_relationships == 2
        assert full.truncated is False
        assert full.entities[0].name == "Hệ thống Hải Đăng"
        assert {e.name for e in full.entities} == {"Hệ thống Hải Đăng", "Đà Nẵng", "PostgreSQL"}
        assert len(full.relationships) == 2

        limited = await engine.get_notebook_graph("graph_nb", limit=1)
        assert len(limited.entities) == 1
        assert len(limited.relationships) == 1
        assert limited.total_entities == 3
        assert limited.total_relationships == 2
        assert limited.truncated is True
    finally:
        await engine.close()
