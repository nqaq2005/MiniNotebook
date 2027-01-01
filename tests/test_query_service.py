"""Unit test offline cho QueryService tích hợp SQLite, lịch sử, trích dẫn và NOT_FOUND."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest

from mininotebook.config import Settings
from mininotebook.rag import (
    IngestService,
    LightRAGEngine,
    NotebookNotFoundError,
    QueryService,
    SimpleCharTokenizer,
)
from mininotebook.rag.prompts import (
    EMPTY_NOTEBOOK_MESSAGE,
    NO_RELEVANT_CHUNKS_MESSAGE,
    NOT_FOUND_ABSTAIN_MESSAGE,
)
from mininotebook.schemas import GraphContext, RetrievalData
from mininotebook.storage import (
    ChatHistoryRepository,
    Database,
    DocumentRepository,
    NotebookRepository,
)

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
                "high_level_keywords": ["Hệ thống Hải Đăng"],
                "low_level_keywords": ["Hải Đăng", "Đà Nẵng"],
            },
            ensure_ascii=False,
        )
    if "<|#|>" in f"{system_prompt or ''}\n{prompt}":
        return (
            "entity<|#|>Hệ thống Hải Đăng<|#|>system<|#|>Hệ thống truy xuất tri thức.\n"
            "entity<|#|>Đà Nẵng<|#|>location<|#|>Trung tâm dữ liệu đặt Hải Đăng.\n"
            "relation<|#|>Hệ thống Hải Đăng<|#|>Đà Nẵng<|#|>vận hành tại<|#|>Vận hành tại Đà Nẵng.\n"
            "<|COMPLETE|>"
        )
    return "Tóm tắt ngắn."


def _stream_from_parts(parts: list[str]):
    async def _fn(prompt: str, system_prompt: str) -> AsyncIterator[str]:
        _ = prompt, system_prompt
        for part in parts:
            yield part

    return _fn


async def _build_full_stack(
    tmp_path: Path,
    *,
    rewrite_fn: Any = None,
    stream_fn: Any = None,
    **setting_overrides: Any,
) -> tuple[
    Database,
    NotebookRepository,
    DocumentRepository,
    ChatHistoryRepository,
    LightRAGEngine,
    IngestService,
    QueryService,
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
    query = QueryService(
        settings,
        engine,
        notebook_repo=nb_repo,
        doc_repo=doc_repo,
        chat_repo=chat_repo,
        rewrite_llm_fn=rewrite_fn,
        answer_stream_fn=stream_fn,
    )
    return db, nb_repo, doc_repo, chat_repo, engine, ingest, query


async def test_query_missing_notebook_raises(tmp_path: Path) -> None:
    db, _nb_repo, _doc_repo, _chat_repo, engine, _ingest, query = await _build_full_stack(tmp_path)
    try:
        with pytest.raises(NotebookNotFoundError):
            await query.ask("khong_ton_tai", "Câu hỏi bất kỳ?")
    finally:
        await engine.close()
        await db.close()


async def test_query_empty_notebook_abstains_without_llm_or_history(tmp_path: Path) -> None:
    rewrite_mock = AsyncMock(return_value="rewritten")
    stream_calls = 0

    async def _stream_spy(prompt: str, system_prompt: str) -> AsyncIterator[str]:
        nonlocal stream_calls
        _ = prompt, system_prompt
        stream_calls += 1
        yield "should not run"

    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(
        tmp_path,
        rewrite_fn=rewrite_mock,
        stream_fn=_stream_spy,
    )
    try:
        await ingest.create_notebook("nb_empty", "Rỗng")
        result = await query.ask("nb_empty", "Có tài liệu nào không?")

        assert result.abstained is True
        assert result.answer == EMPTY_NOTEBOOK_MESSAGE
        assert result.turn_id is None
        assert rewrite_mock.await_count == 0
        assert stream_calls == 0
        assert await chat_repo.list_by_notebook("nb_empty") == []
    finally:
        await engine.close()
        await db.close()


async def test_query_zero_chunks_abstains_and_persists_turn(tmp_path: Path) -> None:
    stream_calls = 0

    async def _stream_spy(prompt: str, system_prompt: str) -> AsyncIterator[str]:
        nonlocal stream_calls
        _ = prompt, system_prompt
        stream_calls += 1
        yield "should not run"

    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(
        tmp_path,
        stream_fn=_stream_spy,
    )
    try:
        await ingest.create_notebook("nb_nochunk", "Không chunk")
        await ingest.ingest_bytes(
            "nb_nochunk",
            "doc.md",
            "# Chủ đề\n\nHệ thống Hải Đăng đặt tại Đà Nẵng.".encode(),
        )
        engine.query_data = AsyncMock(return_value=RetrievalData(mode="mix"))  # type: ignore[method-assign]

        result = await query.ask("nb_nochunk", "Câu hỏi ngoài phạm vi?")
        assert result.abstained is True
        assert result.answer == NO_RELEVANT_CHUNKS_MESSAGE
        assert result.turn_id is not None
        assert stream_calls == 0

        turns = await chat_repo.list_by_notebook("nb_nochunk")
        assert len(turns) == 1
        assert turns[0].turn_id == result.turn_id
        assert turns[0].abstained is True
    finally:
        await engine.close()
        await db.close()


async def test_query_resolves_original_filename_reconciles_citations_and_persists(
    tmp_path: Path,
) -> None:
    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(
        tmp_path,
        stream_fn=_stream_from_parts(
            [
                "Hệ thống Hải Đăng vận hành tại Đà Nẵng [S1, S99].",
            ]
        ),
    )
    try:
        await ingest.create_notebook("nb_e2e", "Tích hợp")
        ingested = await ingest.ingest_bytes(
            "nb_e2e",
            "kien_truc_that.md",
            (
                "# Tổng quan\n\n"
                "Hệ thống Hải Đăng được triển khai tại trung tâm dữ liệu Đà Nẵng.\n"
            ).encode(),
        )

        result = await query.ask("nb_e2e", "Hệ thống Hải Đăng đặt ở đâu?", mode="mix")

        assert result.abstained is False
        assert result.turn_id is not None
        assert "[S1]" in result.answer
        assert "[S99]" not in result.answer
        assert len(result.citations) == 1
        citation = result.citations[0]
        assert citation.filename == "kien_truc_that.md"
        assert ingested.document.doc_id not in citation.filename
        assert citation.section == "Tổng quan"
        assert citation.cited_in_answer is True
        assert result.graph.entities

        turns = await chat_repo.list_by_notebook("nb_e2e")
        assert len(turns) == 1
        assert turns[0].turn_id == result.turn_id
        assert turns[0].citations[0].filename == "kien_truc_that.md"
        assert turns[0].abstained is False
    finally:
        await engine.close()
        await db.close()


async def test_query_auto_loads_history_with_limit_and_rewrites(tmp_path: Path) -> None:
    captured_prompts: list[str] = []

    async def _rewrite_fn(prompt: str, system_prompt: str) -> str:
        _ = system_prompt
        captured_prompts.append(prompt)
        return "Hệ thống Hải Đăng đặt ở Đà Nẵng phải không?"

    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(
        tmp_path,
        rewrite_fn=_rewrite_fn,
        stream_fn=_stream_from_parts(["Đúng vậy [S1]."]),
        history_turns=2,
    )
    try:
        await ingest.create_notebook("nb_hist", "Lịch sử")
        await ingest.ingest_bytes(
            "nb_hist",
            "guide.md",
            "# Vị trí\n\nHệ thống Hải Đăng đặt tại Đà Nẵng.".encode(),
        )

        for idx in range(1, 5):
            await chat_repo.add_turn(
                notebook_id="nb_hist",
                question=f"Câu hỏi cũ {idx}",
                rewritten_question=f"Câu hỏi cũ {idx}",
                answer=f"Trả lời cũ {idx}",
                mode="mix",
                citations=[],
                graph=GraphContext(),
                abstained=False,
            )

        result = await query.ask("nb_hist", "Nó đặt ở đâu?")
        assert result.question == "Nó đặt ở đâu?"
        assert result.rewritten_question == "Hệ thống Hải Đăng đặt ở Đà Nẵng phải không?"
        assert len(captured_prompts) == 1
        prompt_used = captured_prompts[0]
        assert "Câu hỏi cũ 1" not in prompt_used
        assert "Câu hỏi cũ 2" not in prompt_used
        assert "Câu hỏi cũ 3" in prompt_used
        assert "Câu hỏi cũ 4" in prompt_used
        assert prompt_used.index("Câu hỏi cũ 3") < prompt_used.index("Câu hỏi cũ 4")

        all_turns = await chat_repo.list_by_notebook("nb_hist")
        assert len(all_turns) == 5
        assert all_turns[-1].question == "Nó đặt ở đâu?"
        assert all_turns[-1].rewritten_question == "Hệ thống Hải Đăng đặt ở Đà Nẵng phải không?"
    finally:
        await engine.close()
        await db.close()


async def test_query_stream_buffers_not_found_without_leaking_tokens(tmp_path: Path) -> None:
    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(
        tmp_path,
        stream_fn=_stream_from_parts(["  `", "NOT", "_FO", "UND", ".`  "]),
    )
    try:
        await ingest.create_notebook("nb_nf", "Không tìm thấy")
        await ingest.ingest_bytes(
            "nb_nf",
            "doc.md",
            "# Dữ liệu\n\nHệ thống Hải Đăng vận hành tại Đà Nẵng.".encode(),
        )

        events = [event async for event in query.ask_stream("nb_nf", "Giá cổ phiếu hôm nay?")]
        tokens = [e.data["text"] for e in events if e.event == "token"]
        done_event = next(e for e in events if e.event == "done")

        assert tokens == [NOT_FOUND_ABSTAIN_MESSAGE]
        assert not any("NOT_FOUND" in tok or tok == "NOT" for tok in tokens)
        assert done_event.data["abstained"] is True
        assert done_event.data["citations"] == []
        assert done_event.data["turn_id"] is not None

        turns = await chat_repo.list_by_notebook("nb_nf")
        assert len(turns) == 1
        assert turns[0].abstained is True
        assert turns[0].citations == []
    finally:
        await engine.close()
        await db.close()


async def test_query_clear_history_is_scoped_to_notebook(tmp_path: Path) -> None:
    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(tmp_path)
    try:
        await ingest.create_notebook("nb_a", "Notebook A")
        await ingest.create_notebook("nb_b", "Notebook B")

        for nb_id in ("nb_a", "nb_b"):
            await chat_repo.add_turn(
                notebook_id=nb_id,
                question="Hỏi",
                rewritten_question="Hỏi",
                answer="Đáp",
                mode="mix",
                citations=[],
                graph=GraphContext(),
                abstained=False,
            )

        deleted = await query.clear_history("nb_a")
        assert deleted == 1
        assert await chat_repo.list_by_notebook("nb_a") == []
        assert len(await chat_repo.list_by_notebook("nb_b")) == 1

        with pytest.raises(NotebookNotFoundError):
            await query.clear_history("nb_missing")
    finally:
        await engine.close()
        await db.close()


async def test_query_persists_uncited_sources_skips_abstained_in_rewrite_and_handles_short_query(
    tmp_path: Path,
) -> None:
    rewrite_calls: list[str] = []

    async def _rewrite_spy(prompt: str, system_prompt: str) -> str:
        _ = system_prompt
        rewrite_calls.append(prompt)
        return "Hệ thống Hải Đăng dùng giao thức bảo mật gì?"

    db, _nb_repo, _doc_repo, chat_repo, engine, ingest, query = await _build_full_stack(
        tmp_path,
        rewrite_fn=_rewrite_spy,
        stream_fn=_stream_from_parts(
            ["NOT_FOUND", ".\nTài liệu không đề cập đến giá vàng hôm nay."]
        ),
        history_turns=2,
    )
    try:
        await ingest.create_notebook("nb_sync", "Đồng bộ")
        await ingest.ingest_bytes(
            "nb_sync",
            "doc_a.md",
            "# Tổng quan\n\nHệ thống Hải Đăng tích hợp AI đặt tại Đà Nẵng.\n".encode(),
        )
        await ingest.ingest_bytes(
            "nb_sync",
            "doc_b.md",
            "# Bảo mật\n\nHệ thống Hải Đăng tích hợp AI dùng mã hóa TLS 1.3.\n".encode(),
        )

        # 1. Câu hỏi từ chối dạng NOT_FOUND kèm giải thích -> không lộ NOT_FOUND, sources=[]
        events = [e async for e in query.ask_stream("nb_sync", "Giá vàng hôm nay?")]
        tokens = [e.data["text"] for e in events if e.event == "token"]
        assert tokens == [NOT_FOUND_ABSTAIN_MESSAGE]
        abstained_turns = await chat_repo.list_by_notebook("nb_sync")
        assert len(abstained_turns) == 1
        assert abstained_turns[0].abstained is True
        assert abstained_turns[0].sources == []
        assert abstained_turns[0].citations == []

        # 2. Lượt kế tiếp không gọi rewrite vì lượt trước có abstained=True.
        query._answer_stream_fn = _stream_from_parts(["Đặt tại Đà Nẵng [S1]."])
        ans1 = await query.ask("nb_sync", "AI", mode="mix")
        assert rewrite_calls == []
        assert ans1.abstained is False
        assert len(ans1.sources) >= 2
        assert len(ans1.citations) == 1

        # Reload từ SQLite vẫn giữ nguyên đầy đủ danh sách sources (cả cited lẫn uncited).
        saved_turns = await chat_repo.list_by_notebook("nb_sync")
        assert len(saved_turns) == 2
        assert len(saved_turns[1].sources) == len(ans1.sources)
        assert len(saved_turns[1].citations) == 1
        assert sum(1 for s in saved_turns[1].sources if s.cited_in_answer) == 1

        # 3. Thêm 1 lượt abstained xen giữa -> lượt thứ 4 vẫn thấy lượt hợp lệ trước đó và bỏ qua cả 2 lượt abstained.
        query._answer_stream_fn = _stream_from_parts(["NOT_FOUND"])
        await query.ask("nb_sync", "Thời tiết ngày mai?", mode="mix")
        assert len(rewrite_calls) == 1

        query._answer_stream_fn = _stream_from_parts(["Dùng TLS 1.3 [S1]."])
        await query.ask("nb_sync", "Còn bảo mật thì sao?", mode="mix")
        assert len(rewrite_calls) == 2
        assert "Đặt tại Đà Nẵng [S1]." in rewrite_calls[-1]
        assert "Giá vàng hôm nay?" not in rewrite_calls[-1]
        assert "Thời tiết ngày mai?" not in rewrite_calls[-1]

        # 4. Câu hỏi quá ngắn hoặc chỉ toàn dấu câu bị từ chối bằng ValueError.
        for bad_q in ("?", "???", "x"):
            with pytest.raises(ValueError):
                await query.ask("nb_sync", bad_q)
    finally:
        await engine.close()
        await db.close()


async def test_database_migrates_legacy_chat_turns_without_sources_json(tmp_path: Path) -> None:
    import aiosqlite

    db_file = tmp_path / "legacy.db"
    conn = await aiosqlite.connect(db_file)
    try:
        await conn.executescript(
            """
            CREATE TABLE notebooks (
                notebook_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE chat_turns (
                turn_id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL,
                question TEXT NOT NULL,
                rewritten_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                mode TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                graph_json TEXT NOT NULL,
                abstained INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO notebooks VALUES ('legacy_nb', 'Legacy', '2026-01-01T00:00:00+00:00');
            INSERT INTO chat_turns VALUES (
                't1', 'legacy_nb', 'Hỏi cũ', 'Hỏi cũ', 'Đáp cũ [S1]', 'mix',
                '[{"source_id":"S1","index":1,"filename":"a.md","doc_title":"A","section":"Tổng quan","page":null,"file_path":"a.md","snippet":"Nội dung","cited_in_answer":true}]',
                '{"entities":[],"relationships":[]}', 0, '2026-01-01T00:00:01+00:00'
            );
            """
        )
        await conn.commit()
    finally:
        await conn.close()

    db = Database(db_file)
    await db.initialize()
    repo = ChatHistoryRepository(db)
    turns = await repo.list_by_notebook("legacy_nb")
    assert len(turns) == 1
    assert len(turns[0].citations) == 1
    assert len(turns[0].sources) == 1
    assert turns[0].sources[0].source_id == "S1"
