"""Kiểm thử offline toàn bộ FastAPI REST + SSE API bằng TestClient và model giả."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mininotebook.api import create_app
from mininotebook.config import PROJECT_ROOT, Settings
from mininotebook.models.llm import DEFAULT_LLM_TIMEOUT_MS
from mininotebook.rag import LightRAGEngine, SimpleCharTokenizer
from mininotebook.rag.prompts import EMPTY_NOTEBOOK_MESSAGE, NOT_FOUND_ABSTAIN_MESSAGE

EMBED_DIM = 128


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="fake-secret-do-not-leak",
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
            "entity<|#|>Hệ thống Hải Đăng<|#|>system<|#|>Hệ thống truy xuất đồ thị tri thức.\n"
            "entity<|#|>Đà Nẵng<|#|>location<|#|>Trung tâm dữ liệu đặt máy chủ Hải Đăng.\n"
            "relation<|#|>Hệ thống Hải Đăng<|#|>Đà Nẵng<|#|>vận hành tại<|#|>Vận hành tại Đà Nẵng.\n"
            "<|COMPLETE|>"
        )
    return "Tóm tắt ngắn."


def _make_engine(settings: Settings) -> LightRAGEngine:
    return LightRAGEngine(
        settings,
        llm_func=_fake_llm_func,
        embed_func=_fake_embed_func,
        tokenizer=SimpleCharTokenizer(),
    )


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    normalized = body.replace("\r\n", "\n")
    for raw_frame in normalized.split("\n\n"):
        frame = raw_frame.strip()
        if not frame:
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _stream_from_parts(parts: list[str]):
    async def _fn(prompt: str, system_prompt: str) -> AsyncIterator[str]:
        _ = prompt, system_prompt
        for part in parts:
            yield part

    return _fn


def test_healthz_static_assets_and_startup_tmp_cleanup(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    settings.tmp_dir.mkdir(parents=True, exist_ok=True)
    stale_file = settings.tmp_dir / "stale.tmp"
    stale_file.write_text("leftover", encoding="utf-8")

    app = create_app(settings=settings, engine=_make_engine(settings))
    with TestClient(app) as client:
        assert not stale_file.exists()
        assert list(settings.tmp_dir.iterdir()) == []

        health = client.get("/healthz")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["api_key_configured"] is True
        assert "fake-secret-do-not-leak" not in health.text

        index = client.get("/")
        assert index.status_code == 200
        assert "<title>MiniNotebook</title>" in index.text
        assert index.headers.get("cache-control") == "no-cache"

        css = client.get("/static/css/styles.css")
        assert css.status_code == 200
        js = client.get("/static/js/app.js")
        assert js.status_code == 200
        assert js.headers.get("cache-control") == "no-cache"

        favicon = client.get("/static/img/favicon.svg")
        assert favicon.status_code == 200
        logo_mark = client.get("/static/img/logo-mark.svg")
        assert logo_mark.status_code == 200


def test_notebooks_api_crud_slug_and_errors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, engine=_make_engine(settings))
    with TestClient(app) as client:
        assert client.get("/api/notebooks").json() == {"notebooks": []}

        created = client.post(
            "/api/notebooks",
            json={"notebook_id": "nb_test", "name": "Thử nghiệm"},
        )
        assert created.status_code == 201
        assert created.json()["notebook_id"] == "nb_test"
        assert created.json()["document_count"] == 0

        dup = client.post(
            "/api/notebooks",
            json={"notebook_id": "nb_test", "name": "Trùng ID"},
        )
        assert dup.status_code == 409

        bad = client.post(
            "/api/notebooks",
            json={"notebook_id": "../bad", "name": "Sai ID"},
        )
        assert bad.status_code == 400

        auto_slug = client.post(
            "/api/notebooks",
            json={"name": "Đồ án Tốt nghiệp"},
        )
        assert auto_slug.status_code == 201
        assert auto_slug.json()["notebook_id"] == "do-an-tot-nghiep"

        assert client.delete("/api/notebooks/khong_ton_tai").status_code == 404

        deleted = client.delete("/api/notebooks/nb_test")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        remaining = client.get("/api/notebooks").json()["notebooks"]
        assert [nb["notebook_id"] for nb in remaining] == ["do-an-tot-nghiep"]


def test_documents_api_upload_201_200_409_400_413_and_delete(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, max_upload_mb=1)
    app = create_app(settings=settings, engine=_make_engine(settings))
    with TestClient(app) as client:
        assert client.post("/api/notebooks", json={"notebook_id": "docs_nb", "name": "Tài liệu"}).status_code == 201

        content_v1 = (
            "# Kiến trúc Hải Đăng\n\n"
            "Hệ thống Hải Đăng đặt tại trung tâm dữ liệu Đà Nẵng.\n"
        ).encode()
        content_v2 = (
            "# Kiến trúc Hải Đăng\n\n"
            "Phiên bản cập nhật của tài liệu kiến trúc Hải Đăng.\n"
        ).encode()

        res_201 = client.post(
            "/api/notebooks/docs_nb/documents",
            files={"file": ("kien_truc.md", content_v1, "text/markdown")},
        )
        assert res_201.status_code == 201
        created_doc = res_201.json()
        assert created_doc["status"] == "created"
        doc_id = created_doc["document"]["doc_id"]

        res_200 = client.post(
            "/api/notebooks/docs_nb/documents",
            files={"file": ("ban_sao.md", content_v1, "text/markdown")},
        )
        assert res_200.status_code == 200
        assert res_200.json()["status"] == "skipped"
        assert res_200.json()["document"]["doc_id"] == doc_id

        res_409 = client.post(
            "/api/notebooks/docs_nb/documents",
            files={"file": ("kien_truc.md", content_v2, "text/markdown")},
        )
        assert res_409.status_code == 409

        res_400 = client.post(
            "/api/notebooks/docs_nb/documents",
            files={"file": ("legacy.docx", b"binary", "application/octet-stream")},
        )
        assert res_400.status_code == 400

        oversized = b"x" * (1024 * 1024 + 32)
        res_413 = client.post(
            "/api/notebooks/docs_nb/documents",
            files={"file": ("huge.txt", oversized, "text/plain")},
        )
        assert res_413.status_code == 413

        listing = client.get("/api/notebooks/docs_nb/documents")
        assert listing.status_code == 200
        assert len(listing.json()["documents"]) == 1
        assert listing.json()["documents"][0]["filename"] == "kien_truc.md"

        del_ok = client.delete(f"/api/notebooks/docs_nb/documents/{doc_id}")
        assert del_ok.status_code == 200
        assert del_ok.json()["deleted"] is True

        del_again = client.delete(f"/api/notebooks/docs_nb/documents/{doc_id}")
        assert del_again.status_code == 404

        # Xóa notebook rồi tạo lại đúng cùng notebook_id và upload lại -> phải trả 201 (không lỗi 500).
        assert client.delete("/api/notebooks/docs_nb").status_code == 200
        assert (
            client.post("/api/notebooks", json={"notebook_id": "docs_nb", "name": "Tài liệu mới"}).status_code
            == 201
        )
        res_recreated = client.post(
            "/api/notebooks/docs_nb/documents",
            files={"file": ("kien_truc.md", content_v2, "text/markdown")},
        )
        assert res_recreated.status_code == 201
        assert res_recreated.json()["status"] == "created"


def test_chat_api_sse_stream_citations_graph_history_and_not_found(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, engine=_make_engine(settings))
    with TestClient(app) as client:
        assert (
            client.post("/api/notebooks/missing/ask/stream", json={"question": "Xin chào"}).status_code
            == 404
        )

        assert client.post("/api/notebooks", json={"notebook_id": "chat_nb", "name": "Hỏi đáp"}).status_code == 201
        assert (
            client.post("/api/notebooks/chat_nb/ask/stream", json={"question": "   "}).status_code
            == 400
        )

        empty_resp = client.post(
            "/api/notebooks/chat_nb/ask/stream",
            json={"question": "Có gì trong đây?"},
        )
        assert empty_resp.status_code == 200
        assert empty_resp.headers["content-type"].startswith("text/event-stream")
        empty_events = _parse_sse_events(empty_resp.text)
        empty_tokens = [data["text"] for name, data in empty_events if name == "token"]
        empty_done = next(data for name, data in empty_events if name == "done")
        assert empty_tokens == [EMPTY_NOTEBOOK_MESSAGE]
        assert empty_done["abstained"] is True
        assert client.get("/api/notebooks/chat_nb/history").json()["turns"] == []

        up = client.post(
            "/api/notebooks/chat_nb/documents",
            files={
                "file": (
                    "kien_truc_that.md",
                    "# Tổng quan\n\nHệ thống Hải Đăng vận hành tại Đà Nẵng.\n".encode(),
                    "text/markdown",
                )
            },
        )
        assert up.status_code == 201

        async def _fake_rewrite(prompt: str, system_prompt: str) -> str:
            _ = prompt, system_prompt
            return "Ngân sách Hệ thống Hải Đăng năm nay là bao nhiêu?"

        app.state.container.query_service._rewrite_llm_fn = _fake_rewrite
        app.state.container.query_service._answer_stream_fn = _stream_from_parts(
            ["Hệ thống Hải Đăng đặt tại Đà Nẵng [S1]."]
        )
        ok_resp = client.post(
            "/api/notebooks/chat_nb/ask/stream",
            json={"question": "Hệ thống Hải Đăng đặt ở đâu?", "mode": "mix"},
        )
        assert ok_resp.status_code == 200
        ok_events = _parse_sse_events(ok_resp.text)
        event_names = [name for name, _data in ok_events]
        assert "status" in event_names
        assert "sources" in event_names
        assert "token" in event_names
        assert event_names[-1] == "done"

        done_data = next(data for name, data in ok_events if name == "done")
        assert done_data["abstained"] is False
        assert done_data["citations"][0]["filename"] == "kien_truc_that.md"
        assert done_data["graph"]["entities"]

        history = client.get("/api/notebooks/chat_nb/history")
        assert history.status_code == 200
        assert len(history.json()["turns"]) == 1
        assert history.json()["turns"][0]["citations"][0]["filename"] == "kien_truc_that.md"

        app.state.container.query_service._answer_stream_fn = _stream_from_parts(
            [" `", "NOT", "_FO", "UND", ".` "]
        )
        nf_resp = client.post(
            "/api/notebooks/chat_nb/ask/stream",
            json={"question": "Ngân sách của Hải Đăng?", "mode": "naive"},
        )
        assert nf_resp.status_code == 200
        nf_events = _parse_sse_events(nf_resp.text)
        nf_tokens = [data["text"] for name, data in nf_events if name == "token"]
        nf_done = next(data for name, data in nf_events if name == "done")
        assert nf_tokens == [NOT_FOUND_ABSTAIN_MESSAGE]
        assert not any(tok == "NOT" or "NOT_FOUND" in tok for tok in nf_tokens)
        assert nf_done["abstained"] is True

        clear = client.delete("/api/notebooks/chat_nb/history")
        assert clear.status_code == 200
        assert clear.json()["deleted_turns"] == 2
        assert client.get("/api/notebooks/chat_nb/history").json()["turns"] == []


def test_settings_resolves_env_and_data_dir_outside_repo_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_env = tmp_path / "fake.env"
    fake_env.write_text(
        "GEMINI_API_KEY=fake-env-file-key\nDATA_DIR=./data\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "")

    assert Settings.model_config.get("env_file") == PROJECT_ROOT / ".env"
    assert Settings.model_config.get("env_ignore_empty") is True

    cfg = Settings(_env_file=fake_env)
    assert cfg.gemini_api_key == "fake-env-file-key"
    assert cfg.data_dir == (PROJECT_ROOT / "data").resolve()


def test_llm_timeout_and_chat_model_override_route(tmp_path: Path) -> None:
    assert DEFAULT_LLM_TIMEOUT_MS == 180_000

    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, engine=_make_engine(settings))
    captured: dict[str, Any] = {}

    async def _spy_ask_stream(
        notebook_id: str,
        question: str,
        *,
        mode: str | None = None,
        chat_model: str | None = None,
    ):
        captured["notebook_id"] = notebook_id
        captured["question"] = question
        captured["mode"] = mode
        captured["chat_model"] = chat_model
        from mininotebook.schemas import QueryResult, StreamEvent

        res = QueryResult(
            question=question,
            rewritten_question=question,
            answer="OK",
            mode="mix",
            abstained=False,
        )
        yield StreamEvent(event="done", data=res.model_dump())

    with TestClient(app) as client:
        assert (
            client.post("/api/notebooks", json={"notebook_id": "model_nb", "name": "Model"}).status_code
            == 201
        )
        app.state.container.query_service.ask_stream = _spy_ask_stream  # type: ignore[method-assign]
        resp = client.post(
            "/api/notebooks/model_nb/ask/stream",
            json={
                "question": "summary",
                "mode": "mix",
                "chat_model": "gemini-3.5-flash-lite",
            },
        )
        assert resp.status_code == 200
        assert captured == {
            "notebook_id": "model_nb",
            "question": "summary",
            "mode": "mix",
            "chat_model": "gemini-3.5-flash-lite",
        }

        for invalid_q in ("   ", "?", "???", "a"):
            bad_resp = client.post(
                "/api/notebooks/model_nb/ask/stream",
                json={"question": invalid_q},
            )
            assert bad_resp.status_code == 400


async def test_stream_text_retries_on_lazy_first_chunk_and_falls_back_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from google.genai import errors
    from tenacity import wait_none

    from mininotebook.models import llm as llm_mod

    def _fake_chunk(text: str, *, thought: bool = False) -> Any:
        part = SimpleNamespace(text=text, thought=thought)
        content = SimpleNamespace(parts=[part])
        cand = SimpleNamespace(content=content)
        return SimpleNamespace(candidates=[cand])

    attempts = 0
    seen_thinking_configs: list[Any] = []

    class _FakeAsyncModels:
        async def generate_content_stream(
            self,
            *,
            model: str,
            contents: Any,
            config: Any,
        ) -> AsyncIterator[Any]:
            _ = model, contents

            # Mô phỏng đúng hành vi google-genai: lỗi chỉ ném khi iterate chunk đầu tiên.
            async def _lazy_gen() -> AsyncIterator[Any]:
                nonlocal attempts
                attempts += 1
                seen_thinking_configs.append(getattr(config, "thinking_config", None))
                if attempts == 1:
                    raise errors.ClientError(
                        400,
                        {"error": {"message": "Thinking config is not supported for this model"}},
                    )
                if attempts == 2:
                    raise errors.ServerError(
                        503,
                        {"error": {"message": "Model temporarily overloaded"}},
                    )
                yield _fake_chunk("suy nghĩ ẩn", thought=True)
                yield _fake_chunk("Xin chào ")
                yield _fake_chunk("MiniNotebook [S1].")

            return _lazy_gen()

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAsyncModels()))
    monkeypatch.setattr(llm_mod, "get_gemini_client", lambda _key: fake_client)
    monkeypatch.setattr(llm_mod._open_stream_first_chunk.retry, "wait", wait_none())
    llm_mod._UNSUPPORTED_THINKING_MODELS.discard("gemini-3-custom-test")

    chunks = [
        piece
        async for piece in llm_mod.stream_text(
            "Câu hỏi kiểm thử",
            model="gemini-3-custom-test",
            api_key="fake-key",
            disable_thinking=True,
        )
    ]
    assert "".join(chunks) == "Xin chào MiniNotebook [S1]."
    assert attempts == 3
    assert seen_thinking_configs[0] is not None
    assert seen_thinking_configs[1] is None
    assert seen_thinking_configs[2] is None
    assert "gemini-3-custom-test" in llm_mod._UNSUPPORTED_THINKING_MODELS


def test_gemini_retry_delay_parsing_daily_fast_fail_and_429_api_response(
    tmp_path: Path,
) -> None:
    from google.genai import errors

    from mininotebook.models.embeddings import _build_content_batches
    from mininotebook.models.llm import (
        _is_retryable_error,
        extract_retry_delay_seconds,
        is_daily_or_zero_quota_429,
    )
    from mininotebook.rag import QuotaExhaustedError

    per_min_429 = errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Resource exhausted. Please retry in 48.5s.",
                "details": [{"retryDelay": "48s"}],
            }
        },
    )
    assert not is_daily_or_zero_quota_429(per_min_429)
    assert _is_retryable_error(per_min_429)
    assert extract_retry_delay_seconds(per_min_429) == pytest.approx(50.0)

    daily_429 = errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 0",
            }
        },
    )
    assert is_daily_or_zero_quota_429(daily_429)
    assert not _is_retryable_error(daily_429)

    batches = _build_content_batches(["x" * 900 for _ in range(110)])
    assert len(batches) == 3
    assert all(len(b) <= 50 for b in batches)

    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, engine=_make_engine(settings))
    with TestClient(app) as client:
        assert (
            client.post("/api/notebooks", json={"notebook_id": "q_nb", "name": "Quota"}).status_code
            == 201
        )

        async def _quota_boom(*_args: Any, **_kwargs: Any) -> Any:
            raise QuotaExhaustedError("Chạm hạn mức 429 khi nạp PDF.")

        app.state.container.ingest_service.ingest_stream = _quota_boom  # type: ignore[method-assign]
        resp = client.post(
            "/api/notebooks/q_nb/documents",
            files={"file": ("paper.pdf", b"%PDF-1.4 fake", "application/pdf")},
        )
        assert resp.status_code == 429
        assert "429" in resp.json()["detail"]


def test_notebook_graph_api_empty_populated_and_errors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings=settings, engine=_make_engine(settings))
    with TestClient(app) as client:
        assert client.get("/api/notebooks/khong_ton_tai/graph").status_code == 404
        assert client.get("/api/notebooks/INVALID_ID/graph").status_code == 400

        assert (
            client.post("/api/notebooks", json={"notebook_id": "graph_api_nb", "name": "Graph API"}).status_code
            == 201
        )
        empty = client.get("/api/notebooks/graph_api_nb/graph")
        assert empty.status_code == 200
        assert empty.json() == {
            "notebook_id": "graph_api_nb",
            "entities": [],
            "relationships": [],
            "total_entities": 0,
            "total_relationships": 0,
            "truncated": False,
        }

        doc_content = (
            "# Kiến trúc Hải Đăng\n\n"
            "Hệ thống Hải Đăng đặt tại trung tâm dữ liệu Đà Nẵng và dùng PostgreSQL.\n"
        ).encode()
        upload = client.post(
            "/api/notebooks/graph_api_nb/documents",
            files={"file": ("kien_truc.md", doc_content, "text/markdown")},
        )
        assert upload.status_code == 201

        full = client.get("/api/notebooks/graph_api_nb/graph")
        assert full.status_code == 200
        payload = full.json()
        assert payload["total_entities"] >= 1
        assert payload["total_relationships"] >= 1
        assert len(payload["entities"]) == payload["total_entities"]
        assert len(payload["relationships"]) == payload["total_relationships"]

        limited = client.get("/api/notebooks/graph_api_nb/graph?limit=1")
        assert limited.status_code == 200
        limited_payload = limited.json()
        assert len(limited_payload["entities"]) == 1
        assert len(limited_payload["relationships"]) <= 1
