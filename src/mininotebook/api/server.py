"""FastAPI server chính của MiniNotebook (1 tiến trình, chạy local)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from google.genai import errors as genai_errors

from mininotebook.config import Settings, get_settings
from mininotebook.ingestion import IngestionError
from mininotebook.rag import (
    DocumentNotFoundError,
    DuplicateFilenameError,
    FileTooLargeError,
    IngestBusyError,
    IngestService,
    LightRAGEngine,
    NotebookAlreadyExistsError,
    NotebookNotFoundError,
    QueryService,
    QuotaExhaustedError,
)
from mininotebook.storage import (
    ChatHistoryRepository,
    Database,
    DocumentRepository,
    NotebookRepository,
)

DEFAULT_WEB_DIR = Path(__file__).resolve().parents[3] / "web"
APP_VERSION = "2.0.0"


class _RevalidatingStaticFiles(StaticFiles):
    """Buộc trình duyệt revalidate static assets để tránh lệch cache ES modules khi cập nhật."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


@dataclass(slots=True)
class AppContainer:
    """Tập phụ thuộc dùng chung cho toàn bộ FastAPI routes."""

    settings: Settings
    db: Database
    notebook_repo: NotebookRepository
    doc_repo: DocumentRepository
    chat_repo: ChatHistoryRepository
    engine: LightRAGEngine
    ingest_service: IngestService
    query_service: QueryService
    default_gemini_api_key: str
    api_key_overridden: bool = False


def get_container(request: Request) -> AppContainer:
    """Dependency trích AppContainer từ app.state."""
    return request.app.state.container


def _json_error(status_code: int, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": str(exc)})


def create_app(
    settings: Settings | None = None,
    *,
    engine: LightRAGEngine | None = None,
    ingest_service: IngestService | None = None,
    query_service: QueryService | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    """Tạo ứng dụng FastAPI với DI rõ ràng (không chạm ổ đĩa/mạng khi import)."""
    cfg = settings or get_settings()
    db = Database(cfg.db_path)
    notebook_repo = NotebookRepository(db)
    doc_repo = DocumentRepository(db)
    chat_repo = ChatHistoryRepository(db)
    rag_engine = engine or LightRAGEngine(cfg)
    ingest_svc = ingest_service or IngestService(cfg, rag_engine, notebook_repo, doc_repo)
    query_svc = query_service or QueryService(
        cfg,
        rag_engine,
        notebook_repo=notebook_repo,
        doc_repo=doc_repo,
        chat_repo=chat_repo,
    )

    container = AppContainer(
        settings=cfg,
        db=db,
        notebook_repo=notebook_repo,
        doc_repo=doc_repo,
        chat_repo=chat_repo,
        engine=rag_engine,
        ingest_service=ingest_svc,
        query_service=query_svc,
        default_gemini_api_key=cfg.gemini_api_key.strip(),
        api_key_overridden=False,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await db.initialize()
        ingest_svc.cleanup_tmp_dir()
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        cfg.lightrag_dir.mkdir(parents=True, exist_ok=True)
        try:
            yield
        finally:
            await rag_engine.close()
            await db.close()

    application = FastAPI(
        title="MiniNotebook",
        version=APP_VERSION,
        description="Graph RAG cá nhân với LightRAG và Gemini API",
        lifespan=lifespan,
    )
    application.state.container = container

    # Exception handlers nhất quán (FileTooLargeError trước IngestionError vì kế thừa).
    @application.exception_handler(NotebookNotFoundError)
    @application.exception_handler(DocumentNotFoundError)
    async def _handle_not_found(_request: Request, exc: Exception) -> JSONResponse:
        return _json_error(404, exc)

    @application.exception_handler(NotebookAlreadyExistsError)
    @application.exception_handler(DuplicateFilenameError)
    @application.exception_handler(IngestBusyError)
    async def _handle_conflict(_request: Request, exc: Exception) -> JSONResponse:
        return _json_error(409, exc)

    @application.exception_handler(FileTooLargeError)
    async def _handle_too_large(_request: Request, exc: Exception) -> JSONResponse:
        return _json_error(413, exc)

    @application.exception_handler(IngestionError)
    @application.exception_handler(ValueError)
    async def _handle_bad_request(_request: Request, exc: Exception) -> JSONResponse:
        return _json_error(400, exc)

    @application.exception_handler(QuotaExhaustedError)
    async def _handle_quota_exhausted(_request: Request, exc: Exception) -> JSONResponse:
        return _json_error(429, exc)

    @application.exception_handler(genai_errors.APIError)
    async def _handle_gemini_api_error(_request: Request, exc: genai_errors.APIError) -> JSONResponse:
        code = getattr(exc, "code", None) or 502
        msg = getattr(exc, "message", None) or str(exc)
        if code == 429:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": (
                        "Đã chạm giới hạn hạn mức Gemini API (429 RESOURCE_EXHAUSTED). "
                        f"Chi tiết: {msg}"
                    )
                },
            )
        status_code = 400 if code in (400, 401, 403) else 502
        return JSONResponse(
            status_code=status_code,
            content={"detail": f"Lỗi gọi Gemini API ({code}): {msg}"},
        )

    @application.exception_handler(RuntimeError)
    async def _handle_runtime_error(_request: Request, exc: RuntimeError) -> JSONResponse:
        return _json_error(502, exc)

    # Import router bên trong factory để tránh vòng lặp import với AppContainer/get_container.
    from mininotebook.api.routes_chat import router as chat_router
    from mininotebook.api.routes_documents import router as documents_router
    from mininotebook.api.routes_notebooks import router as notebooks_router
    from mininotebook.api.routes_settings import build_api_key_status
    from mininotebook.api.routes_settings import router as settings_router

    @application.get("/healthz", tags=["system"])
    async def healthz() -> dict[str, object]:
        key_status = build_api_key_status(container)
        return {
            "status": "ok",
            "version": APP_VERSION,
            "default_mode": cfg.query_mode,
            "extract_model": cfg.extract_llm_model,
            "chat_model": cfg.chat_llm_model,
            "embedding_model": cfg.embedding_model,
            "max_upload_mb": cfg.max_upload_mb,
            "api_key_configured": key_status.configured,
            "api_key_source": key_status.source,
            "api_key_masked": key_status.masked_key,
            "api_key_has_env_default": key_status.has_env_default,
        }

    application.include_router(notebooks_router, prefix="/api/notebooks", tags=["notebooks"])
    application.include_router(documents_router, prefix="/api/notebooks", tags=["documents"])
    application.include_router(chat_router, prefix="/api/notebooks", tags=["chat"])
    application.include_router(settings_router, prefix="/api/settings", tags=["settings"])

    effective_web_dir = web_dir or DEFAULT_WEB_DIR
    static_dir = effective_web_dir / "static"
    index_file = effective_web_dir / "index.html"

    if static_dir.is_dir():
        application.mount(
            "/static",
            _RevalidatingStaticFiles(directory=static_dir),
            name="static",
        )

    if index_file.is_file():

        @application.get("/", include_in_schema=False)
        async def serve_index() -> FileResponse:
            return FileResponse(
                index_file,
                media_type="text/html",
                headers={"Cache-Control": "no-cache"},
            )

    return application


app = create_app()


def main() -> None:
    """Chạy server Uvicorn 1 worker ở địa chỉ local trong .env."""
    cfg = get_settings()
    uvicorn.run(
        "mininotebook.api.server:app",
        host=cfg.host,
        port=cfg.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
