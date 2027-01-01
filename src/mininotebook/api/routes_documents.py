"""Routes quản lý tài liệu trong notebook: liệt kê, upload đồng bộ và xóa."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from mininotebook.api.server import AppContainer, get_container
from mininotebook.schemas import DocumentRecord, validate_notebook_id
from mininotebook.storage import NotebookNotFoundError

router = APIRouter()

_UPLOAD_CHUNK_BYTES = 64 * 1024


class DocumentListResponse(BaseModel):
    """Danh sách tài liệu thuộc một notebook."""

    notebook_id: str
    documents: list[DocumentRecord]


async def _iter_upload_chunks(
    upload: UploadFile,
    chunk_size: int = _UPLOAD_CHUNK_BYTES,
) -> AsyncIterator[bytes]:
    try:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            yield chunk
    finally:
        await upload.close()


@router.get("/{notebook_id}/documents", response_model=DocumentListResponse)
async def list_documents(
    notebook_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentListResponse:
    validate_notebook_id(notebook_id)
    if not await container.notebook_repo.exists(notebook_id):
        raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")
    documents = await container.doc_repo.list_by_notebook(notebook_id)
    return DocumentListResponse(notebook_id=notebook_id, documents=documents)


@router.post("/{notebook_id}/documents")
async def upload_document(
    notebook_id: str,
    file: Annotated[UploadFile, File()],
    container: Annotated[AppContainer, Depends(get_container)],
) -> JSONResponse:
    result = await container.ingest_service.ingest_stream(
        notebook_id,
        file.filename or "",
        _iter_upload_chunks(file),
    )
    status_code = 201 if result.status == "created" else 200
    return JSONResponse(status_code=status_code, content=result.model_dump())


@router.delete("/{notebook_id}/documents/{doc_id}")
async def delete_document(
    notebook_id: str,
    doc_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> dict[str, object]:
    deleted = await container.ingest_service.delete_document(notebook_id, doc_id)
    return {"deleted": True, "document": deleted.model_dump()}
