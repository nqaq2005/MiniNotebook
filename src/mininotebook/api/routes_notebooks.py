"""Routes quản lý notebook: liệt kê, tạo và xóa."""

from __future__ import annotations

import re
import unicodedata
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from mininotebook.api.server import AppContainer, get_container
from mininotebook.schemas import NotebookGraphData, NotebookRecord, validate_notebook_id
from mininotebook.storage import NotebookNotFoundError

router = APIRouter()

_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify_notebook_id(name: str) -> str:
    """Chuyển tên notebook tiếng Việt thành notebook_id hợp lệ (tối đa 55 ký tự)."""
    raw = name.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", raw)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    slug = _NON_SLUG_RE.sub("-", ascii_text.lower()).strip("-")
    slug = slug[:55].strip("-")
    return slug or "notebook"


class CreateNotebookRequest(BaseModel):
    """Dữ liệu tạo mới notebook."""

    name: str
    notebook_id: str | None = None


class NotebookListResponse(BaseModel):
    """Danh sách notebook kèm số lượng tài liệu."""

    notebooks: list[NotebookRecord]


@router.get("", response_model=NotebookListResponse)
async def list_notebooks(
    container: Annotated[AppContainer, Depends(get_container)],
) -> NotebookListResponse:
    notebooks = await container.notebook_repo.list_all()
    return NotebookListResponse(notebooks=notebooks)


@router.post("", response_model=NotebookRecord, status_code=201)
async def create_notebook(
    payload: CreateNotebookRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> NotebookRecord:
    raw_id = (payload.notebook_id or "").strip()
    if raw_id:
        return await container.ingest_service.create_notebook(raw_id, payload.name)
    return await container.ingest_service.create_notebook_auto_slug(
        payload.name,
        slugify_notebook_id,
    )


@router.delete("/{notebook_id}")
async def delete_notebook(
    notebook_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> dict[str, object]:
    await container.ingest_service.delete_notebook(notebook_id)
    return {"deleted": True, "notebook_id": notebook_id}


@router.get("/{notebook_id}/graph", response_model=NotebookGraphData)
async def get_notebook_graph(
    notebook_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
    limit: Annotated[int, Query(ge=1, le=500)] = 150,
) -> NotebookGraphData:
    validate_notebook_id(notebook_id)
    if not await container.notebook_repo.exists(notebook_id):
        raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")
    return await container.engine.get_notebook_graph(notebook_id, limit=limit)
