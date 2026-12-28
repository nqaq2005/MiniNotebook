"""Routes hỏi đáp SSE và quản lý lịch sử hội thoại theo notebook."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from mininotebook.api.server import AppContainer, get_container
from mininotebook.schemas import (
    ChatTurnRecord,
    QueryMode,
    validate_notebook_id,
    validate_question,
)
from mininotebook.storage import NotebookNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter()


class AskStreamRequest(BaseModel):
    """Yêu cầu hỏi đáp theo luồng SSE."""

    question: str
    mode: QueryMode | None = None
    chat_model: str | None = None


class HistoryListResponse(BaseModel):
    """Lịch sử hội thoại của một notebook."""

    notebook_id: str
    turns: list[ChatTurnRecord]


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/{notebook_id}/ask/stream")
async def ask_stream(
    notebook_id: str,
    payload: AskStreamRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> StreamingResponse:
    validate_notebook_id(notebook_id)
    clean_question = validate_question(payload.question)
    if not await container.notebook_repo.exists(notebook_id):
        raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for stream_event in container.query_service.ask_stream(
                notebook_id,
                clean_question,
                mode=payload.mode,
                chat_model=payload.chat_model,
            ):
                yield _format_sse(stream_event.event, stream_event.data)
        except Exception as exc:
            logger.exception("Lỗi trong luồng hỏi đáp SSE của notebook %s", notebook_id)
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{notebook_id}/history", response_model=HistoryListResponse)
async def get_history(
    notebook_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> HistoryListResponse:
    validate_notebook_id(notebook_id)
    if not await container.notebook_repo.exists(notebook_id):
        raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")
    turns = await container.chat_repo.list_by_notebook(notebook_id)
    return HistoryListResponse(notebook_id=notebook_id, turns=turns)


@router.delete("/{notebook_id}/history")
async def delete_history(
    notebook_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
) -> dict[str, object]:
    deleted_turns = await container.query_service.clear_history(notebook_id)
    return {
        "deleted": True,
        "notebook_id": notebook_id,
        "deleted_turns": deleted_turns,
    }
