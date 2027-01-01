"""Routes quản lý Gemini API key ghi đè trong phiên chạy (chỉ lưu trong RAM)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from mininotebook.api.server import AppContainer, get_container
from mininotebook.models.llm import get_gemini_client

router = APIRouter()

ApiKeySource = Literal["env", "override", "none"]


class ApiKeyStatusResponse(BaseModel):
    """Trạng thái cấu hình Gemini API key (không bao giờ trả raw key)."""

    configured: bool
    source: ApiKeySource
    masked_key: str | None = None
    has_env_default: bool


class UpdateApiKeyRequest(BaseModel):
    """Yêu cầu cập nhật Gemini API key tạm thời trong phiên chạy."""

    api_key: str


def mask_api_key(raw_key: str) -> str | None:
    """Che API key để hiển thị an toàn trên UI."""
    clean = raw_key.strip()
    if not clean:
        return None
    if len(clean) <= 8:
        return "••••"
    return f"{clean[:4]}••••{clean[-4:]}"


def build_api_key_status(container: AppContainer) -> ApiKeyStatusResponse:
    """Tạo payload trạng thái API key từ AppContainer hiện tại."""
    current = container.settings.gemini_api_key.strip()
    configured = bool(current)
    if not configured:
        source: ApiKeySource = "none"
    elif container.api_key_overridden:
        source = "override"
    else:
        source = "env"
    return ApiKeyStatusResponse(
        configured=configured,
        source=source,
        masked_key=mask_api_key(current),
        has_env_default=bool(container.default_gemini_api_key),
    )


@router.get("/api-key", response_model=ApiKeyStatusResponse)
async def get_api_key_status(
    container: Annotated[AppContainer, Depends(get_container)],
) -> ApiKeyStatusResponse:
    return build_api_key_status(container)


@router.put("/api-key", response_model=ApiKeyStatusResponse)
async def update_api_key(
    payload: UpdateApiKeyRequest,
    container: Annotated[AppContainer, Depends(get_container)],
) -> ApiKeyStatusResponse:
    clean_key = payload.api_key.strip()
    if not clean_key:
        raise ValueError("API key không được để trống.")
    if any(ch.isspace() or ord(ch) < 32 for ch in clean_key):
        raise ValueError("API key không hợp lệ (chứa khoảng trắng hoặc ký tự điều khiển).")
    if len(clean_key) > 512:
        raise ValueError("API key quá dài.")

    container.settings.gemini_api_key = clean_key
    container.api_key_overridden = clean_key != container.default_gemini_api_key
    get_gemini_client.cache_clear()
    return build_api_key_status(container)


@router.delete("/api-key", response_model=ApiKeyStatusResponse)
async def reset_api_key(
    container: Annotated[AppContainer, Depends(get_container)],
) -> ApiKeyStatusResponse:
    container.settings.gemini_api_key = container.default_gemini_api_key
    container.api_key_overridden = False
    get_gemini_client.cache_clear()
    return build_api_key_status(container)
