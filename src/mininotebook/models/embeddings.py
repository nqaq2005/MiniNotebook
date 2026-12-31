"""Adapter embedding Gemini (gemini-embedding-2) không truyền task_type."""

from __future__ import annotations

import unicodedata
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import numpy as np
from google.genai import errors, types
from tenacity import retry, retry_if_exception, stop_after_attempt

from mininotebook.config import Settings
from mininotebook.models.llm import (
    compute_gemini_retry_wait,
    get_gemini_client,
    is_daily_or_zero_quota_429,
)

MAX_EMBED_BATCH_SIZE = 50
MAX_EMBED_BATCH_CHARS = 40_000


def _is_retryable_embed_error(exc: BaseException) -> bool:
    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.ClientError) and getattr(exc, "code", None) == 429:
        return not is_daily_or_zero_quota_429(exc)
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException, TimeoutError))


def _format_asymmetric_text(text: str, context: str) -> str:
    clean = unicodedata.normalize("NFC", text)
    if context == "query":
        return f"task: search result | query: {clean}"
    return f"title: none | text: {clean}"


def _build_content_batches(
    formatted_texts: list[str],
    *,
    max_items: int = MAX_EMBED_BATCH_SIZE,
    max_chars: int = MAX_EMBED_BATCH_CHARS,
) -> list[list[types.Content]]:
    """Chia danh sách đoạn cần embed thành các lô <= max_items và <= max_chars."""
    batches: list[list[types.Content]] = []
    current_batch: list[types.Content] = []
    current_chars = 0

    for formatted in formatted_texts:
        item_len = len(formatted)
        content_obj = types.Content(parts=[types.Part.from_text(text=formatted)])
        if current_batch and (
            len(current_batch) >= max_items or current_chars + item_len > max_chars
        ):
            batches.append(current_batch)
            current_batch = [content_obj]
            current_chars = item_len
        else:
            current_batch.append(content_obj)
            current_chars += item_len

    if current_batch:
        batches.append(current_batch)
    return batches


@retry(
    stop=stop_after_attempt(8),
    wait=compute_gemini_retry_wait,
    retry=retry_if_exception(_is_retryable_embed_error),
    reraise=True,
)
async def _embed_batch(
    *,
    api_key: str,
    model: str,
    contents: list[types.Content],
    embedding_dim: int,
) -> list[list[float]]:
    client = get_gemini_client(api_key)
    # gemini-embedding-2 không nhận task_type; chỉ truyền output_dimensionality.
    config = types.EmbedContentConfig(output_dimensionality=embedding_dim)
    response = await client.aio.models.embed_content(
        model=model,
        contents=contents,
        config=config,
    )
    embeddings = getattr(response, "embeddings", None)
    if not embeddings or len(embeddings) != len(contents):
        got = 0 if embeddings is None else len(embeddings)
        raise ValueError(
            f"Số vector embedding trả về không khớp: gửi {len(contents)}, nhận {got}."
        )
    return [list(item.values) for item in embeddings]


async def gemini_embed_texts(
    texts: list[str],
    *,
    api_key: str,
    model: str,
    embedding_dim: int,
    context: str = "document",
) -> np.ndarray:
    """Sinh ma trận embedding shape (len(texts), embedding_dim) đã chuẩn hóa L2."""
    if not texts:
        return np.empty((0, embedding_dim), dtype=np.float32)

    formatted_texts = [_format_asymmetric_text(t, context) for t in texts]
    vectors: list[list[float]] = []
    for batch in _build_content_batches(formatted_texts):
        batch_vectors = await _embed_batch(
            api_key=api_key,
            model=model,
            contents=batch,
            embedding_dim=embedding_dim,
        )
        vectors.extend(batch_vectors)

    if len(vectors) != len(texts):
        raise ValueError(
            f"Tổng số vector embedding không khớp: gửi {len(texts)}, nhận {len(vectors)}."
        )

    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape != (len(texts), embedding_dim):
        raise ValueError(
            f"Kích thước embedding không hợp lệ: mong đợi {(len(texts), embedding_dim)}, "
            f"nhận {arr.shape}."
        )

    # Chỉ chuẩn hóa L2 cho các vector có norm > 0 để tránh NaN.
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    nonzero = norms > 0
    arr = np.where(nonzero, arr / np.where(nonzero, norms, 1.0), arr)
    return arr.astype(np.float32, copy=False)


def make_gemini_embed_fn(settings: Settings) -> Callable[..., Awaitable[np.ndarray]]:
    """Tạo hàm embedding async dùng cho EmbeddingFunc(..., supports_asymmetric=True)."""

    async def embed(
        texts: list[str],
        context: str = "document",
        **_: Any,
    ) -> np.ndarray:
        return await gemini_embed_texts(
            texts,
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            context=context,
        )

    return embed
