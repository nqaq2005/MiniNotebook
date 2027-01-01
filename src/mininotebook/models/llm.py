"""Adapter async cho Gemini LLM (google-genai) có retry 429/5xx và tắt thinking."""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import lru_cache
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt

from mininotebook.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_LLM_TIMEOUT_MS = 180_000
_UNSUPPORTED_THINKING_MODELS: set[str] = set()
_RETRY_DELAY_PATTERNS = (
    re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
    re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]", re.IGNORECASE),
)


class EmptyLLMResponseError(RuntimeError):
    """Gemini trả về nội dung rỗng (không có text thường)."""


def is_daily_or_zero_quota_429(exc: BaseException) -> bool:
    """Nhận diện lỗi 429 do hết hạn mức ngày (PerDay) hoặc model có limit: 0 (không thể vượt bằng chờ ngắn)."""
    if not (isinstance(exc, errors.ClientError) and getattr(exc, "code", None) == 429):
        return False
    lower = str(exc).lower()
    return "perday" in lower or "per_day" in lower or "limit: 0" in lower


def extract_retry_delay_seconds(exc: BaseException) -> float | None:
    """Trích thời gian chờ gợi ý (giây) từ phản hồi 429 của Google AI Studio nếu có."""
    raw = str(exc)
    for pattern in _RETRY_DELAY_PATTERNS:
        match = pattern.search(raw)
        if match:
            try:
                delay = float(match.group(1)) + 1.5
                return min(75.0, max(2.0, delay))
            except ValueError:
                continue
    return None


def compute_gemini_retry_wait(retry_state: RetryCallState) -> float:
    """Tính thời gian backoff: ưu tiên retryDelay từ 429, dự phòng mũ tối đa 65s vượt cửa sổ 1 phút."""
    outcome = retry_state.outcome
    if outcome is not None and outcome.failed:
        exc = outcome.exception()
        if exc is not None:
            hinted = extract_retry_delay_seconds(exc)
            if hinted is not None:
                return hinted
    attempt = max(1, retry_state.attempt_number)
    return float(min(65.0, max(3.0, 3.0 * (2 ** (attempt - 1)))))


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry với 429 theo phút, 5xx, lỗi mạng/timeout tạm thời và phản hồi rỗng."""
    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.ClientError) and getattr(exc, "code", None) == 429:
        return not is_daily_or_zero_quota_429(exc)
    return isinstance(
        exc,
        (httpx.TransportError, httpx.TimeoutException, TimeoutError, EmptyLLMResponseError),
    )


@lru_cache(maxsize=4)
def get_gemini_client(api_key: str) -> genai.Client:
    """Tạo (hoặc lấy từ cache) client Google GenAI cho Gemini API."""
    if not api_key or not api_key.strip():
        raise ValueError("Thiếu GEMINI_API_KEY trong cấu hình (.env).")
    return genai.Client(
        api_key=api_key.strip(),
        vertexai=False,
        http_options=types.HttpOptions(timeout=DEFAULT_LLM_TIMEOUT_MS),
    )


def _build_thinking_config(model: str, disable_thinking: bool) -> types.ThinkingConfig | None:
    if not disable_thinking or model in _UNSUPPORTED_THINKING_MODELS:
        return None
    lower = model.lower()
    if "gemini-2.5" in lower:
        return types.ThinkingConfig(thinking_budget=0)
    if "gemini-3" in lower:
        if "pro" in lower and "flash" not in lower:
            return types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    return None


def _extract_non_thought_text(response: Any) -> str:
    candidates = getattr(response, "candidates", None) or []
    parts_text: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if content is None:
            continue
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            text = getattr(part, "text", None)
            if text:
                parts_text.append(text)
    return "".join(parts_text)


def _normalize_response_schema(response_format: Any) -> dict[str, Any] | None:
    if not isinstance(response_format, dict):
        return None
    fmt_type = response_format.get("type")
    if fmt_type == "json_object":
        return None
    if fmt_type == "json_schema":
        json_schema = response_format.get("json_schema")
        if isinstance(json_schema, dict):
            schema = json_schema.get("schema")
            return schema if isinstance(schema, dict) else json_schema
        return None
    return response_format


def _build_contents(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
) -> tuple[list[types.Content], str | None]:
    sys_parts: list[str] = [system_prompt] if system_prompt else []
    contents: list[types.Content] = []

    for msg in history_messages or []:
        role = str(msg.get("role", "user")).lower()
        text = str(msg.get("content", ""))
        if not text:
            continue
        if role == "system":
            sys_parts.append(text)
        elif role in ("assistant", "model"):
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=text)]))
        else:
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))

    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))
    merged_system = "\n".join(sys_parts).strip() or None
    return contents, merged_system


def _build_config(
    *,
    model: str,
    system_instruction: str | None,
    disable_thinking: bool,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    response_format: Any | None = None,
    keyword_extraction: bool = False,
) -> types.GenerateContentConfig:
    cfg: dict[str, Any] = {}
    if system_instruction:
        cfg["system_instruction"] = system_instruction
    if temperature is not None:
        cfg["temperature"] = temperature
    if max_output_tokens is not None:
        cfg["max_output_tokens"] = max_output_tokens

    thinking_cfg = _build_thinking_config(model, disable_thinking)
    if thinking_cfg is not None:
        cfg["thinking_config"] = thinking_cfg

    if response_format is not None or keyword_extraction:
        cfg["response_mime_type"] = "application/json"
        schema = _normalize_response_schema(response_format)
        if schema is not None:
            cfg["response_json_schema"] = schema

    return types.GenerateContentConfig(**cfg)


def _is_thinking_unsupported_error(exc: Exception) -> bool:
    return (
        isinstance(exc, errors.ClientError)
        and getattr(exc, "code", None) == 400
        and "thinking" in str(exc).lower()
    )


@retry(
    stop=stop_after_attempt(8),
    wait=compute_gemini_retry_wait,
    retry=retry_if_exception(_is_retryable_error),
    reraise=True,
)
async def generate_text(
    prompt: str,
    *,
    model: str,
    api_key: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    disable_thinking: bool = False,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    response_format: Any | None = None,
    keyword_extraction: bool = False,
) -> str:
    """Sinh văn bản không stream từ Gemini API, tự động retry 429/5xx."""
    client = get_gemini_client(api_key)
    contents, system_instruction = _build_contents(prompt, system_prompt, history_messages)

    config = _build_config(
        model=model,
        system_instruction=system_instruction,
        disable_thinking=disable_thinking,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_format=response_format,
        keyword_extraction=keyword_extraction,
    )

    try:
        response = await client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        if disable_thinking and _is_thinking_unsupported_error(exc):
            logger.warning(
                "Model %s không hỗ trợ thinking_config (%s); bỏ thinking_config và thử lại.",
                model,
                exc,
            )
            _UNSUPPORTED_THINKING_MODELS.add(model)
            fallback_cfg = _build_config(
                model=model,
                system_instruction=system_instruction,
                disable_thinking=False,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_format=response_format,
                keyword_extraction=keyword_extraction,
            )
            response = await client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=fallback_cfg,
            )
        else:
            raise

    text = _extract_non_thought_text(response)
    if not text.strip():
        raise EmptyLLMResponseError(f"Gemini ({model}) trả về nội dung rỗng.")
    return text


@retry(
    stop=stop_after_attempt(4),
    wait=compute_gemini_retry_wait,
    retry=retry_if_exception(_is_retryable_error),
    reraise=True,
)
async def _open_stream_first_chunk(
    client: genai.Client,
    *,
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
) -> tuple[Any | None, AsyncIterator[Any]]:
    """Mở stream và kéo chunk đầu tiên để kích hoạt HTTP request thật dưới lớp retry."""
    raw_stream = await client.aio.models.generate_content_stream(
        model=model,
        contents=contents,
        config=config,
    )
    stream_iter = aiter(raw_stream)
    try:
        first_chunk = await anext(stream_iter)
    except StopAsyncIteration:
        return None, stream_iter
    except BaseException:
        aclose = getattr(stream_iter, "aclose", None)
        if callable(aclose):
            await aclose()
        raise
    return first_chunk, stream_iter


async def stream_text(
    prompt: str,
    *,
    model: str,
    api_key: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    disable_thinking: bool = False,
    temperature: float | None = None,
) -> AsyncIterator[str]:
    """Stream từng đoạn văn bản từ Gemini API (lọc bỏ part thought, retry khi mở kết nối)."""
    client = get_gemini_client(api_key)
    contents, system_instruction = _build_contents(prompt, system_prompt, history_messages)
    config = _build_config(
        model=model,
        system_instruction=system_instruction,
        disable_thinking=disable_thinking,
        temperature=temperature,
    )

    try:
        first_chunk, stream_iter = await _open_stream_first_chunk(
            client,
            model=model,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        if disable_thinking and _is_thinking_unsupported_error(exc):
            logger.warning(
                "Model %s không hỗ trợ thinking_config khi stream; thử lại không kèm thinking_config.",
                model,
            )
            _UNSUPPORTED_THINKING_MODELS.add(model)
            fallback_cfg = _build_config(
                model=model,
                system_instruction=system_instruction,
                disable_thinking=False,
                temperature=temperature,
            )
            first_chunk, stream_iter = await _open_stream_first_chunk(
                client,
                model=model,
                contents=contents,
                config=fallback_cfg,
            )
        else:
            raise

    try:
        if first_chunk is not None:
            first_text = _extract_non_thought_text(first_chunk)
            if first_text:
                yield first_text

        async for chunk in stream_iter:
            text = _extract_non_thought_text(chunk)
            if text:
                yield text
    finally:
        aclose = getattr(stream_iter, "aclose", None)
        if callable(aclose):
            await aclose()


def make_lightrag_llm_fn(settings: Settings) -> Callable[..., Awaitable[str]]:
    """Tạo hàm async tương thích chữ ký LightRAG (dùng EXTRACT_LLM_MODEL, tắt suy luận)."""

    async def llm_model_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        return await generate_text(
            prompt,
            model=settings.extract_llm_model,
            api_key=settings.gemini_api_key,
            system_prompt=system_prompt,
            history_messages=history_messages,
            disable_thinking=True,
            max_output_tokens=kwargs.get("max_tokens"),
            response_format=kwargs.get("response_format"),
            keyword_extraction=bool(kwargs.get("keyword_extraction", False)),
        )

    return llm_model_func
