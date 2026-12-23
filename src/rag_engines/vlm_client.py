import asyncio
import base64
import binascii
import io
import logging
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

import httpx

from src.agent.nodes import LLMClient
from src.config import settings

logger = logging.getLogger(__name__)


def _detect_mime_and_normalize_bytes(raw: bytes) -> Optional[Tuple[str, bytes]]:
    """Inspect magic bytes; convert GIF/other Pillow-decodable formats to PNG, and reject invalid payloads."""
    if not raw:
        return None
    if raw.startswith(b"\x89PNG"):
        return "image/png", raw
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", raw
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp", raw
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return "image/png", buf.getvalue()
    except Exception:
        return None


def detect_image_mime_and_b64(image_data: Any) -> Optional[Tuple[str, str]]:
    """Normalize raw bytes, local data-dir file paths, or base64/data-URL strings into `(mime, b64)`."""
    if image_data is None:
        return None
    if isinstance(image_data, (bytes, bytearray)):
        res = _detect_mime_and_normalize_bytes(bytes(image_data))
        if res is None:
            return None
        return res[0], base64.b64encode(res[1]).decode("ascii")
    if isinstance(image_data, Path) or (
        isinstance(image_data, str)
        and len(image_data) < 1024
        and not image_data.startswith("data:")
        and "\n" not in image_data
    ):
        try:
            p = Path(image_data).expanduser().resolve()
            allowed_roots = (
                settings.data_dir,
                settings.parsed_md_dir,
                settings.raw_pdf_dir,
                settings.lightrag_working_dir,
            )
            if p.is_file():
                if not any(p.is_relative_to(Path(r).resolve()) for r in allowed_roots):
                    logger.warning("Refusing to read image outside data directories: %s", p)
                    return None
                raw = p.read_bytes()
                res = _detect_mime_and_normalize_bytes(raw)
                if res is None:
                    logger.warning("Refusing unreadable or unsupported image format at '%s'", p)
                    return None
                return res[0], base64.b64encode(res[1]).decode("ascii")
            if isinstance(image_data, Path):
                return None
        except OSError as exc:
            logger.debug("Failed to inspect candidate image path '%s': %s", image_data, exc)
            if isinstance(image_data, Path):
                return None
    if isinstance(image_data, str) and image_data.strip():
        s = image_data.strip()
        if s.startswith("data:"):
            m = re.match(r"^data:([^;]+);base64,(.+)$", s, re.DOTALL)
            if not m:
                return None
            b64_part = re.sub(r"\s+", "", m.group(2))
            if not b64_part:
                return None
            try:
                base64.b64decode(b64_part, validate=True)
            except (ValueError, binascii.Error):
                return None
            return m.group(1).strip(), b64_part
        b64_clean = re.sub(r"\s+", "", s)
        try:
            decoded = base64.b64decode(b64_clean, validate=True)
        except (ValueError, binascii.Error):
            return None
        res = _detect_mime_and_normalize_bytes(decoded)
        if res is None:
            return None
        return res[0], base64.b64encode(res[1]).decode("ascii")
    return None


def is_local_ollama(client: Optional[LLMClient]) -> bool:
    """Return True if the given LLMClient targets a local Ollama/Docker Ollama endpoint."""
    if client is None:
        return False
    if client.provider == "ollama":
        return True
    url = (client.base_url or "").lower()
    return ":11434" in url and any(
        h in url for h in ("localhost", "127.0.0.1", "::1", "host.docker.internal", "//ollama:")
    )


def messages_have_images(messages: Optional[List[Dict[str, Any]]]) -> bool:
    """Return True if any OpenAI-style chat message carries an image content part."""
    return any(
        isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image")
        for msg in (messages or [])
        if isinstance(msg, dict) and isinstance(msg.get("content"), list)
        for part in msg["content"]
    )


def fold_history_into_prompt(prompt: str, history_messages: Optional[List[Dict[str, Any]]]) -> str:
    """Flatten chat history messages into a single prompt string for LightRAG LLM calls."""
    if not history_messages:
        return prompt
    lines: List[str] = []
    for msg in history_messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        text = (
            "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            if isinstance(content, list)
            else str(content or "")
        ).strip()
        if text:
            lines.append(f"{str(msg.get('role') or 'user').strip().upper()}: {text}")
    return "Conversation History:\n" + "\n".join(lines) + f"\n\nCurrent Input:\n{prompt}" if lines else prompt


def build_vlm_llm_client(active_llm: LLMClient) -> LLMClient:
    """Resolve the VLM client from dedicated `VLM_*` overrides or fall back to the active LLM."""
    vlm_model = settings.vlm_model.strip() or active_llm.model_name
    override_url = settings.vlm_base_url.strip()
    vlm_base_url = override_url or active_llm.base_url
    low = vlm_base_url.lower()
    is_gemini_url = any(
        tok in low
        for tok in ("generativelanguage.googleapis.com", "/v1beta/models", ":generatecontent", ":streamgeneratecontent")
    )

    if override_url and override_url != active_llm.base_url:
        if is_gemini_url:
            vlm_provider = "gemini"
            api_key = LLMClient._pick_valid_key(settings.gemini_api_key, settings.custom_api_key)
        else:
            vlm_provider = "custom"
            api_key = LLMClient._pick_valid_key(settings.custom_api_key)
    else:
        vlm_provider = "gemini" if is_gemini_url else active_llm.provider
        api_key = active_llm.api_key

    return LLMClient(
        api_key=api_key,
        model_name=vlm_model,
        provider=vlm_provider,
        base_url=vlm_base_url,
        timeout=active_llm.timeout,
        max_tokens=active_llm.max_tokens,
        reasoning_effort=active_llm.reasoning_effort,
        transport=active_llm.transport,
    )


async def execute_vision_call(
    *,
    prompt: str,
    system_prompt: Optional[str],
    history_messages: Optional[List[Dict[str, Any]]],
    image_data: Optional[Any],
    messages: Optional[List[Dict[str, Any]]],
    active_llm: LLMClient,
    text_fallback: Callable[..., Awaitable[str]],
    ollama_sem: Optional[asyncio.Semaphore] = None,
    **kwargs: Any,
) -> str:
    """Execute a multimodal VLM request (OpenAI-compatible or Gemini native), falling back to text LLM if no image."""
    norm_img = detect_image_mime_and_b64(image_data)
    if norm_img is None and not messages_have_images(messages):
        if messages and not prompt:
            texts: List[str] = []
            sys_p = system_prompt
            for m in messages:
                if not isinstance(m, dict):
                    continue
                c = m.get("content", "")
                val = (
                    "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
                    if isinstance(c, list)
                    else str(c)
                )
                if m.get("role") == "system" and not sys_p:
                    sys_p = val
                elif val.strip():
                    texts.append(val.strip())
            return await text_fallback("\n\n".join(texts), system_prompt=sys_p, history_messages=history_messages, **kwargs)
        return await text_fallback(prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs)

    try:
        vlm = build_vlm_llm_client(active_llm)
    except Exception as exc:
        logger.warning("Invalid VLM configuration: %s", exc)
        return ""
    if not vlm.is_configured:
        return ""

    temperature = float(kwargs.get("temperature", 0.1))
    timeout_cfg = httpx.Timeout(vlm.timeout, connect=20.0, write=30.0, pool=30.0)
    headers = {"Content-Type": "application/json"}

    def _post_sync(req_url: str, payload: Dict[str, Any], hdrs: Dict[str, str]) -> httpx.Response:
        with httpx.Client(timeout=timeout_cfg, transport=vlm.transport) as cli:
            return cli.post(req_url, json=payload, headers=hdrs)

    async def _post_vlm(req_url: str, payload: Dict[str, Any], hdrs: Dict[str, str]) -> httpx.Response:
        if is_local_ollama(vlm) and ollama_sem is not None:
            async with ollama_sem:
                return await asyncio.to_thread(_post_sync, req_url, payload, hdrs)
        return await asyncio.to_thread(_post_sync, req_url, payload, hdrs)

    try:
        url = vlm.resolve_endpoint_url(stream=False)
        if vlm.is_openai_compatible:
            if LLMClient._is_valid_key(vlm.api_key):
                headers["Authorization"] = f"Bearer {vlm.api_key}"
            if messages:
                req_messages: List[Dict[str, Any]] = [dict(m) for m in messages if isinstance(m, dict)]
                if norm_img is not None and not messages_have_images(req_messages):
                    img_part = {"type": "image_url", "image_url": {"url": f"data:{norm_img[0]};base64,{norm_img[1]}"}}
                    attached = False
                    for idx in range(len(req_messages) - 1, -1, -1):
                        if req_messages[idx].get("role") == "user":
                            cur_c = req_messages[idx].get("content")
                            if isinstance(cur_c, list):
                                req_messages[idx]["content"] = list(cur_c) + [img_part]
                            else:
                                req_messages[idx]["content"] = ([{"type": "text", "text": str(cur_c)}] if cur_c else []) + [img_part]
                            attached = True
                            break
                    if not attached:
                        req_messages.append({"role": "user", "content": [img_part]})
            else:
                req_messages = []
                if system_prompt:
                    req_messages.append({"role": "system", "content": system_prompt})
                for hm in history_messages or []:
                    if isinstance(hm, dict) and hm.get("role") and hm.get("content"):
                        req_messages.append({"role": hm["role"], "content": hm["content"]})
                assert norm_img is not None
                user_content: List[Dict[str, Any]] = []
                if prompt:
                    user_content.append({"type": "text", "text": prompt})
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:{norm_img[0]};base64,{norm_img[1]}"}}
                )
                req_messages.append({"role": "user", "content": user_content})
            payload: Dict[str, Any] = {
                "model": vlm.model_name,
                "messages": req_messages,
                "temperature": temperature,
                "stream": False,
            }
            if vlm.max_tokens and vlm.max_tokens > 0:
                payload["max_tokens"] = vlm.max_tokens
            if is_local_ollama(vlm) and (vlm.reasoning_effort or "").lower() in ("off", "none"):
                payload["think"] = False
            resp = await _post_vlm(url, payload, headers)
            if "think" in payload and resp.status_code in (400, 422):
                retry_payload = {k: v for k, v in payload.items() if k != "think"}
                resp = await _post_vlm(url, retry_payload, headers)
            if resp.status_code >= 400:
                logger.warning("OpenAI-compatible VLM HTTP %s: %s", resp.status_code, resp.text[:250])
                return ""
            choice = (resp.json().get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or choice.get("text") or ""
            return re.sub(r"<think>.*?</think>", "", str(content), flags=re.DOTALL).strip()

        # Native Gemini multimodal endpoint
        if LLMClient._is_valid_key(vlm.api_key):
            headers["x-goog-api-key"] = vlm.api_key
        parts: List[Dict[str, Any]] = []
        eff_sys = system_prompt
        if messages:
            for m in messages:
                if not isinstance(m, dict):
                    continue
                c = m.get("content", "")
                if m.get("role") == "system" and not eff_sys:
                    if isinstance(c, str):
                        eff_sys = c
                    elif isinstance(c, list):
                        eff_sys = "\n".join(
                            str(it.get("text", ""))
                            for it in c
                            if isinstance(it, dict) and it.get("type") == "text" and it.get("text")
                        ).strip() or None
                elif isinstance(c, str) and c.strip():
                    parts.append({"text": c})
                elif isinstance(c, list):
                    for it in c:
                        if not isinstance(it, dict):
                            continue
                        it_type = it.get("type")
                        if it_type == "text" and it.get("text"):
                            parts.append({"text": str(it["text"])})
                        elif it_type in ("image_url", "image", "input_image"):
                            img_field = it.get("image_url")
                            if isinstance(img_field, dict):
                                raw_img = img_field.get("url")
                            elif isinstance(img_field, str):
                                raw_img = img_field
                            else:
                                raw_img = it.get("url") or it.get("image") or it.get("data")
                            parsed = detect_image_mime_and_b64(raw_img)
                            if parsed:
                                parts.append({"inline_data": {"mime_type": parsed[0], "data": parsed[1]}})
            if norm_img is not None and not messages_have_images(messages):
                parts.append({"inline_data": {"mime_type": norm_img[0], "data": norm_img[1]}})
        else:
            full_text = fold_history_into_prompt(prompt, history_messages)
            if full_text:
                parts.append({"text": full_text})
            if norm_img is not None:
                parts.append({"inline_data": {"mime_type": norm_img[0], "data": norm_img[1]}})
        if not parts:
            return ""
        gen_cfg: Dict[str, Any] = {"temperature": temperature}
        if vlm.max_tokens and vlm.max_tokens > 0:
            gen_cfg["maxOutputTokens"] = vlm.max_tokens
        if (vlm.reasoning_effort or "").lower() in ("off", "none"):
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}
        if eff_sys:
            payload["systemInstruction"] = {"parts": [{"text": eff_sys}]}
        resp = await _post_vlm(url, payload, headers)
        if "thinkingConfig" in gen_cfg and resp.status_code in (400, 422):
            retry_cfg = {k: v for k, v in gen_cfg.items() if k != "thinkingConfig"}
            retry_payload = {**payload, "generationConfig": retry_cfg}
            resp = await _post_vlm(url, retry_payload, headers)
        if resp.status_code >= 400:
            logger.warning("Gemini VLM HTTP %s: %s", resp.status_code, resp.text[:250])
            return ""
        out = [
            p.get("text", "")
            for cand in resp.json().get("candidates") or []
            for p in (cand.get("content") or {}).get("parts") or []
            if not p.get("thought") and p.get("text")
        ]
        return "".join(out).strip()
    except Exception as exc:
        logger.warning("VLM multimodal call failed: %s", exc)
        return ""
