"""Streaming LLM client (Gemini and OpenAI-compatible) and think-tag router."""

import ipaddress
import json
import logging
import socket
from typing import Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from src.config import settings

logger = logging.getLogger(__name__)


StreamEvent = Tuple[str, str]  # ("thinking" | "token", text)


class _ThinkTagRouter:
    """
    Routes streamed text between <think>...</think> tags to the 'thinking' channel.
    Handles tags split across chunk boundaries (e.g. '<thi' + 'nk>').
    Used for reasoning models (Qwen3, DeepSeek-R1, ...) served via Ollama / llama.cpp,
    which put their reasoning inside the normal `content` field.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self, start_in_thinking: bool = False, defer_stray_close: bool = False) -> None:
        self.in_think = start_in_thinking
        self._awaiting_framing = (not start_in_thinking) and defer_stray_close
        self.buf = ""

    def _channel(self) -> str:
        return "thinking" if self.in_think else "token"

    def disable_stray_close(self) -> List[StreamEvent]:
        """Cancel deferred stray-</think> detection (e.g., once a separate reasoning field is seen)."""
        if not self._awaiting_framing:
            return []
        self._awaiting_framing = False
        if not self.buf:
            return []
        pending = self.buf
        self.buf = ""
        return self.feed(pending)

    def feed(self, text: str) -> List[StreamEvent]:
        self.buf += text
        out: List[StreamEvent] = []
        if self._awaiting_framing:
            open_idx = self.buf.find(self.OPEN)
            close_idx = self.buf.find(self.CLOSE)
            if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
                self._awaiting_framing = False
                if close_idx > 0:
                    out.append(("thinking", self.buf[:close_idx]))
                self.buf = self.buf[close_idx + len(self.CLOSE):]
            elif open_idx >= 0:
                self._awaiting_framing = False
                if open_idx > 0:
                    out.append(("token", self.buf[:open_idx]))
                self.buf = self.buf[open_idx + len(self.OPEN):]
                self.in_think = True
            else:
                return out
        while self.buf:
            if self.in_think:
                idx = self.buf.find(self.CLOSE)
                if idx >= 0:
                    if idx > 0:
                        out.append(("thinking", self.buf[:idx]))
                    self.buf = self.buf[idx + len(self.CLOSE):]
                    self.in_think = False
                    continue
                tags = (self.CLOSE,)
            else:
                open_idx = self.buf.find(self.OPEN)
                close_idx = self.buf.find(self.CLOSE)
                if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
                    # Stray </think> without opening <think> (e.g. Qwen3 chat template)
                    if close_idx > 0:
                        out.append(("thinking", self.buf[:close_idx]))
                    self.buf = self.buf[close_idx + len(self.CLOSE):]
                    continue
                if open_idx >= 0:
                    if open_idx > 0:
                        out.append(("token", self.buf[:open_idx]))
                    self.buf = self.buf[open_idx + len(self.OPEN):]
                    self.in_think = True
                    continue
                tags = (self.OPEN, self.CLOSE)
            # Hold back a suffix that could be the beginning of a split tag
            keep = 0
            for tag in tags:
                for k in range(min(len(tag) - 1, len(self.buf)), keep, -1):
                    if tag.startswith(self.buf[-k:]):
                        keep = k
                        break
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append((self._channel(), emit))
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return out

    def flush(self) -> List[StreamEvent]:
        if not self.buf:
            self._awaiting_framing = False
            return []
        if self._awaiting_framing:
            self._awaiting_framing = False
            out = [("token", self.buf)]
        else:
            out = [(self._channel(), self.buf)]
        self.buf = ""
        return out


class LLMClient:
    """
    Unified LLM client supporting:
    1. Google Gemini API (official endpoint or custom Gemini reverse proxy URL)
    2. Custom OpenAI-compatible endpoints (/v1/chat/completions: Ollama, vLLM, LM Studio, LiteLLM, OpenRouter)
    3. Graceful offline fallback when neither API key nor custom URL is configured.

    Both providers are called in streaming mode, so tokens are available from the very first one
    (and proxies such as Cloudflare Tunnel never hit their idle timeout).
    """

    DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        env_provider = (settings.llm_provider or "gemini").strip().lower()
        self.provider = (provider or env_provider).strip().lower()
        self.model_name = (model_name or settings.llm_model or "gemini-2.5-flash").strip()
        if base_url is not None:
            self.base_url = base_url.strip()
        elif provider is None or self.provider == env_provider or self.provider in ("custom", "openai_compatible"):
            self.base_url = (settings.llm_base_url or "").strip()
        else:
            # Explicit switch to a different standard provider should not inherit a stale .env base_url
            self.base_url = ""
        if self.base_url:
            self._validate_base_url(self.base_url)
        self.timeout = timeout or settings.llm_timeout_seconds
        self.max_tokens = settings.llm_max_tokens if max_tokens is None else max_tokens
        raw_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else getattr(settings, "llm_reasoning_effort", "off")
        )
        self.reasoning_effort: Optional[str] = raw_effort.strip() if raw_effort else None
        self.transport = transport
        self.last_error: Optional[str] = None

        norm_base = self.base_url.rstrip("/")
        env_base = (getattr(settings, "llm_base_url", "") or "").strip().rstrip("/")
        trusted_bases = {
            b.strip().rstrip("/")
            for b in (
                self.PROVIDER_DEFAULT_BASE_URLS.get(self.provider, ""),
                env_base if (self.provider == env_provider or self.provider in ("custom", "openai_compatible")) else "",
                self.DEFAULT_GEMINI_BASE_URL if self.provider == "gemini" else "",
            )
            if b and b.strip()
        }
        if api_key is not None:
            self.api_key = api_key.strip()
        elif norm_base and norm_base not in trusted_bases:
            # User provided a custom external URL without an explicit API key;
            # do NOT leak server .env secrets to arbitrary external endpoints (SEC-01)
            self.api_key = ""
        elif self.provider == "gemini":
            self.api_key = self._pick_valid_key(settings.gemini_api_key)
        elif self.provider == "openai":
            can_use_custom = not env_base or self.provider == env_provider or norm_base == env_base
            self.api_key = self._pick_valid_key(
                settings.openai_api_key,
                settings.custom_api_key if can_use_custom else "",
            )
        elif self.provider == "ollama":
            self.api_key = ""
        elif self.provider in ("custom", "openai_compatible"):
            # Never load custom_api_key without an explicit base_url (prevents leaking to api.openai.com)
            self.api_key = self._pick_valid_key(settings.custom_api_key) if self.base_url else ""
        elif self.provider in self.OPENAI_COMPATIBLE_PROVIDERS:
            # deepseek, groq, openrouter, together, mistral
            can_use_custom = not env_base or self.provider == env_provider or norm_base == env_base
            self.api_key = self._pick_valid_key(settings.custom_api_key) if can_use_custom else ""
        else:
            self.api_key = self._pick_valid_key(settings.gemini_api_key)

    OPENAI_COMPATIBLE_PROVIDERS = {
        "custom",
        "openai",
        "openai_compatible",
        "deepseek",
        "groq",
        "openrouter",
        "ollama",
        "together",
        "mistral",
    }

    PROVIDER_DEFAULT_BASE_URLS = {
        "openai": "https://api.openai.com/v1",
        "deepseek": "https://api.deepseek.com/v1",
        "groq": "https://api.groq.com/openai/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "ollama": "http://localhost:11434/v1",
        "together": "https://api.together.xyz/v1",
        "mistral": "https://api.mistral.ai/v1",
    }

    @staticmethod
    def _is_valid_key(key: str) -> bool:
        cleaned = (key or "").strip()
        placeholders = {
            "",
            "your_gemini_api_key_here",
            "your_openai_api_key_here",
            "your_custom_api_key_here",
        }
        return cleaned not in placeholders

    @classmethod
    def _pick_valid_key(cls, *candidates: str) -> str:
        """Return the first non-placeholder API key, or empty string if none is valid."""
        for cand in candidates:
            cleaned = (cand or "").strip()
            if cls._is_valid_key(cleaned):
                return cleaned
        return ""

    @property
    def is_openai_compatible(self) -> bool:
        if self.provider in self.OPENAI_COMPATIBLE_PROVIDERS:
            return True
        if self.base_url and (
            self.base_url.rstrip("/").endswith("/v1")
            or self.base_url.rstrip("/").endswith("/chat/completions")
        ):
            return True
        return False

    @property
    def is_configured(self) -> bool:
        if self.is_openai_compatible:
            if self.provider in ("custom", "openai_compatible") and not self.base_url:
                return False
            # Local endpoints (Ollama/vLLM) don't require an API key
            low_url = (self.base_url or "").lower()
            is_local = self.provider == "ollama" or any(
                h in low_url for h in ("localhost", "127.0.0.1", "::1", "host.docker.internal", "//ollama:")
            )
            if is_local:
                return True
            if self.provider in ("openai", "deepseek", "groq", "openrouter", "together", "mistral"):
                return self._is_valid_key(self.api_key)
            return bool(self._is_valid_key(self.api_key) or self.base_url)
        return self._is_valid_key(self.api_key)

    @staticmethod
    def _validate_base_url(raw_url: str) -> None:
        """Validate custom base_url scheme and block SSRF to metadata/private/loopback targets."""
        if not raw_url:
            return
        parsed = urlparse(raw_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid LLM base_url '{raw_url}': only http:// and https:// URLs are allowed.")
        host = parsed.hostname.lower()
        if host in ("metadata.google.internal", "metadata"):
            raise ValueError("Access to cloud metadata endpoints is forbidden.")

        raw_norm = raw_url.strip().rstrip("/")
        server_bases = {
            (getattr(settings, attr, "") or "").strip().rstrip("/")
            for attr in ("llm_base_url", "vlm_base_url")
        }
        server_bases.discard("")
        is_server_configured = bool(raw_norm and raw_norm in server_bases)
        is_ollama_local = host in ("localhost", "127.0.0.1", "::1", "ollama", "host.docker.internal") and parsed.port == 11434
        allow_private = bool(getattr(settings, "allow_private_llm_urls", False)) or is_server_configured or is_ollama_local

        if host.endswith(".internal") and not allow_private:
            raise ValueError("Access to internal hostnames is forbidden.")

        cgnat_net = ipaddress.ip_network("100.64.0.0/10")

        def _check_ip(ip_obj) -> None:
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                ip_obj = ip_obj.ipv4_mapped
            if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified or (ip_obj.is_reserved and not ip_obj.is_loopback):
                raise ValueError("Access to link-local / metadata IP addresses is forbidden.")
            if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in cgnat_net and not allow_private:
                raise ValueError("Access to private or loopback IP addresses is forbidden.")
            if not allow_private and (ip_obj.is_private or ip_obj.is_loopback):
                raise ValueError("Access to private or loopback IP addresses is forbidden.")

        # 1. Standard IP literal check (IPv4 / IPv6)
        literal_ip = None
        try:
            literal_ip = ipaddress.ip_address(host)
        except ValueError:
            # 2. Catch decimal/hex/octal IPv4 literals (e.g. 2852039166, 0xa9fea9fe, 127.1)
            try:
                literal_ip = ipaddress.IPv4Address(socket.inet_aton(host))
            except OSError:
                literal_ip = None

        if literal_ip is not None:
            _check_ip(literal_ip)
            return

        # 3. DNS resolution check to catch domains resolving to metadata/private/loopback IPs
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            if allow_private:
                return
            raise ValueError(f"Cannot resolve LLM base_url host '{host}'.") from exc
        for info in infos:
            addr = info[4][0]
            try:
                _check_ip(ipaddress.ip_address(addr))
            except ValueError as exc:
                if "forbidden" in str(exc):
                    raise

    def resolve_endpoint_url(self, stream: bool = False) -> str:
        """Build the target request URL based on provider and custom base_url."""
        if self.base_url:
            self._validate_base_url(self.base_url)
        if self.is_openai_compatible:
            if self.provider in ("custom", "openai_compatible") and not self.base_url:
                raise ValueError(
                    "Provider 'custom' requires a non-empty base_url (refusing to fall back to OpenAI)."
                )
            default_base = self.PROVIDER_DEFAULT_BASE_URLS.get(self.provider, "https://api.openai.com/v1")
            raw_base = (self.base_url or default_base).rstrip("/")
            if raw_base.endswith("/chat/completions"):
                return raw_base
            return f"{raw_base}/chat/completions"

        # Gemini native or custom Gemini proxy
        method = "streamGenerateContent" if stream else "generateContent"
        raw_base = (self.base_url or self.DEFAULT_GEMINI_BASE_URL).rstrip("/")
        if raw_base.endswith(":generateContent") or raw_base.endswith(":streamGenerateContent"):
            base_endpoint = raw_base.rsplit(":", 1)[0] + f":{method}"
        elif "/models" in raw_base:
            base_endpoint = f"{raw_base}/{self.model_name}:{method}"
        else:
            base_endpoint = f"{raw_base}/v1beta/models/{self.model_name}:{method}"

        params = []
        if stream:
            params.append("alt=sse")
        if params:
            sep = "&" if "?" in base_endpoint else "?"
            return f"{base_endpoint}{sep}{'&'.join(params)}"
        return base_endpoint

    def _http_client(self) -> httpx.Client:
        # `read` is the max silence BETWEEN two chunks (not the total duration) in streaming mode.
        timeout_cfg = httpx.Timeout(self.timeout, connect=20.0, write=30.0, pool=30.0)
        return httpx.Client(timeout=timeout_cfg, transport=self.transport)

    @staticmethod
    def _iter_sse_data(resp: httpx.Response) -> Iterator[str]:
        for line in resp.iter_lines():
            line = line.strip()
            if line.startswith("data:"):
                data_str = line[5:].strip()
                if data_str:
                    yield data_str

    def _is_ollama_endpoint(self, url: str = "") -> bool:
        if self.provider == "ollama":
            return True
        return ":11434" in (url or self.base_url or "").lower()

    def _stream_openai(
        self,
        client: httpx.Client,
        messages: List[Dict],
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> Iterator[StreamEvent]:
        url = self.resolve_endpoint_url(stream=True)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self._is_valid_key(self.api_key):
            headers["Authorization"] = f"Bearer {self.api_key}"

        effort = (self.reasoning_effort or "").lower()
        sent_reasoning = bool(effort and effort not in ("none", "off"))
        reasoning_disabled = effort in ("none", "off")
        is_ollama = self._is_ollama_endpoint(url)

        req_messages = [dict(m) for m in messages]
        if is_ollama and reasoning_disabled and "qwen3" in self.model_name.lower():
            sys_idx = next((i for i, m in enumerate(req_messages) if m.get("role") == "system"), None)
            if sys_idx is not None:
                cur_sys = str(req_messages[sys_idx].get("content") or "")
                if "/no_think" not in cur_sys:
                    req_messages[sys_idx]["content"] = f"{cur_sys}\n/no_think".strip()
            else:
                req_messages.insert(0, {"role": "system", "content": "/no_think"})

        eff_max_tokens = max_tokens if (max_tokens is not None and max_tokens > 0) else self.max_tokens
        payload: Dict = {
            "model": self.model_name,
            "messages": req_messages,
            "temperature": temperature,
            "stream": True,
        }
        if eff_max_tokens and eff_max_tokens > 0:
            payload["max_tokens"] = eff_max_tokens
        sent_think_off = False
        if sent_reasoning:
            payload["reasoning_effort"] = self.reasoning_effort
        elif is_ollama and reasoning_disabled:
            payload["think"] = False
            sent_think_off = True

        defer_stray_close = bool(is_ollama and sent_reasoning and ("qwen3" in self.model_name.lower() or "deepseek" in self.model_name.lower()))

        def _do_stream(req_payload: Dict) -> Iterator[StreamEvent]:
            router = _ThinkTagRouter(start_in_thinking=False, defer_stray_close=defer_stray_close)
            with client.stream("POST", url, json=req_payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")[:300]
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} from {url}: {body}", request=resp.request, response=resp
                    )

                if "text/event-stream" not in resp.headers.get("content-type", ""):
                    # Server ignored "stream": true and returned a single JSON body
                    data = json.loads(resp.read().decode("utf-8"))
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message", {}) or {}
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    if reasoning:
                        yield from router.disable_stray_close()
                        yield ("thinking", reasoning)
                    yield from router.feed(msg.get("content") or choice.get("text") or "")
                    yield from router.flush()
                    return

                for data_str in self._iter_sse_data(resp):
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(f"Upstream stream error: {chunk['error']}")
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    # vLLM / DeepSeek use `reasoning_content`, OpenRouter/Ollama use `reasoning`
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if reasoning:
                        yield from router.disable_stray_close()
                        yield ("thinking", reasoning)
                    content = delta.get("content") or ""
                    if content:
                        yield from router.feed(content)
                yield from router.flush()

        try:
            yield from _do_stream(payload)
        except httpx.HTTPStatusError as exc:
            # Many OpenAI-compatible servers reject unknown `reasoning_effort` or `think` with 400/422; retry once without them.
            if (sent_reasoning or sent_think_off) and exc.response is not None and exc.response.status_code in (400, 422):
                retry_payload = {k: v for k, v in payload.items() if k not in ("reasoning_effort", "think")}
                yield from _do_stream(retry_payload)
            else:
                raise

    def _stream_gemini(
        self,
        client: httpx.Client,
        system: Optional[str],
        prompt: str,
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> Iterator[StreamEvent]:
        url = self.resolve_endpoint_url(stream=True)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self._is_valid_key(self.api_key):
            headers["x-goog-api-key"] = self.api_key
        gen_cfg: Dict = {"temperature": temperature}
        eff_max_tokens = max_tokens if (max_tokens is not None and max_tokens > 0) else self.max_tokens
        if eff_max_tokens and eff_max_tokens > 0:
            gen_cfg["maxOutputTokens"] = eff_max_tokens
        sent_thinking = False
        if self.reasoning_effort:
            effort = self.reasoning_effort.lower()
            budget_map = {"low": 1024, "medium": 2048, "high": 4096, "off": 0, "none": 0}
            if effort in budget_map:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": budget_map[effort]}
                sent_thinking = True
        payload: Dict = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        def _do_gemini_stream(req_payload: Dict) -> Iterator[StreamEvent]:
            with client.stream("POST", url, json=req_payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")[:300]
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} from Gemini: {body}", request=resp.request, response=resp
                    )
                for data_str in self._iter_sse_data(resp):
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    for cand in chunk.get("candidates") or []:
                        for part in (cand.get("content") or {}).get("parts") or []:
                            text = part.get("text") or ""
                            if text:
                                yield ("thinking" if part.get("thought") else "token", text)

        try:
            yield from _do_gemini_stream(payload)
        except httpx.HTTPStatusError as exc:
            # Models like gemini-2.5-pro or older Gemini variants reject thinkingBudget=0 / thinkingConfig with 400/422
            if sent_thinking and exc.response is not None and exc.response.status_code in (400, 422):
                retry_cfg = {k: v for k, v in gen_cfg.items() if k != "thinkingConfig"}
                retry_payload = {**payload, "generationConfig": retry_cfg}
                yield from _do_gemini_stream(retry_payload)
            else:
                raise

    def stream(
        self,
        prompt: str,
        temperature: float = 0.2,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[StreamEvent]:
        """
        Yield ("thinking", text) / ("token", text) events as soon as the model produces them.
        Raises on connection / HTTP errors so callers can decide how to fall back.
        """
        if not self.is_configured:
            raise RuntimeError("LLM is not configured (missing API key or base URL).")
        self.last_error = None
        try:
            with self._http_client() as client:
                if self.is_openai_compatible:
                    messages: List[Dict] = []
                    if system:
                        messages.append({"role": "system", "content": system})
                    messages.append({"role": "user", "content": prompt})
                    yield from self._stream_openai(client, messages, temperature, max_tokens=max_tokens)
                else:
                    yield from self._stream_gemini(client, system, prompt, temperature, max_tokens=max_tokens)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"{self.provider} request failed: {self.last_error}")
            raise

    def generate(self, prompt: str, temperature: float = 0.2, system: Optional[str] = None) -> Optional[str]:
        """Non-streaming convenience wrapper (still streams under the hood). Returns None on failure."""
        if not self.is_configured:
            return None
        try:
            text = "".join(t for kind, t in self.stream(prompt, temperature, system) if kind == "token").strip()
            return text or None
        except Exception:
            return None


# Backward-compatible alias
GeminiClient = LLMClient

