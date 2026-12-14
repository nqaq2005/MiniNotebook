import ipaddress
import json
import logging
import re
import socket
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse
import httpx

from src.agent.state import ResearchAgentState
from src.config import settings
from src.models.schemas import ChatTurn, RetrievedPassage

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
                    for ev in router.feed(msg.get("content") or choice.get("text") or ""):
                        yield ev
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


def get_synthesis_system_prompt(language: str = "vi") -> str:
    lang = (language or "vi").lower().strip()
    if lang in ("vi", "vietnamese", "tieng_viet", "tiếng việt"):
        lang_rule = (
            "4. IMPORTANT: You MUST write your ENTIRE synthesis in VIETNAMESE (Tiếng Việt) "
            "with a rigorous, fluent, and scholarly academic style. Translate complex scientific concepts clearly "
            "while preserving standard international technical terms and KEEPING EXACT inline citation tags "
            "[paper_id: Section, p.X] intact."
        )
    elif lang in ("en", "english"):
        lang_rule = (
            "4. IMPORTANT: You MUST write your ENTIRE synthesis in ENGLISH in a formal, scholarly, academic tone. "
            "Preserve exact inline citation tags [paper_id: Section, p.X] for every claim."
        )
    else:
        lang_rule = "4. Answer in the same language as the user's question. Be concise and well-structured."

    return (
        "You are an expert AI Research Assistant performing a rigorous literature review.\n"
        "Answer the user's question using ONLY the provided academic paper passages.\n"
        "Rules:\n"
        "1. Every claim MUST include the exact inline citation tag from the source, "
        "such as [2305.14314: 3 Methodology, p.4].\n"
        "2. If comparing multiple papers or methods, structure key differences clearly (a Markdown table is welcome).\n"
        "3. Do NOT invent facts or cite papers not present in the sources.\n"
        f"{lang_rule}"
    )


SYNTHESIS_SYSTEM_PROMPT = get_synthesis_system_prompt("vi")


NON_CITATION_PREFIXES = {
    "note", "notes", "warning", "caution", "tip", "example", "examples",
    "figure", "fig", "table", "tab", "section", "sec", "appendix",
    "source", "sources", "todo", "tbd", "ref", "refs", "equation", "eq",
    "lưu ý", "ghi chú", "ví dụ", "hình", "bảng", "chú thích",
}


def extract_citation_spans(text: str) -> List[Tuple[int, int, str]]:
    """Extract top-level `[...]` spans (supporting nested brackets and soft line breaks, resetting on blank lines)."""
    spans: List[Tuple[int, int, str]] = []
    depth = 0
    start = -1
    s = text or ""
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch == "\n":
            # Reset only across blank-line paragraph boundaries so soft wraps inside `[id: sec,\np.1]` still parse
            j = i + 1
            while j < n and s[j] in (" ", "\t"):
                j += 1
            if j < n and s[j] == "\n":
                depth = 0
                start = -1
                i = j + 1
                continue
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                spans.append((start, i + 1, " ".join(s[start + 1 : i].split())))
                start = -1
        i += 1
    return spans


_ARXIV_CIT_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", re.IGNORECASE)
_LIKELY_PAPER_ID_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")


def normalize_arxiv_citation_id(paper_id: str) -> str:
    """Strip `vN` version suffix only when `paper_id` is an arXiv ID (preserving local IDs like `studyv2`)."""
    pid = (paper_id or "").strip()
    if _ARXIV_CIT_ID_RE.match(pid):
        return re.sub(r"v\d+$", "", pid, flags=re.IGNORECASE)
    return pid


def extract_citation_ids(text: str, valid_ids: Optional[Set[str]] = None) -> List[str]:
    """Extract cited paper IDs from `[paper_id: Section, p.X]` and semicolon multi-citations."""
    cited: List[str] = []
    known = valid_ids or set()
    known_norm = {normalize_arxiv_citation_id(x) for x in known} | known
    for _, _, raw_bracket in extract_citation_spans(text):
        if ":" not in raw_bracket:
            continue
        segs = [s for s in raw_bracket.split(";")]
        if len(segs) == 1:
            prefix = segs[0].split(":", 1)[0].strip()
            if prefix and (prefix in known or prefix.lower() not in NON_CITATION_PREFIXES):
                cited.append(prefix)
            continue

        # Multi-segment `[id1: sec1; id2: sec2]` — avoid splitting section headings that contain `;` and `:`
        first_prefix = segs[0].split(":", 1)[0].strip()
        extra_prefixes: List[str] = []
        for seg in segs[1:]:
            if ":" not in seg:
                continue
            cand = seg.split(":", 1)[0].strip()
            if cand and (
                cand in known
                or normalize_arxiv_citation_id(cand) in known_norm
                or (
                    _LIKELY_PAPER_ID_RE.match(cand)
                    and cand.lower() not in NON_CITATION_PREFIXES
                    and bool(re.search(r"[\d_./-]", cand))
                )
            ):
                extra_prefixes.append(cand)
        if first_prefix and (first_prefix in known or first_prefix.lower() not in NON_CITATION_PREFIXES):
            cited.append(first_prefix)
        cited.extend(extra_prefixes)
    return cited


def strip_citation_spans(text: str) -> str:
    """Remove top-level `[...]` citation spans (including nested brackets) from text."""
    spans = extract_citation_spans(text)
    if not spans:
        return text
    parts: List[str] = []
    cursor = 0
    for s, e, _ in spans:
        parts.append(text[cursor:s])
        parts.append(" ")
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


def normalize_chat_history(
    raw_history: Optional[Sequence[Any]],
    max_turns: int = 6,
    max_chars_per_turn: int = 1000,
) -> List[ChatTurn]:
    """Validate and bound recent chat turns for multi-turn contextual RAG."""
    if not raw_history:
        return []
    cleaned: List[ChatTurn] = []
    for item in raw_history:
        if isinstance(item, ChatTurn):
            role = item.role
            content = item.content
        elif isinstance(item, dict):
            raw_role = str(item.get("role") or "").strip().lower()
            if raw_role not in ("user", "assistant"):
                continue
            role = "user" if raw_role == "user" else "assistant"
            content = str(item.get("content") or "")
        else:
            continue
        compact = " ".join(content.split()).strip()
        if not compact:
            continue
        if len(compact) > max_chars_per_turn:
            compact = compact[: max_chars_per_turn - 1].rstrip() + "…"
        cleaned.append(ChatTurn(role=role, content=compact))
    return cleaned[-max(1, max_turns) :]


class AgentNodes:
    """Core nodes for the Agentic Literature Review workflow."""

    COMPARISON_SPLIT_PATTERN = re.compile(
        r"\b(?:vs\.?|versus|compare|comparing|difference between|so sánh|khác nhau giữa)\b",
        re.IGNORECASE,
    )
    _FOLLOWUP_SIGNAL_RE = re.compile(
        r"(?:\b(?:it|its|they|them|their|this|that|these|those|former|latter|first|second|third|above|previous|prior|also|moreover)\b"
        r"|^(?:what about|how about|and\b|compare them|explain it)"
        r"|\b(?:nó|chúng|này|đó|ấy|trên|vừa rồi|trước đó|thứ nhất|thứ hai|thứ ba|mô hình đầu|mô hình sau|phương pháp đầu|phương pháp sau|bài đầu|bài sau)\b"
        r"|^(?:còn\b|vậy còn|thế còn|so sánh thêm|giải thích thêm))",
        re.IGNORECASE,
    )
    _ORDINAL_FIRST_RE = re.compile(r"\b(?:first|former|thứ nhất|đầu tiên|mô hình đầu|phương pháp đầu|bài đầu)\b", re.IGNORECASE)
    _ORDINAL_SECOND_RE = re.compile(r"\b(?:second|latter|thứ hai|thứ 2|mô hình sau|phương pháp sau|bài sau)\b", re.IGNORECASE)
    _HISTORY_STOPWORDS = {
        "the", "this", "that", "these", "those", "with", "from", "into", "about", "their",
        "what", "which", "how", "why", "when", "where", "who", "compare", "comparing",
        "versus", "between", "paper", "papers", "method", "methods", "model", "models",
        "approach", "results", "architecture", "system", "framework", "table", "figure",
        "section", "abstract", "introduction", "conclusion", "experiments", "user", "assistant",
        "can", "could", "would", "should", "will", "may", "might", "must", "please",
        "tell", "explain", "describe", "show", "list", "give", "does", "did", "are", "is",
        "was", "were", "have", "has", "had", "yes", "no", "hey", "hi",
        "của", "các", "những", "trong", "cho", "với", "như", "thế", "nào", "phương", "pháp",
    }

    def __init__(
        self,
        retriever: Optional[Any] = None,
        llm_client: Optional[LLMClient] = None,
        per_query_top_k: int = settings.rerank_top_k,
    ):
        self.retriever = retriever
        self.llm = llm_client or LLMClient()
        self.per_query_top_k = per_query_top_k

    @classmethod
    def resolve_conversational_query(cls, question: str, history: Optional[Sequence[ChatTurn]]) -> str:
        """Deterministically resolve follow-up pronouns/ordinals using recent conversation history (<1ms)."""
        q = question.strip()
        if not q or not history:
            return q
        is_followup = bool(cls._FOLLOWUP_SIGNAL_RE.search(q)) or len(q.split()) <= 7
        if not is_followup:
            return q

        prefer_first = bool(cls._ORDINAL_FIRST_RE.search(q))
        prefer_second = bool(cls._ORDINAL_SECOND_RE.search(q))

        def _extract_entities(text: str) -> List[str]:
            clean_txt = strip_citation_spans(text)
            cands = re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]{1,}|[A-Za-z]+-[A-Za-z0-9\-]+)\b", clean_txt)
            out: List[str] = []
            for tok in cands:
                if tok.lower() in cls._HISTORY_STOPWORDS:
                    continue
                if tok not in out:
                    out.append(tok)
            return out

        anchors: List[str] = []
        # Check ordinal references against the most recent turns containing >=2 entities or paper IDs
        if prefer_first or prefer_second:
            # Prefer user turns first so assistant acronyms/metrics (e.g. NF4) don't shadow the compared methods
            ordered_turns = [t for t in reversed(history) if t.role == "user"] + [
                t for t in reversed(history) if t.role != "user"
            ]
            for turn in ordered_turns:
                # Prefer entities inside explicit comparison clauses (e.g. "compare X vs Y" / "between X and Y")
                comp_m = re.search(
                    r"(?:\bcompare\b|\bcomparing\b|\bbetween\b|\bso sánh\b)(.+)",
                    strip_citation_spans(turn.content),
                    re.IGNORECASE,
                )
                ents = _extract_entities(comp_m.group(1)) if comp_m else []
                if len(ents) < 2:
                    ents = _extract_entities(turn.content)
                if len(ents) >= 2:
                    anchors.append(ents[0] if prefer_first else ents[1])
                    break
            for turn in reversed(history):
                pids = list(dict.fromkeys(extract_citation_ids(turn.content)))
                if len(pids) >= 2:
                    if anchors:
                        ent_re = re.compile(rf"(?<!\w){re.escape(anchors[0])}(?!\w)", re.IGNORECASE)
                        best_pre: Optional[Tuple[int, str]] = None
                        best_post: Optional[Tuple[int, str]] = None
                        for pid in pids:
                            pos = turn.content.find(pid)
                            if pos < 0:
                                continue
                            pre = turn.content[max(0, pos - 60) : pos]
                            pre_matches = list(ent_re.finditer(pre))
                            if pre_matches:
                                dist = len(pre) - pre_matches[-1].end()
                                if best_pre is None or dist < best_pre[0]:
                                    best_pre = (dist, pid)
                                continue
                            post = turn.content[pos : pos + 40]
                            post_match = ent_re.search(post)
                            if post_match:
                                dist = post_match.start()
                                if best_post is None or dist < best_post[0]:
                                    best_post = (dist, pid)
                        matched_pid = (best_pre[1] if best_pre else (best_post[1] if best_post else None))
                        anchors.append(matched_pid or pids[0 if prefer_first else 1])
                    else:
                        anchors.append(pids[0] if prefer_first else pids[1])
                    break

        if not anchors:
            for turn in reversed(history):
                for ent in _extract_entities(turn.content):
                    if ent.lower() not in q.lower() and ent not in anchors:
                        anchors.append(ent)
                for pid in extract_citation_ids(turn.content):
                    if pid not in q and pid not in anchors:
                        anchors.append(pid)
                if len(anchors) >= 4:
                    break

        dedup = [a for a in dict.fromkeys(anchors) if a.lower() not in q.lower()][:4]
        if not dedup:
            return q
        return f"{q} ({' '.join(dedup)})"

    @staticmethod
    def format_history_block(history: Optional[Sequence[ChatTurn]], max_total_chars: int = 1800) -> str:
        """Format recent conversation turns with old citation tags stripped so claims stay grounded in current passages."""
        if not history:
            return ""
        selected_rev: List[str] = []
        used = 0
        # Select newest turns first within the budget, then restore chronological order
        for turn in reversed(history[-6:]):
            clean = " ".join(strip_citation_spans(turn.content).split()).strip()
            if not clean:
                continue
            if len(clean) > 450:
                clean = clean[:449].rstrip() + "…"
            line = f"{turn.role.upper()}: {clean}"
            if used + len(line) > max_total_chars:
                break
            selected_rev.append(line)
            used += len(line) + 1
        if not selected_rev:
            return ""
        lines = list(reversed(selected_rev))
        return (
            "Recent Conversation History (use ONLY to resolve follow-up references/pronouns; "
            "every factual claim in your answer MUST still be backed by and cited from Context Passages above):\n"
            + "\n".join(lines)
        )

    def decompose_query(self, state: ResearchAgentState) -> ResearchAgentState:
        """
        Node 1: Fast deterministic query decomposition (<1ms) so we don't waste an extra
        LLM round-trip before the main synthesis call.
        """
        question = state["question"].strip()
        history = normalize_chat_history(state.get("history"))
        contextual_query = self.resolve_conversational_query(question, history)
        state["contextual_query"] = contextual_query

        sub_queries: List[str] = [contextual_query]
        if question not in sub_queries:
            sub_queries.append(question)
        if self.COMPARISON_SPLIT_PATTERN.search(contextual_query):
            _stopwords = {
                "compare", "comparing", "comparison", "contrast", "difference", "differences",
                "between", "versus", "what", "which", "how", "why", "when", "where", "who",
                "explain", "describe", "analyze", "analyse", "evaluate", "summarize", "summarise",
                "list", "show", "give", "tell", "does", "did", "are", "was", "were",
                "the", "this", "that", "these", "those", "with", "from", "into", "about", "their",
                "method", "methods", "methodology", "model", "models", "paper", "papers", "approach",
                "performance", "results", "architecture", "system", "framework", "using", "based",
            }
            entities = [
                e for e in re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]{2,}|[A-Z][0-9]|[A-Z]{2})\b", contextual_query)
                if e.lower() not in _stopwords
            ]
            unique_entities = list(dict.fromkeys(entities))
            if len(unique_entities) < 2:
                # Fallback: extract terms across comparison separators (e.g. lowercase 'compare bert vs roberta') (COR-13)
                cleaned = re.sub(
                    r"^\s*(?:compare|comparing|difference between|so sánh|khác nhau giữa)\s+",
                    "",
                    question,
                    flags=re.IGNORECASE,
                )
                sub_parts = re.split(r"\b(?:vs\.?|versus|and|và|with|với)\b|,", cleaned, flags=re.IGNORECASE)
                refined = []
                for p in sub_parts:
                    term = p.strip().strip("?.,\"'")
                    term = re.sub(r"^(?:mô hình|phương pháp|thuật toán|the|model|method)\s+", "", term, flags=re.IGNORECASE).strip()
                    if len(term) >= 2:
                        refined.append(term)
                if len(refined) >= 2:
                    unique_entities = refined[:3]

            if len(unique_entities) >= 2:
                for ent in unique_entities[:3]:
                    sq = f"{ent} methodology architecture experiments and performance"
                    if sq not in sub_queries:
                        sub_queries.append(sq)

        state["sub_queries"] = sub_queries
        return state

    @staticmethod
    def _compact(text: str, limit: int) -> str:
        """Collapse whitespace / OCR picture-text noise and cap passage length to keep prefill fast."""
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
        text = re.sub(r"<br\s*/?>", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

    def build_synthesis_prompt(
        self,
        question: str,
        passages: List[RetrievedPassage],
        history: Optional[Sequence[ChatTurn]] = None,
    ) -> str:
        limit = settings.llm_context_chars_per_passage
        context_blocks = [
            f"Source {idx} {p.citation_tag} (Title: {p.chunk.paper_title}):\n{self._compact(p.chunk.content, limit)}"
            for idx, p in enumerate(passages, start=1)
        ]
        context_str = "\n\n---\n\n".join(context_blocks)
        history_block = self.format_history_block(history)
        history_sec = f"\n\n{history_block}" if history_block else ""
        return (
            f"Context Passages:\n{context_str}{history_sec}\n\n"
            f"User Question: {question}\n\n"
            "Synthesized Literature Review Answer:"
        )

    @staticmethod
    def build_extractive_answer(
        question: str,
        passages: List[RetrievedPassage],
        related: List[str],
        language: str = "vi",
    ) -> str:
        """Structured extractive synthesis used when the LLM is not configured or fails."""
        is_vi = (language or "vi").lower().startswith("vi")
        header = f"### Tổng hợp tài liệu nghiên cứu: *{question}*\n" if is_vi else f"### Literature Review Synthesis: *{question}*\n"
        lines = [header]
        for p in passages:
            snippet = p.chunk.content.strip().replace("\n", " ")
            if len(snippet) > 360:
                snippet = snippet[:357] + "..."
            lines.append(f"- **{p.chunk.paper_title}** ({p.citation_tag}): {snippet}")
        if related:
            net_hdr = "\n#### Mạng lưới liên kết trích dẫn" if is_vi else "\n#### Citation Network Connections"
            lines.append(net_hdr)
            for rel in related[:5]:
                lines.append(f"- {rel}")
        return "\n".join(lines)

    def synthesize_answer(self, state: ResearchAgentState, prompt_override: Optional[str] = None) -> ResearchAgentState:
        """Node 3: Synthesize a grounded scientific response with inline section & page citations."""
        question = state["question"]
        passages = state.get("retrieved_passages", [])
        lang = state.get("language") or getattr(settings, "llm_language", "vi")

        if not passages:
            state["draft_answer"] = (
                "Không tìm thấy đoạn trích phù hợp trong thư viện tài liệu đã đánh chỉ mục. "
                "Vui lòng nạp thêm bài báo ArXiv hoặc tải PDF lên."
                if (lang or "").lower().startswith("vi")
                else "No relevant passages were found in the indexed research papers. Please ingest relevant ArXiv papers first."
            )
            return state

        system_prompt = get_synthesis_system_prompt(lang)
        if self.llm.is_configured:
            generated = self.llm.generate(
                prompt_override or self.build_synthesis_prompt(question, passages),
                temperature=0.1,
                system=system_prompt,
            )
            if generated:
                state["draft_answer"] = generated
                return state

        state["draft_answer"] = self.build_extractive_answer(
            question, passages, state.get("related_papers_from_graph", []), language=lang
        )
        return state

    def synthesize_answer_stream(self, state: ResearchAgentState, prompt_override: Optional[str] = None) -> Iterator[Dict]:
        """Streaming variant of Node 3 yielding thinking/token/error/fallback events."""
        question = state["question"]
        passages = state.get("retrieved_passages", [])
        lang = state.get("language") or getattr(settings, "llm_language", "vi")

        if not passages:
            msg = (
                "Không tìm thấy đoạn trích phù hợp trong thư viện tài liệu đã đánh chỉ mục. "
                "Vui lòng nạp thêm bài báo ArXiv hoặc tải PDF lên."
                if (lang or "").lower().startswith("vi")
                else "No relevant passages were found in the indexed research papers. Please ingest relevant ArXiv papers first."
            )
            state["draft_answer"] = msg
            yield {"type": "token", "text": msg}
            return

        system_prompt = get_synthesis_system_prompt(lang)
        answer_parts: List[str] = []
        stream_error: Optional[str] = None
        if self.llm.is_configured:
            t0 = time.perf_counter()
            first_token_at: Optional[float] = None
            try:
                for kind, text in self.llm.stream(
                    prompt_override or self.build_synthesis_prompt(question, passages),
                    temperature=0.1,
                    system=system_prompt,
                ):
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                        state["ttft_ms"] = round((first_token_at - t0) * 1000)
                    if kind == "token":
                        answer_parts.append(text)
                    yield {"type": kind, "text": text}
            except Exception as exc:
                stream_error = str(exc)
                state["is_partial"] = bool(answer_parts)
                yield {"type": "error", "message": f"Stream interrupted: {stream_error}"}

            state["llm_ms"] = round((time.perf_counter() - t0) * 1000)

            answer = "".join(answer_parts).strip()
            if answer:
                state["draft_answer"] = answer
                return
            reason = stream_error or self.llm.last_error or "the model returned an empty answer"
        else:
            reason = "no LLM is configured"

        fallback = self.build_extractive_answer(
            question, passages, state.get("related_papers_from_graph", []), language=lang
        )
        state["draft_answer"] = fallback
        yield {
            "type": "fallback",
            "message": f"LLM unavailable ({reason}). Showing extractive synthesis instead.",
            "text": fallback,
        }

    def verify_grounding(self, state: ResearchAgentState) -> ResearchAgentState:
        """
        Node 4 (Hallucination & Citation Guard): Verify that cited paper IDs in the answer
        exist in the retrieved context and compute a grounding confidence score.
        """
        answer = state.get("draft_answer", "")
        passages = state.get("retrieved_passages", [])
        if not passages:
            state["is_grounded"] = False
            state["grounding_score"] = 0.0
            state["verification_notes"] = "No retrieved context available."
            return state

        valid_paper_ids = {p.chunk.paper_id for p in passages}
        valid_normalized = {normalize_arxiv_citation_id(pid) for pid in valid_paper_ids} | valid_paper_ids

        cited_brackets = extract_citation_ids(answer, valid_ids=valid_paper_ids)

        if not cited_brackets:
            state["is_grounded"] = False
            state["grounding_score"] = 0.0
            state["verification_notes"] = "Answer did not include explicit inline citation tags."
            return state

        verified_citations = [
            cid for cid in cited_brackets
            if cid in valid_paper_ids or normalize_arxiv_citation_id(cid) in valid_normalized
        ]
        id_score = len(verified_citations) / len(cited_brackets)

        # Lexical & technical-term evidence support check (cross-lingual safe for VI answers over EN sources)
        context_text = " ".join(
            f"{p.chunk.paper_title} {p.chunk.section_title} {p.chunk.content}".lower()
            for p in passages
        )
        context_tokens = set(re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", context_text))
        context_words = set(re.findall(r"\b\w{4,}\b", context_text))

        # Remove citation brackets before measuring lexical support so citation tags alone cannot fake overlap
        answer_without_tags = strip_citation_spans(answer)
        answer_words = set(re.findall(r"\b\w{4,}\b", answer_without_tags.lower()))
        lexical_overlap = len(answer_words & context_words) / max(1, len(answer_words)) if answer_words else 1.0

        # For cross-lingual answers (e.g. Vietnamese prose citing English papers), compare preserved
        # ASCII technical terms / acronyms / numbers in the answer against the English source tokens.
        ascii_answer_terms = {
            tok for tok in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", answer_without_tags.lower())
            if len(tok) >= 3 or any(ch.isdigit() for ch in tok)
        }
        has_non_ascii = any(ord(ch) > 127 for ch in answer_without_tags)
        lang = (state.get("language") or "vi").lower()
        is_cross_lingual = has_non_ascii or not lang.startswith("en")

        if is_cross_lingual and ascii_answer_terms:
            tech_overlap = len(ascii_answer_terms & context_tokens) / len(ascii_answer_terms)
            effective_overlap = max(lexical_overlap, tech_overlap)
        else:
            effective_overlap = lexical_overlap

        min_overlap = 0.20 if is_cross_lingual else 0.25
        score = 0.7 * id_score + 0.3 * min(1.0, effective_overlap * 2.0)
        state["grounding_score"] = round(score, 2)
        state["is_grounded"] = id_score >= 0.8 and effective_overlap >= min_overlap
        state["verification_notes"] = (
            f"Verified {len(verified_citations)}/{len(cited_brackets)} citations "
            f"(evidence overlap: {round(effective_overlap * 100)}%)."
        )
        return state
