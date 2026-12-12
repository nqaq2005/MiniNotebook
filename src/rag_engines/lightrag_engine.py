import asyncio
import base64
import contextvars
import importlib.util
import inspect
import json
import logging
import os
import re
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, Iterator, List, Optional, Tuple, TypeVar, cast

import httpx

from src.agent.nodes import AgentNodes, LLMClient
from src.agent.state import ResearchAgentState
from src.agent.workflow import passage_to_dict
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import EmbedderProtocol, get_default_embedder, tokenize_scientific_text
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.arxiv_html_parser import ArxivHTMLParser, is_arxiv_paper_id
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import cleanup_paper_disk_files, infer_pdf_title, sanitize_local_paper_id
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk, SynthesisResponse
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)
T = TypeVar("T")

VALID_LIGHTRAG_MODES = ("local", "global", "hybrid", "mix", "naive")
_EMPTY_KEYWORDS_JSON = '{"high_level_keywords": [], "low_level_keywords": []}'
_CHUNK_ID_MARKER_RE = re.compile(r"chunk_id:\s*([^\]|\n]+)")
_SOURCE_TAG_LINE_RE = re.compile(r"\[SOURCE_TAG:[^\]]*\]")
_CHUNK_SECTION_SPLIT_RE = re.compile(r"-{3,}\s*(?:Document Chunks|Sources|Text Chunks)[^-]*-{3,}", re.IGNORECASE)

_ACTIVE_LLM_CLIENT: contextvars.ContextVar[Optional[LLMClient]] = contextvars.ContextVar(
    "_mininotebook_active_llm", default=None
)
_EMBED_IS_QUERY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_mininotebook_embed_is_query", default=False
)
_ENGINE_REGISTRY: Dict[str, "weakref.ref[LightRAGEngine]"] = {}


class _LightRAGIndexingError(RuntimeError):
    """Raised when LightRAG/LLM indexing fails after document parsing already succeeded."""


class _EngineMethodProxy:
    """Deepcopy- and pickle-safe async callback proxy delegating to a registered LightRAGEngine."""

    def __init__(self, engine_id: str, method_name: str) -> None:
        self.engine_id = engine_id
        self.method_name = method_name

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_EngineMethodProxy":
        return _EngineMethodProxy(self.engine_id, self.method_name)

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        ref = _ENGINE_REGISTRY.get(self.engine_id)
        engine = ref() if ref is not None else None
        if engine is None:
            raise RuntimeError(f"LightRAGEngine '{self.engine_id}' has been closed or garbage-collected.")
        return await getattr(engine, self.method_name)(*args, **kwargs)


@dataclass
class _QueryParamShim:
    mode: str = "hybrid"
    only_need_context: bool = True
    top_k: int = 20


@dataclass
class _EmbeddingFuncShim:
    embedding_dim: int
    max_token_size: int
    func: Callable[[List[str]], Coroutine[Any, Any, Any]]

    async def __call__(self, texts: List[str]) -> Any:
        return await self.func(texts)


class _AsyncLoopRunner:
    """Persistent background event-loop runner on a dedicated daemon thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

    def _ensure_started(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop and not self._loop.is_closed() and self._thread and self._thread.is_alive():
                return self._loop
            ready = threading.Event()
            holder: List[asyncio.AbstractEventLoop] = []

            def _run_loop() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                holder.append(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(loop)
                        for task in pending:
                            task.cancel()
                        if pending:
                            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    except Exception:
                        pass
                    loop.close()

            thread = threading.Thread(target=_run_loop, name="mininotebook-lightrag-loop", daemon=True)
            thread.start()
            ready.wait(timeout=5.0)
            if not holder:
                raise RuntimeError("Failed to start background asyncio event loop for LightRAGEngine.")
            self._loop, self._thread = holder[0], thread
            return self._loop

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        loop = self._ensure_started()
        try:
            if asyncio.get_running_loop() is loop:
                raise RuntimeError("_AsyncLoopRunner.run() cannot block synchronously from inside its own event loop.")
        except RuntimeError as exc:
            if "cannot block" in str(exc):
                raise
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    def close(self) -> None:
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
        if loop and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=3.0)


def _sanitize_id_token(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", raw.strip()) or "doc"


def _detect_image_mime_and_b64(image_data: Any) -> Optional[Tuple[str, str]]:
    if image_data is None:
        return None
    if isinstance(image_data, (bytes, bytearray)):
        if not image_data:
            return None
        mime = "image/png" if bytes(image_data).startswith(b"\x89PNG") else "image/jpeg"
        return mime, base64.b64encode(bytes(image_data)).decode("ascii")
    if isinstance(image_data, Path) or (
        isinstance(image_data, str) and len(image_data) < 1024 and not image_data.startswith("data:") and "\n" not in image_data
    ):
        try:
            p = Path(image_data).expanduser().resolve()
            allowed_roots = (settings.parsed_md_dir, settings.raw_pdf_dir, settings.lightrag_working_dir)
            if p.is_file():
                if not any(p.is_relative_to(Path(r).resolve()) for r in allowed_roots):
                    logger.warning("Refusing to read image outside data directories: %s", p)
                    return None
                raw = p.read_bytes()
                if not raw:
                    return None
                ext = p.suffix.lower()
                mime = "image/png" if (ext == ".png" or raw.startswith(b"\x89PNG")) else ("image/webp" if ext == ".webp" else "image/jpeg")
                return mime, base64.b64encode(raw).decode("ascii")
        except OSError:
            pass
    if isinstance(image_data, str) and image_data.strip():
        s = image_data.strip()
        if s.startswith("data:"):
            m = re.match(r"^data:([^;]+);base64,(.+)$", s, re.DOTALL)
            if m:
                return m.group(1).strip(), re.sub(r"\s+", "", m.group(2))
        return "image/jpeg", re.sub(r"\s+", "", s)
    return None


class LightRAGEngine:
    """Pluggable Multimodal Graph-RAG engine wrapping LightRAG and optional RAG-Anything."""

    SIDECAR_FILENAME = "mininotebook_chunks.json"

    def __init__(
        self,
        working_dir: Optional[Path] = None,
        embedder: Optional[EmbedderProtocol] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        citation_graph: Optional[CitationGraphStore] = None,
        llm_client: Optional[LLMClient] = None,
        fetcher: Optional[ArxivFetcher] = None,
        parser: Optional[AcademicPDFParser] = None,
        html_parser: Optional[ArxivHTMLParser] = None,
        chunker: Optional[SectionAwareChunker] = None,
        lightrag_instance: Optional[Any] = None,
        rag_anything_instance: Optional[Any] = None,
    ):
        self.embedder: EmbedderProtocol = embedder or get_default_embedder()
        self.base_working_dir = Path(working_dir or settings.lightrag_working_dir)
        model_tag = getattr(self.embedder, "model_name", None) or type(self.embedder).__name__
        self.working_dir = self.base_working_dir / f"{_sanitize_id_token(str(model_tag))}_{self.embedder.dimension}"
        self.working_dir.mkdir(parents=True, exist_ok=True)

        self._reranker: Optional[CrossEncoderReranker] = reranker
        self.citation_graph: CitationGraphStore = citation_graph or CitationGraphStore()
        self.llm_client: LLMClient = llm_client or LLMClient(reasoning_effort="off")
        self.fetcher: ArxivFetcher = fetcher or ArxivFetcher()
        self.parser: AcademicPDFParser = parser or AcademicPDFParser()
        self.html_parser: ArxivHTMLParser = html_parser or ArxivHTMLParser()
        self.chunker: SectionAwareChunker = chunker or SectionAwareChunker()

        self._lightrag: Optional[Any] = lightrag_instance or (getattr(rag_anything_instance, "lightrag", None) if rag_anything_instance else None)
        self._rag_anything: Optional[Any] = rag_anything_instance
        self._lock = threading.RLock()
        self._storage_io_lock = threading.RLock()
        self._async_init_lock: Optional[asyncio.Lock] = None
        self._loop_runner = _AsyncLoopRunner()
        self._engine_id = uuid.uuid4().hex
        _ENGINE_REGISTRY[self._engine_id] = weakref.ref(self)

        self.sidecar_path = self.working_dir / self.SIDECAR_FILENAME
        self.chunks_by_id: Dict[str, SectionChunk] = {}
        self.parents_by_id: Dict[str, str] = {}
        self.doc_ids_by_paper: Dict[str, List[str]] = {}
        self._load_sidecar()

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(use_cross_encoder=True)
        return self._reranker

    @reranker.setter
    def reranker(self, value: Optional[CrossEncoderReranker]) -> None:
        self._reranker = value

    def close(self) -> None:
        if self._lightrag is not None and hasattr(self._lightrag, "finalize_storages"):
            try:
                self._loop_runner.run(self._lightrag.finalize_storages())
            except Exception as exc:
                logger.debug("LightRAG finalize_storages() skipped during close: %s", exc)
        _ENGINE_REGISTRY.pop(self._engine_id, None)
        self._loop_runner.close()

    def reload_storage(self, flush_existing: bool = False) -> None:
        """Reset in-memory LightRAG/RAG-Anything instances and reload sidecar after external disk updates (e.g., DriveSync pull).

        By default (`flush_existing=False`), stale in-memory storage handles are dropped without calling
        `finalize_storages()` so they cannot overwrite files that were just pulled from Google Drive.
        """
        with self._storage_io_lock:
            if flush_existing and self._lightrag is not None and hasattr(self._lightrag, "finalize_storages"):
                try:
                    self._loop_runner.run(self._lightrag.finalize_storages())
                except Exception as exc:
                    logger.debug("LightRAG finalize_storages() skipped during reload_storage: %s", exc)
            self._lightrag = None
            self._rag_anything = None
            self._load_sidecar()

    def _load_sidecar(self) -> None:
        with self._lock:
            if not self.sidecar_path.exists():
                self.chunks_by_id = {}
                self.parents_by_id = {}
                self.doc_ids_by_paper = {}
                return
            try:
                raw = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
                loaded_chunks: Dict[str, SectionChunk] = {}
                for payload in (raw.get("chunks_by_id") or {}).values():
                    if isinstance(payload, dict):
                        chunk = SectionChunk(**payload)
                        loaded_chunks[chunk.chunk_id] = chunk
                self.chunks_by_id = loaded_chunks
                self.parents_by_id = {
                    str(pid): str(txt)
                    for pid, txt in (raw.get("parents_by_id") or {}).items()
                    if isinstance(txt, str) and txt.strip()
                }
                doc_ids: Dict[str, List[str]] = {
                    str(pid): [str(x) for x in ids]
                    for pid, ids in (raw.get("doc_ids_by_paper") or {}).items()
                    if isinstance(ids, list)
                }
                for cid, chunk in self.chunks_by_id.items():
                    bucket = doc_ids.setdefault(chunk.paper_id, [])
                    if cid not in bucket:
                        bucket.append(cid)
                self.doc_ids_by_paper = doc_ids
            except Exception as exc:
                logger.warning("Failed to load LightRAG chunk sidecar '%s': %s", self.sidecar_path, exc)

    def _save_sidecar(self) -> None:
        with self._lock:
            self.working_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "chunks_by_id": {cid: c.model_dump() for cid, c in self.chunks_by_id.items()},
                "parents_by_id": self.parents_by_id,
                "doc_ids_by_paper": self.doc_ids_by_paper,
            }
            tmp = self.sidecar_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.sidecar_path)

    async def _async_embed(self, texts: List[str]) -> Any:
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("LightRAG embedding callback requires 'numpy'.") from exc
        text_list = [str(t) for t in texts]
        dim = self.embedder.dimension
        if not text_list:
            return np.zeros((0, dim), dtype=np.float32)
        if _EMBED_IS_QUERY.get() and hasattr(self.embedder, "embed_query"):
            vecs = await asyncio.to_thread(lambda: [self.embedder.embed_query(t) for t in text_list])
            arr = np.asarray(vecs, dtype=np.float32)
        else:
            arr = np.asarray(await asyncio.to_thread(self.embedder.embed_documents, text_list), dtype=np.float32)
        return arr.reshape(len(text_list), dim) if arr.ndim == 1 else arr

    def _build_embedding_func(self) -> Any:
        dim = self.embedder.dimension
        proxy = _EngineMethodProxy(self._engine_id, "_async_embed")
        try:
            from lightrag.utils import EmbeddingFunc
            return EmbeddingFunc(embedding_dim=dim, max_token_size=8192, func=proxy)
        except ImportError:
            return _EmbeddingFuncShim(embedding_dim=dim, max_token_size=8192, func=proxy)

    @staticmethod
    def _fold_history_into_prompt(prompt: str, history_messages: Optional[List[Dict[str, Any]]]) -> str:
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
        return f"Conversation History:\n" + "\n".join(lines) + f"\n\nCurrent Input:\n{prompt}" if lines else prompt

    async def _llm_model_func(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> str:
        is_kw = bool(kwargs.get("keyword_extraction"))
        client = _ACTIVE_LLM_CLIENT.get() or self.llm_client
        if not client.is_configured:
            if is_kw:
                return _EMPTY_KEYWORDS_JSON
            raise RuntimeError("LightRAG graph indexing requires a configured LLM (set LLM_PROVIDER/LLM_MODEL/API key or LLM_BASE_URL).")

        full_prompt = self._fold_history_into_prompt(prompt, history_messages)
        temperature = float(kwargs.get("temperature", 0.1))
        call_exc: Optional[Exception] = None
        generated = ""
        try:
            generated = await asyncio.to_thread(
                lambda: "".join(t for k, t in client.stream(full_prompt, temperature, system_prompt) if k == "token").strip()
            )
        except Exception as exc:
            call_exc = exc
            logger.warning("LightRAG LLM callback failed: %s", exc)

        if not generated:
            if is_kw:
                return _EMPTY_KEYWORDS_JSON
            raise RuntimeError(f"LightRAG LLM call failed: {client.last_error or call_exc or 'empty response'}")
        return generated

    def _build_vlm_llm_client(self, active_llm: LLMClient) -> LLMClient:
        vlm_model = settings.vlm_model.strip() or active_llm.model_name
        override_url = settings.vlm_base_url.strip()
        vlm_base_url = override_url or active_llm.base_url
        low = vlm_base_url.lower()
        is_gemini_url = any(tok in low for tok in ("generativelanguage.googleapis.com", "/v1beta/models", ":generatecontent", ":streamgeneratecontent"))

        if override_url and override_url != active_llm.base_url:
            if is_gemini_url:
                vlm_provider = "gemini"
                api_key = LLMClient._pick_valid_key(settings.gemini_api_key, settings.custom_api_key, active_llm.api_key)
            else:
                vlm_provider = "custom"
                api_key = LLMClient._pick_valid_key(settings.custom_api_key, settings.openai_api_key, active_llm.api_key)
        else:
            vlm_provider = "gemini" if is_gemini_url else active_llm.provider
            api_key = active_llm.api_key

        return LLMClient(
            api_key=api_key, model_name=vlm_model, provider=vlm_provider, base_url=vlm_base_url,
            timeout=active_llm.timeout, max_tokens=active_llm.max_tokens,
            reasoning_effort=active_llm.reasoning_effort, transport=active_llm.transport,
        )

    @staticmethod
    def _is_local_ollama(client: Optional[LLMClient]) -> bool:
        if client is None:
            return False
        if client.provider == "ollama":
            return True
        url = (client.base_url or "").lower()
        return ":11434" in url and any(h in url for h in ("localhost", "127.0.0.1", "::1", "host.docker.internal", "//ollama:"))

    @staticmethod
    def _messages_have_images(messages: Optional[List[Dict[str, Any]]]) -> bool:
        return any(
            isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image")
            for msg in (messages or []) if isinstance(msg, dict) and isinstance(msg.get("content"), list)
            for part in msg["content"]
        )

    async def _vision_model_func(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[List[Dict[str, Any]]] = None,
        image_data: Optional[Any] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> str:
        norm_img = _detect_image_mime_and_b64(image_data)
        if norm_img is None and not self._messages_have_images(messages):
            if messages and not prompt:
                texts, sys_p = [], system_prompt
                for m in messages:
                    if not isinstance(m, dict):
                        continue
                    c = m.get("content", "")
                    val = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text") if isinstance(c, list) else str(c)
                    if m.get("role") == "system" and not sys_p:
                        sys_p = val
                    elif val.strip():
                        texts.append(val.strip())
                return await self._llm_model_func("\n\n".join(texts), system_prompt=sys_p, history_messages=history_messages, **kwargs)
            return await self._llm_model_func(prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs)

        try:
            vlm = self._build_vlm_llm_client(_ACTIVE_LLM_CLIENT.get() or self.llm_client)
        except Exception as exc:
            logger.warning("Invalid VLM configuration: %s", exc)
            return ""
        if not vlm.is_configured:
            return ""

        temperature = float(kwargs.get("temperature", 0.1))
        timeout_cfg = httpx.Timeout(vlm.timeout, connect=20.0, write=30.0, pool=30.0)
        url = vlm.resolve_endpoint_url(stream=False)
        headers = {"Content-Type": "application/json"}

        def _post_sync(req_url: str, payload: Dict[str, Any], hdrs: Dict[str, str]) -> httpx.Response:
            with httpx.Client(timeout=timeout_cfg, transport=vlm.transport) as cli:
                return cli.post(req_url, json=payload, headers=hdrs)

        try:
            if vlm.is_openai_compatible:
                if LLMClient._is_valid_key(vlm.api_key):
                    headers["Authorization"] = f"Bearer {vlm.api_key}"
                if messages:
                    req_messages = messages
                else:
                    req_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
                        {"role": hm["role"], "content": hm["content"]}
                        for hm in (history_messages or []) if isinstance(hm, dict) and hm.get("role") and hm.get("content")
                    ]
                    assert norm_img is not None
                    user_content: List[Dict[str, Any]] = ([{"type": "text", "text": prompt}] if prompt else []) + [
                        {"type": "image_url", "image_url": {"url": f"data:{norm_img[0]};base64,{norm_img[1]}"}}
                    ]
                    req_messages.append({"role": "user", "content": user_content})
                payload: Dict[str, Any] = {"model": vlm.model_name, "messages": req_messages, "temperature": temperature, "stream": False}
                if vlm.max_tokens and vlm.max_tokens > 0:
                    payload["max_tokens"] = vlm.max_tokens
                if self._is_local_ollama(vlm) and (vlm.reasoning_effort or "").lower() in ("off", "none"):
                    payload["think"] = False
                resp = await asyncio.to_thread(_post_sync, url, payload, headers)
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
                    if m.get("role") == "system" and isinstance(c, str) and not eff_sys:
                        eff_sys = c
                    elif isinstance(c, str) and c.strip():
                        parts.append({"text": c})
                    elif isinstance(c, list):
                        for it in c:
                            if not isinstance(it, dict):
                                continue
                            if it.get("type") == "text" and it.get("text"):
                                parts.append({"text": str(it["text"])})
                            elif it.get("type") == "image_url":
                                parsed = _detect_image_mime_and_b64((it.get("image_url") or {}).get("url"))
                                if parsed:
                                    parts.append({"inline_data": {"mime_type": parsed[0], "data": parsed[1]}})
            else:
                full_text = self._fold_history_into_prompt(prompt, history_messages)
                if full_text:
                    parts.append({"text": full_text})
                if norm_img is not None:
                    parts.append({"inline_data": {"mime_type": norm_img[0], "data": norm_img[1]}})
            if not parts:
                return ""
            gen_cfg: Dict[str, Any] = {"temperature": temperature}
            if vlm.max_tokens and vlm.max_tokens > 0:
                gen_cfg["maxOutputTokens"] = vlm.max_tokens
            payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}
            if eff_sys:
                payload["systemInstruction"] = {"parts": [{"text": eff_sys}]}
            resp = await asyncio.to_thread(_post_sync, url, payload, headers)
            if resp.status_code >= 400:
                logger.warning("Gemini VLM HTTP %s: %s", resp.status_code, resp.text[:250])
                return ""
            out = [p.get("text", "") for cand in resp.json().get("candidates") or [] for p in (cand.get("content") or {}).get("parts") or [] if not p.get("thought") and p.get("text")]
            return "".join(out).strip()
        except Exception as exc:
            logger.warning("VLM multimodal call failed: %s", exc)
            return ""

    async def _ensure_backends_async(self) -> None:
        if self._lightrag is not None:
            return
        if self._async_init_lock is None:
            self._async_init_lock = asyncio.Lock()
        async with self._async_init_lock:
            if self._lightrag is not None:
                return
            try:
                from lightrag import LightRAG
            except ImportError as exc:
                raise ImportError("LightRAG engine requires 'lightrag-hku'. Install: pip install lightrag-hku raganything") from exc

            if type(self.embedder).__name__ == "HashingEmbedder":
                logger.warning("LightRAGEngine is initializing with HashingEmbedder; graph vector retrieval will not be semantic.")
            embedding_func = self._build_embedding_func()
            llm_proxy = _EngineMethodProxy(self._engine_id, "_llm_model_func")
            vision_proxy = _EngineMethodProxy(self._engine_id, "_vision_model_func")

            os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            self.working_dir.mkdir(parents=True, exist_ok=True)
            lightrag_kwargs: Dict[str, Any] = {
                "working_dir": str(self.working_dir),
                "llm_model_func": llm_proxy,
                "embedding_func": embedding_func,
            }
            active_llm = _ACTIVE_LLM_CLIENT.get() or self.llm_client
            is_local_ollama = self._is_local_ollama(active_llm)
            try:
                sig_params = inspect.signature(LightRAG.__init__).parameters
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                if is_local_ollama:
                    if "llm_model_max_async" in sig_params or accepts_var_kw:
                        lightrag_kwargs["llm_model_max_async"] = 1
                    if "max_parallel_insert" in sig_params or accepts_var_kw:
                        lightrag_kwargs["max_parallel_insert"] = 1
                desired_gleaning = settings.lightrag_max_gleaning
                if desired_gleaning is None and is_local_ollama:
                    desired_gleaning = 0
                if desired_gleaning is not None and ("entity_extract_max_gleaning" in sig_params or accepts_var_kw):
                    lightrag_kwargs["entity_extract_max_gleaning"] = max(0, int(desired_gleaning))
            except (TypeError, ValueError):
                pass
            inst = LightRAG(**lightrag_kwargs)
            if hasattr(inst, "initialize_storages"):
                await inst.initialize_storages()
            try:
                from lightrag.kg.shared_storage import initialize_pipeline_status
                await initialize_pipeline_status()
            except ImportError:
                pass
            self._lightrag = inst

            if self._rag_anything is None:
                try:
                    from raganything import RAGAnything, RAGAnythingConfig
                    ra_cfg = RAGAnythingConfig(
                        working_dir=str(self.working_dir), parser=settings.rag_anything_parser,
                        enable_image_processing=settings.rag_anything_enable_image,
                        enable_table_processing=settings.rag_anything_enable_table,
                        enable_equation_processing=settings.rag_anything_enable_equation,
                    )
                    self._rag_anything = RAGAnything(
                        config=ra_cfg, lightrag=self._lightrag, llm_model_func=llm_proxy,
                        vision_model_func=vision_proxy, embedding_func=embedding_func,
                    )
                except Exception as exc:
                    if not isinstance(exc, ImportError):
                        logger.warning("Failed to initialize optional RAGAnything (%s); using LightRAG directly.", exc)
                    self._rag_anything = None

    @staticmethod
    def _format_provenance_chunk(chunk: SectionChunk, paper_title: Optional[str] = None) -> str:
        tag = RetrievedPassage(chunk=chunk).citation_tag
        return f"[SOURCE_TAG: {tag} | Title: {paper_title or chunk.paper_title} | chunk_id: {chunk.chunk_id}]\n{chunk.content}"

    @staticmethod
    def _content_list_to_chunks_and_tagged_items(
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        chunker: Optional[SectionAwareChunker] = None,
        max_chars: Optional[int] = None,
    ) -> Tuple[List[SectionChunk], List[Dict[str, Any]]]:
        chunks, tagged_items, _ = LightRAGEngine._content_list_to_parent_child_items(
            paper=paper, content_list=content_list, chunker=chunker, max_chars=max_chars
        )
        return chunks, tagged_items

    @staticmethod
    def _content_list_to_parent_child_items(
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        chunker: Optional[SectionAwareChunker] = None,
        max_chars: Optional[int] = None,
    ) -> Tuple[List[SectionChunk], List[Dict[str, Any]], Dict[str, str]]:
        chunks: List[SectionChunk] = []
        tagged_items: List[Dict[str, Any]] = []
        parents_by_id: Dict[str, str] = {}
        heading_stack: List[Tuple[int, str]] = []
        current_path: List[str] = ["Introduction / Overview"]
        pending_path: List[str] = ["Introduction / Overview"]
        current_section = pending_section = "Introduction / Overview"
        safe_pid = _sanitize_id_token(paper.paper_id)
        active_chunker = chunker or SectionAwareChunker()
        use_parent_child = (max_chars is None) and (getattr(active_chunker, "chunking_mode", "parent_child") == "parent_child")
        char_limit = max(200, max_chars or (active_chunker.parent_max_chars if use_parent_child else settings.chunk_max_chars))
        child_limit = max(200, getattr(active_chunker, "child_max_chars", 900))
        child_overlap = min(getattr(active_chunker, "overlap_chars", 200), max(0, child_limit // 4))
        counter, parent_counter, pending_parts, pending_pages = 0, 0, [], []

        def _make_chunk(
            cid: str,
            section: str,
            section_path: List[str],
            pages: List[int],
            body: str,
            image_path: Optional[str] = None,
            parent_id: Optional[str] = None,
        ) -> SectionChunk:
            return SectionChunk(
                chunk_id=cid,
                paper_id=paper.paper_id,
                paper_title=paper.title,
                section_title=section,
                section_path=list(section_path),
                parent_id=parent_id,
                page_numbers=pages,
                content=body,
                token_estimate=max(1, len(body) // 4),
                image_path=image_path,
            )

        def _flush_pending() -> None:
            nonlocal counter, parent_counter, pending_parts, pending_pages
            if not pending_parts:
                return
            body = "\n\n".join(pending_parts).strip()
            pages = sorted(set(pending_pages)) or [1]
            sec_title = pending_section
            sec_path = list(pending_path)
            pending_parts, pending_pages = [], []
            if not body:
                return

            if use_parent_child and len(body) > child_limit and hasattr(active_chunker, "_split_text_with_overlap"):
                child_texts = active_chunker._split_text_with_overlap(body, limit=child_limit, overlap=child_overlap)
                if len(child_texts) > 1:
                    pid = f"{safe_pid}_mm_p{parent_counter}"
                    parent_counter += 1
                    parents_by_id[pid] = body
                    for ct in child_texts:
                        ct = ct.strip()
                        if not ct:
                            continue
                        chunks.append(_make_chunk(f"{safe_pid}_mm_{counter}", sec_title, sec_path, pages, ct, parent_id=pid))
                        counter += 1
                    parent_stub = _make_chunk(pid, sec_title, sec_path, pages, body)
                    tagged_items.append({
                        "type": "text",
                        "text": LightRAGEngine._format_provenance_chunk(parent_stub, paper.title),
                        "page_idx": max(0, pages[0] - 1),
                    })
                    return

            chunk = _make_chunk(f"{safe_pid}_mm_{counter}", sec_title, sec_path, pages, body)
            counter += 1
            chunks.append(chunk)
            tagged_items.append({
                "type": "text",
                "text": LightRAGEngine._format_provenance_chunk(chunk, paper.title),
                "page_idx": max(0, pages[0] - 1),
            })

        if paper.abstract:
            abs_c = _make_chunk(f"{safe_pid}_abstract_0", "Abstract", ["Abstract"], [1], paper.abstract.strip())
            chunks.append(abs_c)
            tagged_items.append({"type": "text", "text": LightRAGEngine._format_provenance_chunk(abs_c, paper.title), "page_idx": 0})

        for raw in content_list:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            btype = str(item.get("type") or "text").lower()
            if btype == "discarded":
                continue
            try:
                page_num = max(1, int(item["page_idx"]) + 1) if item.get("page_idx") is not None else max(1, int(item.get("page") or item.get("page_number") or 1))
            except (TypeError, ValueError):
                page_num = 1

            text_val = str(item.get("text") or "").strip()
            if btype == "text" and item.get("text_level") and text_val:
                cand = text_val.lstrip("#* ").rstrip("* ").strip()
                if 1 < len(cand) <= 100:
                    _flush_pending()
                    try:
                        lvl = max(1, int(item.get("text_level") or 1))
                    except (TypeError, ValueError):
                        lvl = 1
                    current_path = SectionAwareChunker.update_heading_stack(heading_stack, lvl, cand)
                    pending_path = list(current_path)
                    current_section = pending_section = " > ".join(current_path)
                    continue
            if active_chunker._should_skip_section(current_section, current_path):
                continue

            if btype not in ("image", "table", "equation"):
                if not text_val:
                    if btype == "list":
                        items_raw = item.get("list_items") or []
                        if isinstance(items_raw, list):
                            text_val = "\n".join(f"- {str(it).strip()}" for it in items_raw if str(it).strip())
                        else:
                            text_val = str(items_raw).strip()
                    elif btype == "code":
                        cap = item.get("code_caption") or []
                        cap_s = (" ".join(cap) if isinstance(cap, list) else str(cap or "")).strip()
                        cbody = str(item.get("code_body") or "").strip()
                        parts = ([f"Code: {cap_s}"] if cap_s else []) + ([f"```\n{cbody}\n```"] if cbody else [])
                        text_val = "\n".join(parts).strip()
                if not text_val:
                    continue
                text_pieces = (
                    active_chunker._split_text_with_overlap(text_val, limit=char_limit)
                    if len(text_val) > char_limit and hasattr(active_chunker, "_split_text_with_overlap")
                    else [text_val]
                )
                for piece in text_pieces:
                    piece = piece.strip()
                    if not piece:
                        continue
                    if pending_parts and (pending_section != current_section or sum(len(p) for p in pending_parts) + len(piece) + 2 * len(pending_parts) > char_limit):
                        _flush_pending()
                    pending_section = current_section
                    pending_path = list(current_path)
                    pending_parts.append(piece)
                    pending_pages.append(page_num)
                continue

            _flush_pending()
            sec_label, body_parts = current_section, []
            img_path_val: Optional[str] = None
            if btype == "image":
                sec_label = f"{current_section} (Figure)"
                img_path_val = str(item.get("img_path") or item.get("image_path") or "").strip() or None
                caps = item.get("image_caption") or item.get("img_caption") or []
                foots = item.get("image_footnote") or item.get("img_footnote") or []
                cap_s = (" ".join(caps) if isinstance(caps, list) else str(caps or "")).strip()
                foot_s = (" ".join(foots) if isinstance(foots, list) else str(foots or "")).strip()
                if cap_s:
                    body_parts.append(f"Figure Caption: {cap_s}")
                if foot_s:
                    body_parts.append(f"Figure Note: {foot_s}")
                if text_val:
                    body_parts.append(text_val)
                if not body_parts and img_path_val:
                    body_parts.append(f"Figure on page {page_num} ({Path(img_path_val).name})")
            elif btype == "table":
                sec_label = f"{current_section} (Table)"
                caps, foots = item.get("table_caption") or [], item.get("table_footnote") or []
                cap_s = (" ".join(caps) if isinstance(caps, list) else str(caps or "")).strip()
                foot_s = (" ".join(foots) if isinstance(foots, list) else str(foots or "")).strip()
                tbody = str(item.get("table_body") or text_val or "").strip()
                if cap_s:
                    body_parts.append(f"Table Caption: {cap_s}")
                if tbody:
                    body_parts.append(tbody)
                if foot_s:
                    body_parts.append(f"Table Note: {foot_s}")
            else:
                sec_label = f"{current_section} (Equation)"
                eq = str(item.get("latex") or text_val or "").strip()
                if eq:
                    body_parts.append(eq)

            body = "\n".join(p for p in body_parts if p).strip()
            if not body:
                continue
            chunk = _make_chunk(f"{safe_pid}_mm_{counter}", sec_label, current_path, [page_num], body, image_path=img_path_val)
            counter += 1
            chunks.append(chunk)
            header = f"[SOURCE_TAG: {RetrievedPassage(chunk=chunk).citation_tag} | Title: {paper.title} | chunk_id: {chunk.chunk_id}]"
            if btype == "image":
                ex = item.get("image_caption") or item.get("img_caption") or []
                item["image_caption"] = [header] + [c for c in (list(ex) if isinstance(ex, list) else [str(ex)]) if c]
            elif btype == "table":
                ex = item.get("table_caption") or []
                item["table_caption"] = [header] + [c for c in (list(ex) if isinstance(ex, list) else [str(ex)]) if c]
            else:
                item["text"] = f"{header}\n{body}"
            tagged_items.append(item)

        _flush_pending()
        return chunks, tagged_items, parents_by_id

    async def _prune_stuck_doc_status_async(self) -> int:
        """Purge orphaned PENDING/PROCESSING/FAILED doc_status entries left by crashed runs.

        LightRAG automatically replays every non-processed entry in `kv_store_doc_status.json`
        on the next `ainsert()`/`insert_content_list()`. Pruning stale entries before ingesting
        a new paper prevents single-file ingests from re-processing dozens of zombie documents.
        """
        lr = self._lightrag
        if lr is None:
            return 0
        doc_status = getattr(lr, "doc_status", None)
        if doc_status is None:
            return 0

        stale_ids: List[str] = []
        if hasattr(doc_status, "get_docs_by_status"):
            try:
                from lightrag.base import DocStatus
                target_statuses: List[Any] = [DocStatus.PENDING, DocStatus.PROCESSING, DocStatus.FAILED]
            except Exception:
                target_statuses = ["pending", "processing", "failed"]
            for st in target_statuses:
                try:
                    res = await doc_status.get_docs_by_status(st)
                    if isinstance(res, dict):
                        stale_ids.extend(str(k) for k in res.keys())
                except Exception:
                    pass

        if not stale_ids:
            raw_map: Any = None
            if hasattr(doc_status, "get_all"):
                try:
                    raw_map = await doc_status.get_all()
                except Exception:
                    raw_map = None
            if raw_map is None:
                raw_map = getattr(doc_status, "_data", None)
            if isinstance(raw_map, dict):
                for did, entry in list(raw_map.items()):
                    status_val = entry.get("status") if isinstance(entry, dict) else getattr(entry, "status", "")
                    st_str = str(status_val or "").strip().lower()
                    if st_str and "processed" not in st_str:
                        stale_ids.append(str(did))

        stale_ids = list(dict.fromkeys(stale_ids))
        if not stale_ids:
            return 0

        try:
            if hasattr(doc_status, "delete"):
                await doc_status.delete(stale_ids)
            elif isinstance(getattr(doc_status, "_data", None), dict):
                for did in stale_ids:
                    doc_status._data.pop(did, None)
            if hasattr(doc_status, "index_done_callback"):
                await doc_status.index_done_callback()
        except Exception as exc:
            logger.warning("Failed to prune %d stuck doc_status entries: %s", len(stale_ids), exc)
            return 0

        full_docs = getattr(lr, "full_docs", None)
        if full_docs is not None:
            try:
                if hasattr(full_docs, "delete"):
                    await full_docs.delete(stale_ids)
                elif isinstance(getattr(full_docs, "_data", None), dict):
                    for did in stale_ids:
                        full_docs._data.pop(did, None)
                if hasattr(full_docs, "index_done_callback"):
                    await full_docs.index_done_callback()
            except Exception as exc:
                logger.debug("Optional full_docs cleanup skipped during prune: %s", exc)

        logger.warning(
            "Pruned %d stuck LightRAG doc_status entries before ingest (%s%s).",
            len(stale_ids),
            ", ".join(stale_ids[:5]),
            "..." if len(stale_ids) > 5 else "",
        )
        return len(stale_ids)

    async def _insert_chunks_lightrag_async(
        self, paper: PaperMetadata, chunks: List[SectionChunk], parents_by_id: Optional[Dict[str, str]] = None
    ) -> List[str]:
        await self._ensure_backends_async()
        assert self._lightrag is not None
        if not chunks:
            return []
        await self._prune_stuck_doc_status_async()
        parents_map = parents_by_id or {}
        tagged_texts: List[str] = []
        chunk_ids: List[str] = []
        emitted_parents = set()
        for c in chunks:
            if c.parent_id and c.parent_id in parents_map:
                if c.parent_id in emitted_parents:
                    continue
                emitted_parents.add(c.parent_id)
                siblings = [sc for sc in chunks if sc.parent_id == c.parent_id]
                all_pages = sorted({p for sc in siblings for p in sc.page_numbers}) or c.page_numbers
                parent_stub = c.model_copy(update={"chunk_id": c.parent_id, "content": parents_map[c.parent_id], "page_numbers": all_pages})
                tagged_texts.append(self._format_provenance_chunk(parent_stub, paper.title))
                chunk_ids.append(c.parent_id)
            else:
                tagged_texts.append(self._format_provenance_chunk(c, paper.title))
                chunk_ids.append(c.chunk_id)

        if hasattr(self._lightrag, "ainsert"):
            try:
                await self._lightrag.ainsert(tagged_texts, ids=chunk_ids)
            except TypeError:
                try:
                    await self._lightrag.ainsert(tagged_texts)
                except TypeError:
                    for txt in tagged_texts:
                        await self._lightrag.ainsert(txt)
        elif hasattr(self._lightrag, "insert"):
            try:
                await asyncio.to_thread(self._lightrag.insert, tagged_texts, ids=chunk_ids)
            except TypeError:
                await asyncio.to_thread(self._lightrag.insert, tagged_texts)
        else:
            raise RuntimeError("Configured LightRAG instance does not expose 'ainsert' or 'insert'.")

        statuses: Any = None
        try:
            doc_status = getattr(self._lightrag, "doc_status", None)
            if doc_status is not None and hasattr(doc_status, "get_by_ids"):
                statuses = await doc_status.get_by_ids(chunk_ids)
        except Exception:
            statuses = None
        items = list(statuses.values()) if isinstance(statuses, dict) else (statuses if isinstance(statuses, list) else [])
        failed = sum(1 for it in items if "failed" in str(it.get("status") if isinstance(it, dict) else getattr(it, "status", "")).lower())
        if failed > 0:
            if hasattr(self._lightrag, "adelete_by_doc_id"):
                for cid in chunk_ids:
                    try:
                        await self._lightrag.adelete_by_doc_id(cid)
                    except Exception:
                        pass
            raise RuntimeError(f"LightRAG failed to index {failed}/{len(chunk_ids)} chunks for '{paper.paper_id}'. Check LLM/VLM configuration.")
        return chunk_ids

    async def _try_ingest_multimodal_async(
        self, paper: PaperMetadata, pdf_path: Path
    ) -> Optional[Tuple[List[SectionChunk], List[str], Dict[str, str]]]:
        await self._ensure_backends_async()
        ra = self._rag_anything
        if ra is None or not (hasattr(ra, "parse_document") and hasattr(ra, "insert_content_list")):
            return None

        output_dir = settings.parsed_md_dir / paper.paper_id.replace("/", "_")
        doc_id = f"doc_{_sanitize_id_token(paper.paper_id)}"

        # Stage 1: Parse PDF with RAG-Anything (safe to fall back to PyMuPDF4LLM if parsing fails)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            parse_fn = ra.parse_document
            parsed_res = await (
                parse_fn(file_path=str(pdf_path), output_dir=str(output_dir))
                if asyncio.iscoroutinefunction(parse_fn)
                else asyncio.to_thread(parse_fn, file_path=str(pdf_path), output_dir=str(output_dir))
            )
            content_list = parsed_res[0] if isinstance(parsed_res, tuple) else parsed_res
            if not isinstance(content_list, list) or not content_list:
                raise RuntimeError("RAG-Anything parse_document returned an empty content_list.")
            chunks, tagged_items, parents_map = self._content_list_to_parent_child_items(paper, content_list, chunker=self.chunker)
            if not chunks:
                raise RuntimeError("No usable chunks extracted from multimodal content_list.")
        except Exception as exc:
            logger.warning("RAG-Anything multimodal parsing failed for '%s' (%s); falling back to text LightRAG.", paper.paper_id, exc)
            if output_dir.is_dir() and not any(output_dir.iterdir()):
                try:
                    output_dir.rmdir()
                except OSError:
                    pass
            return None

        # Stage 2: Index parsed chunks into LightRAG (do NOT fall back and re-ingest on LLM/index errors)
        await self._prune_stuck_doc_status_async()
        try:
            insert_fn = ra.insert_content_list
            try:
                await (
                    insert_fn(content_list=tagged_items, file_path=str(pdf_path), doc_id=doc_id)
                    if asyncio.iscoroutinefunction(insert_fn)
                    else asyncio.to_thread(insert_fn, content_list=tagged_items, file_path=str(pdf_path), doc_id=doc_id)
                )
            except TypeError:
                await (
                    insert_fn(tagged_items, str(pdf_path))
                    if asyncio.iscoroutinefunction(insert_fn)
                    else asyncio.to_thread(insert_fn, tagged_items, str(pdf_path))
                )
            return chunks, [doc_id] + list(parents_map.keys()) + [c.chunk_id for c in chunks], parents_map
        except Exception as exc:
            logger.warning("RAG-Anything indexing failed for '%s' after parsing succeeded (%s); aborting without re-parsing.", paper.paper_id, exc)
            if self._lightrag and hasattr(self._lightrag, "adelete_by_doc_id"):
                try:
                    await self._lightrag.adelete_by_doc_id(doc_id)
                except Exception:
                    pass
            raise _LightRAGIndexingError(f"LightRAG multimodal indexing failed for '{paper.paper_id}': {exc}") from exc

    def _register_paper_chunks(
        self, paper_id: str, chunks: List[SectionChunk], doc_ids: List[str], parents_by_id: Optional[Dict[str, str]] = None
    ) -> int:
        with self._lock:
            for c in chunks:
                self.chunks_by_id[c.chunk_id] = c
            if parents_by_id:
                self.parents_by_id.update(parents_by_id)
            self.doc_ids_by_paper[paper_id] = list(dict.fromkeys(doc_ids + [c.chunk_id for c in chunks]))
            self._save_sidecar()
        return len(chunks)

    def _remove_paper_from_registry_and_lightrag(self, paper_id: str) -> int:
        with self._storage_io_lock, self._lock:
            target_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            stored_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            all_doc_ids = list(dict.fromkeys(stored_doc_ids + target_cids))

            if all_doc_ids and (self._lightrag is not None or importlib.util.find_spec("lightrag") is not None):
                async def _del() -> None:
                    try:
                        await self._ensure_backends_async()
                    except ImportError:
                        return
                    if self._lightrag is None or not hasattr(self._lightrag, "adelete_by_doc_id"):
                        return
                    for did in all_doc_ids:
                        try:
                            await self._lightrag.adelete_by_doc_id(did)
                        except Exception as exc:
                            logger.warning("LightRAG adelete_by_doc_id('%s') failed: %s", did, exc)
                try:
                    self._loop_runner.run(_del())
                except Exception as exc:
                    logger.warning("LightRAG deletion error for '%s': %s", paper_id, exc)

            stale_pids = {self.chunks_by_id[cid].parent_id for cid in target_cids if self.chunks_by_id[cid].parent_id}
            self.doc_ids_by_paper.pop(paper_id, None)
            for cid in target_cids:
                self.chunks_by_id.pop(cid, None)
            for pid in stale_pids:
                self.parents_by_id.pop(pid, None)
            if target_cids or stored_doc_ids:
                self._save_sidecar()
        return len(target_cids)

    def _cleanup_stale_paper_ids(self, paper_id: str, old_cids: List[str], old_doc_ids: List[str], keep_ids: set) -> None:
        stale_cids = [cid for cid in old_cids if cid not in keep_ids]
        stale_doc_ids = [did for did in dict.fromkeys(old_doc_ids + stale_cids) if did not in keep_ids]
        if stale_doc_ids and self._lightrag is not None and hasattr(self._lightrag, "adelete_by_doc_id"):
            async def _del_stale() -> None:
                for did in stale_doc_ids:
                    try:
                        await self._lightrag.adelete_by_doc_id(did)
                    except Exception:
                        pass
            try:
                self._loop_runner.run(_del_stale())
            except Exception:
                pass
        stale_pids = {self.chunks_by_id[cid].parent_id for cid in stale_cids if cid in self.chunks_by_id and self.chunks_by_id[cid].parent_id}
        for cid in stale_cids:
            self.chunks_by_id.pop(cid, None)
        for pid in stale_pids:
            if pid not in keep_ids:
                self.parents_by_id.pop(pid, None)

    def _index_pdf_for_paper(
        self, paper: PaperMetadata, pdf_path: Path, preparsed_pages: Optional[List[Dict[str, Any]]] = None, replace_existing: bool = False
    ) -> int:
        with self._lock:
            old_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper.paper_id] if replace_existing else []
            old_doc_ids = list(self.doc_ids_by_paper.get(paper.paper_id, [])) if replace_existing else []

        with self._storage_io_lock:
            mm_res = self._loop_runner.run(self._try_ingest_multimodal_async(paper, pdf_path))
            new_parents: Dict[str, str] = {}
            if mm_res is not None:
                new_chunks, new_doc_ids, new_parents = mm_res
            else:
                pages = preparsed_pages if preparsed_pages is not None else self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper.paper_id)
                if hasattr(self.chunker, "chunk_paper_with_parents"):
                    new_chunks, new_parents = self.chunker.chunk_paper_with_parents(paper=paper, pages_data=pages)
                else:
                    new_chunks = self.chunker.chunk_paper(paper=paper, pages_data=pages)
                if not new_chunks:
                    raise ValueError(f"No extractable text chunks found in PDF '{pdf_path.name}' (possibly scanned or empty).")
                new_doc_ids = self._loop_runner.run(self._insert_chunks_lightrag_async(paper, new_chunks, parents_by_id=new_parents))

            if not new_chunks:
                raise ValueError(f"No extractable text chunks found in PDF '{pdf_path.name}' (possibly scanned or empty).")

            with self._lock:
                if replace_existing and (old_cids or old_doc_ids):
                    keep_ids = set(new_doc_ids) | set(new_parents.keys()) | {c.chunk_id for c in new_chunks}
                    self._cleanup_stale_paper_ids(paper.paper_id, old_cids, old_doc_ids, keep_ids)
                return self._register_paper_chunks(paper.paper_id, new_chunks, new_doc_ids, parents_by_id=new_parents)

    def ingest_topic(self, query: str, max_papers: int = 3) -> Dict[str, object]:
        papers = self.fetcher.search_papers(query=query, max_results=max_papers)
        total_chunks, success, failed = 0, 0, []
        for paper in papers:
            try:
                total_chunks += self.ingest_single_paper(paper)
                success += 1
            except Exception as exc:
                failed.append({"paper_id": paper.paper_id, "error": str(exc)})
        if success > 0:
            self.citation_graph.resolve_reference_titles(max_nodes=40)
            self.citation_graph.save()
        return {"papers_ingested": success, "chunks_indexed": total_chunks, "failed": failed}

    async def _ingest_content_list_async(
        self, paper: PaperMetadata, content_list: List[Dict[str, Any]], source_label: str
    ) -> Tuple[List[SectionChunk], List[str], Dict[str, str]]:
        await self._ensure_backends_async()
        chunks, tagged_items, parents_map = self._content_list_to_parent_child_items(paper, content_list, chunker=self.chunker)
        if not chunks:
            raise ValueError(f"No usable chunks extracted from '{source_label}'.")
        ra = self._rag_anything
        if ra is not None and hasattr(ra, "insert_content_list"):
            await self._prune_stuck_doc_status_async()
            doc_id = f"doc_{_sanitize_id_token(paper.paper_id)}"
            insert_fn = ra.insert_content_list
            try:
                try:
                    await (
                        insert_fn(content_list=tagged_items, file_path=source_label, doc_id=doc_id)
                        if asyncio.iscoroutinefunction(insert_fn)
                        else asyncio.to_thread(insert_fn, content_list=tagged_items, file_path=source_label, doc_id=doc_id)
                    )
                except TypeError:
                    await (
                        insert_fn(tagged_items, source_label)
                        if asyncio.iscoroutinefunction(insert_fn)
                        else asyncio.to_thread(insert_fn, tagged_items, source_label)
                    )
                return chunks, [doc_id] + list(parents_map.keys()) + [c.chunk_id for c in chunks], parents_map
            except Exception as exc:
                if self._lightrag and hasattr(self._lightrag, "adelete_by_doc_id"):
                    try:
                        await self._lightrag.adelete_by_doc_id(doc_id)
                    except Exception:
                        pass
                raise _LightRAGIndexingError(f"LightRAG indexing failed for '{paper.paper_id}': {exc}") from exc
        try:
            new_doc_ids = await self._insert_chunks_lightrag_async(paper, chunks, parents_by_id=parents_map)
        except Exception as exc:
            raise _LightRAGIndexingError(f"LightRAG indexing failed for '{paper.paper_id}': {exc}") from exc
        return chunks, new_doc_ids, parents_map

    def _index_content_list_for_paper(
        self, paper: PaperMetadata, content_list: List[Dict[str, Any]], source_label: str, replace_existing: bool = False
    ) -> int:
        with self._lock:
            old_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper.paper_id] if replace_existing else []
            old_doc_ids = list(self.doc_ids_by_paper.get(paper.paper_id, [])) if replace_existing else []

        with self._storage_io_lock:
            new_chunks, new_doc_ids, new_parents = self._loop_runner.run(
                self._ingest_content_list_async(paper, content_list, source_label)
            )
            with self._lock:
                if replace_existing and (old_cids or old_doc_ids):
                    keep_ids = set(new_doc_ids) | set(new_parents.keys()) | {c.chunk_id for c in new_chunks}
                    self._cleanup_stale_paper_ids(paper.paper_id, old_cids, old_doc_ids, keep_ids)
                return self._register_paper_chunks(paper.paper_id, new_chunks, new_doc_ids, parents_by_id=new_parents)

    def ingest_single_paper(self, paper: PaperMetadata, force: bool = False) -> int:
        if not force and self.citation_graph.graph.has_node(paper.paper_id) and self.citation_graph.graph.nodes[paper.paper_id].get("ingested", False):
            with self._lock:
                if any(c.paper_id == paper.paper_id for c in self.chunks_by_id.values()):
                    return 0
        paper = self.fetcher.enrich_citations_openalex(paper)

        indexed: Optional[int] = None
        if getattr(settings, "arxiv_prefer_html", True) and is_arxiv_paper_id(paper.paper_id):
            html_out_dir = settings.parsed_md_dir / paper.paper_id.replace("/", "_")
            html_blocks = None
            try:
                html_blocks = self.html_parser.fetch_and_parse(
                    paper.paper_id,
                    output_dir=html_out_dir,
                    download_images=getattr(settings, "arxiv_html_download_images", True),
                )
            except Exception as exc:
                logger.warning("ArXiv HTML fetch/parse failed for '%s' (%s); falling back to PDF.", paper.paper_id, exc)
                html_blocks = None
            if html_blocks:
                try:
                    indexed = self._index_content_list_for_paper(
                        paper=paper,
                        content_list=html_blocks,
                        source_label=self.html_parser.build_html_url(paper.paper_id),
                        replace_existing=True,
                    )
                except ValueError as exc:
                    # Only fall back to PDF if HTML yielded no usable chunks; do NOT cascade on LLM/indexing errors
                    logger.warning("ArXiv HTML yielded no usable chunks for '%s' (%s); falling back to PDF.", paper.paper_id, exc)
                    indexed = None

        if indexed is None:
            pdf_path = self.fetcher.download_pdf(paper)
            indexed = self._index_pdf_for_paper(paper=paper, pdf_path=pdf_path, replace_existing=True)

        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return indexed

    def ingest_local_pdf(self, pdf_path: Path, title: Optional[str] = None, force: bool = False) -> Dict[str, object]:
        pdf_path = Path(pdf_path)
        paper_id = sanitize_local_paper_id(pdf_path.stem)
        if not force and self.citation_graph.graph.has_node(paper_id) and self.citation_graph.graph.nodes[paper_id].get("ingested", False):
            with self._lock:
                if any(c.paper_id == paper_id for c in self.chunks_by_id.values()):
                    existing_title = str(self.citation_graph.graph.nodes[paper_id].get("title") or title or pdf_path.stem)
                    logger.info("Skipping already-indexed local PDF '%s' (pass force=True to re-index).", paper_id)
                    return {"paper_id": paper_id, "title": existing_title, "chunks_indexed": 0, "skipped": True}
        pages = None if title else self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper_id)
        inferred_title = infer_pdf_title(pdf_path, pages, explicit_title=title)
        paper = PaperMetadata(paper_id=paper_id, title=inferred_title, authors=["Local Upload"], local_pdf_path=str(pdf_path), categories=["local-pdf"])
        indexed = self._index_pdf_for_paper(paper=paper, pdf_path=pdf_path, preparsed_pages=pages, replace_existing=True)
        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return {"paper_id": paper_id, "title": inferred_title, "chunks_indexed": indexed}

    def delete_paper(self, paper_id: str) -> int:
        removed = self._remove_paper_from_registry_and_lightrag(paper_id)
        self.citation_graph.remove_paper(paper_id)
        cleanup_paper_disk_files(paper_id)
        return removed

    def get_stats(self) -> Dict[str, Any]:
        g_stats = self.citation_graph.get_stats()
        with self._lock:
            indexed_chunks = len(self.chunks_by_id)
            distinct_papers = len({c.paper_id for c in self.chunks_by_id.values()})
        return {
            "engine": "lightrag", "working_dir": str(self.working_dir), "query_mode": settings.lightrag_query_mode,
            "embedder": type(self.embedder).__name__, "embedding_model": getattr(self.embedder, "model_name", settings.embedding_model),
            "embedding_dim": self.embedder.dimension, "reranker_model": getattr(self.reranker, "model_name", settings.reranker_model),
            "rag_anything_enabled": self._rag_anything is not None, "indexed_chunks": indexed_chunks,
            "indexed_papers": distinct_papers, **g_stats,
        }

    @staticmethod
    def _resolve_query_mode(mode: Optional[str]) -> str:
        cand = (mode or settings.lightrag_query_mode or "hybrid").strip().lower()
        if cand in VALID_LIGHTRAG_MODES:
            return cand
        fallback = (settings.lightrag_query_mode or "hybrid").strip().lower()
        return fallback if fallback in VALID_LIGHTRAG_MODES else "hybrid"

    @staticmethod
    def _build_query_param(mode: str, top_k: int) -> Any:
        try:
            from lightrag import QueryParam
            try:
                return QueryParam(mode=mode, only_need_context=True, top_k=top_k)
            except TypeError:
                return QueryParam(mode=mode, only_need_context=True)
        except ImportError:
            return _QueryParamShim(mode=mode, only_need_context=True, top_k=top_k)

    async def _query_raw_contexts_async(self, sub_queries: List[str], active_mode: str) -> List[str]:
        await self._ensure_backends_async()
        assert self._lightrag is not None
        param = self._build_query_param(active_mode, top_k=settings.initial_top_k)
        raw_contexts: List[str] = []
        for sq in sub_queries:
            q_tok = _EMBED_IS_QUERY.set(True)
            try:
                if hasattr(self._lightrag, "aquery"):
                    res = await self._lightrag.aquery(sq, param=param)
                elif hasattr(self._lightrag, "query"):
                    res = await asyncio.to_thread(self._lightrag.query, sq, param=param)
                else:
                    raise RuntimeError("Configured LightRAG instance does not expose 'aquery' or 'query'.")
                if isinstance(res, str) and res.strip():
                    raw_contexts.append(res.strip())
                elif isinstance(res, dict) and res.get("context"):
                    raw_contexts.append(str(res["context"]).strip())
            except Exception as exc:
                logger.warning("LightRAG query failed for sub-query '%s': %s", sq, exc)
            finally:
                _EMBED_IS_QUERY.reset(q_tok)
        return raw_contexts

    @staticmethod
    def _distill_kg_context(raw_contexts: List[str], max_chars: int = 2200) -> str:
        blocks: List[str] = []
        for ctx in raw_contexts:
            head = _CHUNK_SECTION_SPLIT_RE.split(ctx, maxsplit=1)[0]
            cleaned = _SOURCE_TAG_LINE_RE.sub("", "\n".join(l for l in head.splitlines() if "[SOURCE_TAG:" not in l)).strip()
            if cleaned and cleaned not in blocks:
                blocks.append(cleaned)
        merged = "\n\n".join(blocks).strip()
        return AgentNodes._compact(merged, max_chars) if merged else ""

    def _reconstruct_passages_and_kg(
        self, question: str, sub_queries: List[str], raw_contexts: List[str], paper_id_filter: Optional[str] = None
    ) -> Tuple[List[RetrievedPassage], List[str], str]:
        combined_raw = "\n\n".join(raw_contexts)
        kg_context = "" if paper_id_filter else self._distill_kg_context(raw_contexts)
        with self._lock:
            chunks_snapshot = dict(self.chunks_by_id)
            parents_snapshot = dict(self.parents_by_id)
        if not chunks_snapshot:
            return [], [], kg_context

        children_by_parent: Dict[str, List[str]] = {}
        for cid, ch in chunks_snapshot.items():
            if ch.parent_id:
                children_by_parent.setdefault(ch.parent_id, []).append(cid)

        matched_ids: List[str] = []
        seen = set()
        for m in _CHUNK_ID_MARKER_RE.finditer(combined_raw):
            raw_id = m.group(1).strip()
            candidate_ids = [raw_id] if raw_id in chunks_snapshot else children_by_parent.get(raw_id, [])
            for cid in candidate_ids:
                if cid in chunks_snapshot and cid not in seen:
                    if paper_id_filter and chunks_snapshot[cid].paper_id != paper_id_filter:
                        continue
                    seen.add(cid)
                    matched_ids.append(cid)

        explicit = [
            RetrievedPassage(chunk=chunks_snapshot[cid], retrieval_score=0.0, rerank_score=0.0)
            for cid in matched_ids
        ]
        if explicit:
            explicit = self.reranker.rerank(query=question, passages=explicit, top_k=max(len(explicit), settings.rerank_top_k))
            for p in explicit:
                p.rerank_score = float(p.rerank_score) + 0.15

        target_k = min(max(1, settings.llm_max_context_passages), max(settings.rerank_top_k, len(explicit)))
        merged: Dict[str, RetrievedPassage] = {p.chunk.chunk_id: p for p in explicit}
        if len(merged) < settings.rerank_top_k:
            remaining = [c for cid, c in chunks_snapshot.items() if cid not in merged and (not paper_id_filter or c.paper_id == paper_id_filter)]
            if remaining:
                q_toks = set(tokenize_scientific_text(" ".join([question] + sub_queries[1:] + ([kg_context[:600]] if kg_context else []))))
                scored = sorted(
                    ((len(q_toks & set(tokenize_scientific_text(f"{c.paper_title} {c.section_title} {c.content}"))) / max(1, len(q_toks)), c) for c in remaining),
                    key=lambda pair: pair[0], reverse=True,
                )
                shortlist = [RetrievedPassage(chunk=c, retrieval_score=ov, rerank_score=ov) for ov, c in scored[: max(settings.initial_top_k * 2, 30)]]
                for p in self.reranker.rerank(query=question, passages=shortlist, top_k=settings.rerank_top_k):
                    if len(merged) >= target_k:
                        break
                    merged[p.chunk.chunk_id] = p

        # Promote winning child chunks to their broader parent context and deduplicate siblings sharing a parent
        ranked = sorted(merged.values(), key=lambda p: p.rerank_score, reverse=True)
        final: List[RetrievedPassage] = []
        seen_parents = set()
        max_passages = max(1, settings.llm_max_context_passages)
        for p in ranked:
            if len(final) >= max_passages:
                break
            pid = p.chunk.parent_id
            if pid and pid in parents_snapshot:
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                parent_txt = parents_snapshot[pid]
                expanded_chunk = p.chunk.model_copy(
                    update={"content": parent_txt, "token_estimate": max(1, len(parent_txt) // 4)}
                )
                final.append(RetrievedPassage(chunk=expanded_chunk, retrieval_score=p.retrieval_score, rerank_score=p.rerank_score))
            else:
                final.append(p)
        return final, self.citation_graph.get_related_papers(list({p.chunk.paper_id for p in final})), kg_context

    def _retrieve_stage1(self, state: ResearchAgentState, active_mode: str, active_llm: LLMClient) -> Tuple[ResearchAgentState, str]:
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        state = nodes.decompose_query(state)
        sub_queries = state.get("sub_queries") or [state["question"]]

        async def _query_with_llm() -> List[str]:
            tok = _ACTIVE_LLM_CLIENT.set(active_llm)
            try:
                return await self._query_raw_contexts_async(sub_queries=sub_queries, active_mode=active_mode)
            finally:
                _ACTIVE_LLM_CLIENT.reset(tok)

        raw_contexts = self._loop_runner.run(_query_with_llm())
        passages, related, kg_context = self._reconstruct_passages_and_kg(
            question=state["question"], sub_queries=sub_queries, raw_contexts=raw_contexts, paper_id_filter=state.get("paper_id_filter")
        )
        state["retrieved_passages"] = passages
        state["related_papers_from_graph"] = related
        return state, kg_context

    @staticmethod
    def _build_lightrag_synthesis_prompt(question: str, passages: List[RetrievedPassage], kg_context: str) -> str:
        limit = settings.llm_context_chars_per_passage
        ctx_str = "\n\n---\n\n".join(
            f"Source {i} {p.citation_tag} (Title: {p.chunk.paper_title}):\n{AgentNodes._compact(p.chunk.content, limit)}"
            for i, p in enumerate(passages, start=1)
        )
        kg_sec = (
            f"\n\nKnowledge Graph Context (Entity & Relationship structure — use to connect concepts, "
            f"and ALWAYS cite the exact [paper_id: Section, p.X] tags from Context Passages above):\n{kg_context}"
            if kg_context else ""
        )
        return f"Context Passages:\n{ctx_str}{kg_sec}\n\nUser Question: {question}\n\nSynthesized Literature Review Answer:"

    def run(
        self, question: str, language: str = "vi", paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None, llm_client: Optional[LLMClient] = None,
    ) -> SynthesisResponse:
        active_llm = llm_client or self.llm_client
        lang = language or getattr(settings, "llm_language", "vi")
        state: ResearchAgentState = {"question": question, "language": lang, "paper_id_filter": paper_id_filter}
        state, kg_context = self._retrieve_stage1(state, active_mode=self._resolve_query_mode(mode), active_llm=active_llm)
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        prompt = self._build_lightrag_synthesis_prompt(question, state.get("retrieved_passages", []), kg_context)
        state = nodes.synthesize_answer(state, prompt_override=prompt)
        state = nodes.verify_grounding(state)
        return SynthesisResponse(
            question=question, sub_queries=state.get("sub_queries", [question]),
            answer=state.get("draft_answer", ""), citations=state.get("retrieved_passages", []),
            related_papers_from_graph=state.get("related_papers_from_graph", []), is_grounded=state.get("is_grounded", False),
        )

    def run_stream(
        self, question: str, language: str = "vi", paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None, llm_client: Optional[LLMClient] = None,
    ) -> Iterator[Dict[str, Any]]:
        t_start = time.perf_counter()
        active_llm = llm_client or self.llm_client
        active_mode = self._resolve_query_mode(mode)
        lang = language or getattr(settings, "llm_language", "vi")
        state: ResearchAgentState = {"question": question, "language": lang, "paper_id_filter": paper_id_filter}

        yield {"type": "status", "stage": "retrieval", "message": f"Searching Knowledge Graph & sources (LightRAG {active_mode})..."}
        state, kg_context = self._retrieve_stage1(state, active_mode=active_mode, active_llm=active_llm)
        retrieval_ms = round((time.perf_counter() - t_start) * 1000)
        passages = state.get("retrieved_passages", [])

        yield {
            "type": "sources", "sub_queries": state.get("sub_queries", [question]),
            "citations": [passage_to_dict(p) for p in passages],
            "related_papers_from_graph": state.get("related_papers_from_graph", []), "retrieval_ms": retrieval_ms,
        }
        yield {"type": "status", "stage": "generation", "message": "Waiting for the model's first token..."}

        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        prompt = self._build_lightrag_synthesis_prompt(question, passages, kg_context)
        yield from nodes.synthesize_answer_stream(state, prompt_override=prompt)
        state = nodes.verify_grounding(state)
        yield {
            "type": "done", "answer": state.get("draft_answer", ""), "is_grounded": state.get("is_grounded", False),
            "grounding_score": state.get("grounding_score", 0.0), "is_partial": state.get("is_partial", False),
            "timings": {
                "retrieval_ms": retrieval_ms, "ttft_ms": state.get("ttft_ms"),
                "llm_ms": state.get("llm_ms"), "total_ms": round((time.perf_counter() - t_start) * 1000),
            },
        }
