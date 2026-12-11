import asyncio
import base64
import contextvars
import glob
import importlib.util
import json
import logging
import re
import shutil
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, Iterator, List, Optional, Tuple, TypeVar, cast
import httpx

from src.agent.nodes import AgentNodes, LLMClient, get_synthesis_system_prompt
from src.agent.state import ResearchAgentState
from src.agent.workflow import passage_to_dict
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import (
    EmbedderProtocol,
    get_default_embedder,
    tokenize_scientific_text,
)
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import sanitize_local_paper_id
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk, SynthesisResponse
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

T = TypeVar("T")

VALID_LIGHTRAG_MODES = ("local", "global", "hybrid", "mix", "naive")
_EMPTY_KEYWORDS_JSON = '{"high_level_keywords": [], "low_level_keywords": []}'
_CHUNK_ID_MARKER_RE = re.compile(r"chunk_id:\s*([^\]|\n]+)")
_SOURCE_TAG_LINE_RE = re.compile(r"\[SOURCE_TAG:[^\]]*\]")

# Per-task active LLM client override so stage-1 LightRAG keyword extraction honors per-request LLMClient (Bug 18)
_ACTIVE_LLM_CLIENT: contextvars.ContextVar[Optional[LLMClient]] = contextvars.ContextVar(
    "_mininotebook_active_llm", default=None
)

# Weakref registry + picklable/deepcopy-safe callback proxy so LightRAG never pickles self._lock (Bug 17)
_ENGINE_REGISTRY: Dict[str, "weakref.ref[LightRAGEngine]"] = {}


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
    """Fallback query parameter shim used when lightrag-hku is not installed in mocked unit tests."""

    mode: str = "hybrid"
    only_need_context: bool = True
    top_k: int = 20


@dataclass
class _EmbeddingFuncShim:
    """Fallback EmbeddingFunc wrapper when lightrag.utils is unavailable in mocked unit tests."""

    embedding_dim: int
    max_token_size: int
    func: Callable[[List[str]], Coroutine[Any, Any, Any]]

    async def __call__(self, texts: List[str]) -> Any:
        return await self.func(texts)


class _AsyncLoopRunner:
    """
    Persistent background event-loop runner on a dedicated daemon thread.
    Ensures LightRAG's asyncio Locks, Queues, and storage handles stay bound
    to a single long-lived event loop across sync FastAPI / CLI / notebook calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

    def _ensure_started(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed() and self._thread is not None and self._thread.is_alive():
                return self._loop

            ready = threading.Event()
            loop_holder: List[asyncio.AbstractEventLoop] = []

            def _run_loop() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop_holder.append(loop)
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
            if not loop_holder:
                raise RuntimeError("Failed to start background asyncio event loop for LightRAGEngine.")
            self._loop = loop_holder[0]
            self._thread = thread
            return self._loop

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        loop = self._ensure_started()
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            raise RuntimeError("_AsyncLoopRunner.run() cannot block synchronously from inside its own event loop.")

        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result()

    def close(self) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=3.0)


def _sanitize_id_token(raw: str) -> str:
    """Normalize an ID token so it always matches [A-Za-z0-9_.\\-]+."""
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]+", "_", raw.strip())
    return cleaned or "doc"


def _detect_image_mime_and_b64(image_data: Any) -> Optional[Tuple[str, str]]:
    """
    Normalize image_data (data URL, raw base64 string, bytes, or file path)
    into `(mime_type, base64_payload)`. Returns None if unreadable/empty.
    """
    if image_data is None:
        return None

    if isinstance(image_data, (bytes, bytearray)):
        if not image_data:
            return None
        mime = "image/png" if bytes(image_data).startswith(b"\x89PNG") else "image/jpeg"
        return mime, base64.b64encode(bytes(image_data)).decode("ascii")

    is_file_candidate = isinstance(image_data, Path)
    if not is_file_candidate and isinstance(image_data, str) and len(image_data) < 1024 and not image_data.startswith("data:") and ("\n" not in image_data):
        try:
            is_file_candidate = Path(image_data).expanduser().is_file()
        except OSError:
            is_file_candidate = False

    if is_file_candidate:
        p = Path(image_data).expanduser()
        try:
            raw = p.read_bytes()
        except OSError:
            return None
        if not raw:
            return None
        ext = p.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        mime = mime_map.get(ext, "image/jpeg")
        return mime, base64.b64encode(raw).decode("ascii")

    if isinstance(image_data, str):
        s = image_data.strip()
        if not s:
            return None
        if s.startswith("data:"):
            match = re.match(r"^data:([^;]+);base64,(.+)$", s, flags=re.DOTALL)
            if match:
                return match.group(1).strip(), re.sub(r"\s+", "", match.group(2))
        return "image/jpeg", re.sub(r"\s+", "", s)

    return None


class LightRAGEngine:
    """
    Pluggable Multimodal Graph-RAG engine wrapping LightRAG (`lightrag-hku`)
    and optionally RAG-Anything (`raganything`), while preserving MiniNotebook's
    IngestionPipeline and LiteratureReviewAgent contracts:
      - Exact `[paper_id: Section, p.X]` inline citations via chunk provenance headers & sidecar registry
      - Two-stage retrieval (`only_need_context=True`) + streaming synthesis + grounding verification
      - Graceful degradation when `raganything` or external PDF parsers (MinerU/Docling) are absent
    """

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
        self.chunker: SectionAwareChunker = chunker or SectionAwareChunker()

        self._lightrag: Optional[Any] = lightrag_instance
        self._rag_anything: Optional[Any] = rag_anything_instance
        if self._lightrag is None and self._rag_anything is not None:
            self._lightrag = getattr(self._rag_anything, "lightrag", None)

        self._lock = threading.RLock()
        self._async_init_lock: Optional[asyncio.Lock] = None
        self._loop_runner = _AsyncLoopRunner()
        self._engine_id = uuid.uuid4().hex
        _ENGINE_REGISTRY[self._engine_id] = weakref.ref(self)

        self.sidecar_path = self.working_dir / self.SIDECAR_FILENAME
        self.chunks_by_id: Dict[str, SectionChunk] = {}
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
        """Finalize LightRAG storages and shut down the background asyncio event loop cleanly."""
        if self._lightrag is not None and hasattr(self._lightrag, "finalize_storages"):
            try:
                self._loop_runner.run(self._lightrag.finalize_storages())
            except Exception as exc:
                logger.debug("LightRAG finalize_storages() skipped during close: %s", exc)
        _ENGINE_REGISTRY.pop(self._engine_id, None)
        self._loop_runner.close()

    # ------------------------------------------------------------------
    # Sidecar Persistence (Chunk & Doc ID Registry)
    # ------------------------------------------------------------------

    def _load_sidecar(self) -> None:
        with self._lock:
            if not self.sidecar_path.exists():
                return
            try:
                raw = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
                raw_chunks = raw.get("chunks_by_id") or {}
                loaded_chunks: Dict[str, SectionChunk] = {}
                for cid, payload in raw_chunks.items():
                    if isinstance(payload, dict):
                        chunk = SectionChunk(**payload)
                        loaded_chunks[chunk.chunk_id] = chunk
                self.chunks_by_id = loaded_chunks

                raw_doc_ids = raw.get("doc_ids_by_paper") or {}
                loaded_doc_ids: Dict[str, List[str]] = {}
                if isinstance(raw_doc_ids, dict):
                    for pid, ids in raw_doc_ids.items():
                        if isinstance(ids, list):
                            loaded_doc_ids[str(pid)] = [str(x) for x in ids]

                # Ensure every paper in chunks_by_id has its chunk IDs tracked
                for cid, chunk in self.chunks_by_id.items():
                    bucket = loaded_doc_ids.setdefault(chunk.paper_id, [])
                    if cid not in bucket:
                        bucket.append(cid)
                self.doc_ids_by_paper = loaded_doc_ids
            except Exception as exc:
                logger.warning("Failed to load LightRAG chunk sidecar '%s': %s", self.sidecar_path, exc)

    def _save_sidecar(self) -> None:
        with self._lock:
            self.working_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "chunks_by_id": {cid: chunk.model_dump() for cid, chunk in self.chunks_by_id.items()},
                "doc_ids_by_paper": self.doc_ids_by_paper,
            }
            tmp_path = self.sidecar_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(self.sidecar_path)

    # ------------------------------------------------------------------
    # Async Callbacks for LightRAG & RAG-Anything
    # ------------------------------------------------------------------

    async def _async_embed(self, texts: List[str]) -> Any:
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("LightRAG embedding callback requires 'numpy'.") from exc

        text_list = [str(t) for t in texts]
        dim = self.embedder.dimension
        if not text_list:
            return np.zeros((0, dim), dtype=np.float32)

        vectors = await asyncio.to_thread(self.embedder.embed_documents, text_list)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(len(text_list), dim)
        return arr

    def _build_embedding_func(self) -> Any:
        dim = self.embedder.dimension
        embed_proxy = _EngineMethodProxy(self._engine_id, "_async_embed")
        try:
            from lightrag.utils import EmbeddingFunc

            return EmbeddingFunc(
                embedding_dim=dim,
                max_token_size=8192,
                func=embed_proxy,
            )
        except ImportError:
            return _EmbeddingFuncShim(
                embedding_dim=dim,
                max_token_size=8192,
                func=embed_proxy,
            )

    @staticmethod
    def _fold_history_into_prompt(prompt: str, history_messages: Optional[List[Dict[str, Any]]]) -> str:
        if not history_messages:
            return prompt
        lines: List[str] = []
        for msg in history_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "user").strip().upper()
            content = msg.get("content")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                content_str = "\n".join(p for p in text_parts if p).strip()
            else:
                content_str = str(content or "").strip()
            if content_str:
                lines.append(f"{role}: {content_str}")
        if not lines:
            return prompt
        history_block = "\n".join(lines)
        return f"Conversation History:\n{history_block}\n\nCurrent Input:\n{prompt}"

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
            raise RuntimeError(
                "LightRAG graph indexing requires a configured LLM "
                "(set LLM_PROVIDER/LLM_MODEL/API key or LLM_BASE_URL)."
            )

        full_prompt = self._fold_history_into_prompt(prompt, history_messages)
        temperature = float(kwargs.get("temperature", 0.1))
        call_exc: Optional[Exception] = None
        generated = ""
        try:
            generated = await asyncio.to_thread(
                lambda: "".join(
                    t for k, t in client.stream(full_prompt, temperature, system_prompt) if k == "token"
                ).strip()
            )
        except Exception as exc:
            call_exc = exc
            logger.warning("LightRAG LLM callback failed: %s", exc)

        if not generated:
            if is_kw:
                return _EMPTY_KEYWORDS_JSON
            raise RuntimeError(
                f"LightRAG LLM call failed: {client.last_error or call_exc or 'empty response'}"
            )
        return generated

    def _build_vlm_llm_client(self, active_llm: LLMClient) -> LLMClient:
        vlm_model = settings.vlm_model.strip() or active_llm.model_name
        override_url = settings.vlm_base_url.strip()
        vlm_base_url = override_url or active_llm.base_url
        lower_url = vlm_base_url.lower()
        is_gemini_url = (
            "generativelanguage.googleapis.com" in lower_url
            or "/v1beta/models" in lower_url
            or ":generatecontent" in lower_url
            or ":streamgeneratecontent" in lower_url
        )

        if override_url and override_url != active_llm.base_url:
            if is_gemini_url:
                vlm_provider = "gemini"
                api_key = LLMClient._pick_valid_key(
                    settings.gemini_api_key, settings.custom_api_key, active_llm.api_key
                )
            else:
                vlm_provider = "custom"
                api_key = LLMClient._pick_valid_key(
                    settings.custom_api_key, settings.openai_api_key, active_llm.api_key
                )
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

    @staticmethod
    def _messages_have_images(messages: Optional[List[Dict[str, Any]]]) -> bool:
        if not messages:
            return False
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"):
                        return True
        return False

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
        has_msg_images = self._messages_have_images(messages)

        if norm_img is None and not has_msg_images:
            if messages and not prompt:
                # Extract text-only prompt from messages and delegate to text LLM callback
                extracted_texts: List[str] = []
                sys_from_msgs = system_prompt
                for m in messages:
                    if not isinstance(m, dict):
                        continue
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    text_val = (
                        "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
                        if isinstance(content, list)
                        else str(content)
                    )
                    if role == "system" and not sys_from_msgs:
                        sys_from_msgs = text_val
                    elif text_val.strip():
                        extracted_texts.append(text_val.strip())
                return await self._llm_model_func(
                    "\n\n".join(extracted_texts),
                    system_prompt=sys_from_msgs,
                    history_messages=history_messages,
                    **kwargs,
                )
            return await self._llm_model_func(
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                **kwargs,
            )

        active_llm = self.llm_client
        try:
            vlm_client = self._build_vlm_llm_client(active_llm)
        except Exception as exc:
            logger.warning("Invalid VLM configuration: %s", exc)
            return ""

        if not vlm_client.is_configured:
            return ""

        temperature = float(kwargs.get("temperature", 0.1))
        timeout_cfg = httpx.Timeout(vlm_client.timeout, connect=20.0, write=30.0, pool=30.0)
        async_transport = vlm_client.transport if isinstance(vlm_client.transport, httpx.AsyncBaseTransport) else None

        try:
            async with httpx.AsyncClient(timeout=timeout_cfg, transport=async_transport) as client:
                if vlm_client.is_openai_compatible:
                    url = vlm_client.resolve_endpoint_url(stream=False)
                    headers = {"Content-Type": "application/json"}
                    if LLMClient._is_valid_key(vlm_client.api_key):
                        headers["Authorization"] = f"Bearer {vlm_client.api_key}"

                    if messages:
                        req_messages = messages
                    else:
                        req_messages = []
                        if system_prompt:
                            req_messages.append({"role": "system", "content": system_prompt})
                        if history_messages:
                            for hm in history_messages:
                                if isinstance(hm, dict) and hm.get("role") and hm.get("content"):
                                    req_messages.append({"role": hm["role"], "content": hm["content"]})
                        assert norm_img is not None
                        mime_type, b64_str = norm_img
                        user_content: List[Dict[str, Any]] = []
                        if prompt:
                            user_content.append({"type": "text", "text": prompt})
                        user_content.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{b64_str}"},
                            }
                        )
                        req_messages.append({"role": "user", "content": user_content})

                    payload: Dict[str, Any] = {
                        "model": vlm_client.model_name,
                        "messages": req_messages,
                        "temperature": temperature,
                        "stream": False,
                    }
                    if vlm_client.max_tokens and vlm_client.max_tokens > 0:
                        payload["max_tokens"] = vlm_client.max_tokens

                    resp = await client.post(url, json=payload, headers=headers)
                    if resp.status_code >= 400:
                        logger.warning("OpenAI-compatible VLM HTTP %s: %s", resp.status_code, resp.text[:250])
                        return ""
                    data = resp.json()
                    choice = (data.get("choices") or [{}])[0]
                    content = (choice.get("message") or {}).get("content") or choice.get("text") or ""
                    # Strip any <think>...</think> block if present
                    content = re.sub(r"<think>.*?</think>", "", str(content), flags=re.DOTALL).strip()
                    return content

                # Native Gemini multimodal endpoint
                url = vlm_client.resolve_endpoint_url(stream=False)
                headers = {"Content-Type": "application/json"}
                if LLMClient._is_valid_key(vlm_client.api_key):
                    headers["x-goog-api-key"] = vlm_client.api_key

                parts: List[Dict[str, Any]] = []
                eff_system = system_prompt
                if messages:
                    for m in messages:
                        if not isinstance(m, dict):
                            continue
                        role = m.get("role", "user")
                        m_content = m.get("content", "")
                        if role == "system" and isinstance(m_content, str) and not eff_system:
                            eff_system = m_content
                            continue
                        if isinstance(m_content, str) and m_content.strip():
                            parts.append({"text": m_content})
                        elif isinstance(m_content, list):
                            for item in m_content:
                                if not isinstance(item, dict):
                                    continue
                                if item.get("type") == "text" and item.get("text"):
                                    parts.append({"text": str(item["text"])})
                                elif item.get("type") == "image_url":
                                    img_url = (item.get("image_url") or {}).get("url")
                                    parsed = _detect_image_mime_and_b64(img_url)
                                    if parsed:
                                        parts.append(
                                            {"inline_data": {"mime_type": parsed[0], "data": parsed[1]}}
                                        )
                else:
                    full_text = self._fold_history_into_prompt(prompt, history_messages)
                    if full_text:
                        parts.append({"text": full_text})
                    if norm_img is not None:
                        parts.append({"inline_data": {"mime_type": norm_img[0], "data": norm_img[1]}})

                if not parts:
                    return ""

                gen_cfg: Dict[str, Any] = {"temperature": temperature}
                if vlm_client.max_tokens and vlm_client.max_tokens > 0:
                    gen_cfg["maxOutputTokens"] = vlm_client.max_tokens
                gem_payload: Dict[str, Any] = {
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": gen_cfg,
                }
                if eff_system:
                    gem_payload["systemInstruction"] = {"parts": [{"text": eff_system}]}

                resp = await client.post(url, json=gem_payload, headers=headers)
                if resp.status_code >= 400:
                    logger.warning("Gemini VLM HTTP %s: %s", resp.status_code, resp.text[:250])
                    return ""
                data = resp.json()
                out_texts: List[str] = []
                for cand in data.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        if not part.get("thought") and part.get("text"):
                            out_texts.append(str(part["text"]))
                return "".join(out_texts).strip()
        except Exception as exc:
            logger.warning("VLM request failed cleanly: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # Lazy Storage Initialization
    # ------------------------------------------------------------------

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
                raise ImportError(
                    "LightRAG engine requires 'lightrag-hku' and optionally 'raganything'. "
                    "Install with: pip install lightrag-hku raganything"
                ) from exc

            if type(self.embedder).__name__ == "HashingEmbedder":
                logger.warning(
                    "LightRAGEngine is initializing with HashingEmbedder; graph vector retrieval will not be semantic."
                )

            embedding_func = self._build_embedding_func()

            llm_proxy = _EngineMethodProxy(self._engine_id, "_llm_model_func")
            vision_proxy = _EngineMethodProxy(self._engine_id, "_vision_model_func")
            self.working_dir.mkdir(parents=True, exist_ok=True)
            lightrag_inst = LightRAG(
                working_dir=str(self.working_dir),
                llm_model_func=llm_proxy,
                embedding_func=embedding_func,
            )

            if hasattr(lightrag_inst, "initialize_storages"):
                await lightrag_inst.initialize_storages()

            try:
                from lightrag.kg.shared_storage import initialize_pipeline_status

                await initialize_pipeline_status()
            except ImportError:
                pass

            self._lightrag = lightrag_inst

            if self._rag_anything is None:
                try:
                    from raganything import RAGAnything, RAGAnythingConfig

                    ra_config = RAGAnythingConfig(
                        working_dir=str(self.working_dir),
                        parser=settings.rag_anything_parser,
                        enable_image_processing=settings.rag_anything_enable_image,
                        enable_table_processing=settings.rag_anything_enable_table,
                        enable_equation_processing=settings.rag_anything_enable_equation,
                    )
                    self._rag_anything = RAGAnything(
                        config=ra_config,
                        lightrag=self._lightrag,
                        llm_model_func=llm_proxy,
                        vision_model_func=vision_proxy,
                        embedding_func=embedding_func,
                    )
                except ImportError:
                    self._rag_anything = None
                except Exception as exc:
                    logger.warning(
                        "Failed to initialize optional RAGAnything wrapper (%s); using LightRAG directly.",
                        exc,
                    )
                    self._rag_anything = None

    # ------------------------------------------------------------------
    # Provenance Tagging & Ingestion Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_provenance_chunk(chunk: SectionChunk, paper_title: Optional[str] = None) -> str:
        citation_tag = RetrievedPassage(chunk=chunk).citation_tag
        title = paper_title or chunk.paper_title
        return f"[SOURCE_TAG: {citation_tag} | Title: {title} | chunk_id: {chunk.chunk_id}]\n{chunk.content}"

    @staticmethod
    def _content_list_to_chunks_and_tagged_items(
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        chunker: Optional[SectionAwareChunker] = None,
        max_chars: Optional[int] = None,
    ) -> Tuple[List[SectionChunk], List[Dict[str, Any]]]:
        """
        Convert RAG-Anything / MinerU / Docling `content_list` items into MiniNotebook
        `SectionChunk` entries and stamp every block with `[SOURCE_TAG: ... | chunk_id: ...]`.
        Merges consecutive plain text blocks within the same section up to `max_chars`
        and skips References / Bibliography / Acknowledgements sections.
        """
        chunks: List[SectionChunk] = []
        tagged_items: List[Dict[str, Any]] = []
        current_section = "Introduction / Overview"
        safe_pid = _sanitize_id_token(paper.paper_id)
        active_chunker = chunker or SectionAwareChunker()
        char_limit = max(200, max_chars or settings.chunk_max_chars)
        counter = 0

        pending_parts: List[str] = []
        pending_pages: List[int] = []
        pending_section: str = current_section

        def _flush_pending_text() -> None:
            nonlocal counter, pending_parts, pending_pages
            if not pending_parts:
                return
            body = "\n\n".join(pending_parts).strip()
            pages_sorted = sorted(set(pending_pages)) or [1]
            pending_parts = []
            pending_pages = []
            if not body:
                return

            cid = f"{safe_pid}_mm_{counter}"
            counter += 1
            chunk = SectionChunk(
                chunk_id=cid,
                paper_id=paper.paper_id,
                paper_title=paper.title,
                section_title=pending_section,
                page_numbers=pages_sorted,
                content=body,
                token_estimate=max(1, len(body) // 4),
            )
            chunks.append(chunk)
            header = (
                f"[SOURCE_TAG: {RetrievedPassage(chunk=chunk).citation_tag} "
                f"| Title: {paper.title} | chunk_id: {cid}]"
            )
            tagged_items.append(
                {
                    "type": "text",
                    "text": f"{header}\n{body}",
                    "page_idx": max(0, pages_sorted[0] - 1),
                }
            )

        if paper.abstract:
            abs_chunk = SectionChunk(
                chunk_id=f"{safe_pid}_abstract_0",
                paper_id=paper.paper_id,
                paper_title=paper.title,
                section_title="Abstract",
                page_numbers=[1],
                content=paper.abstract.strip(),
                token_estimate=max(1, len(paper.abstract) // 4),
            )
            chunks.append(abs_chunk)
            tagged_items.append(
                {
                    "type": "text",
                    "text": LightRAGEngine._format_provenance_chunk(abs_chunk, paper.title),
                    "page_idx": 0,
                }
            )

        for raw_item in content_list:
            if not isinstance(raw_item, dict):
                continue
            item = dict(raw_item)
            btype = str(item.get("type") or "text").lower()
            if btype == "discarded":
                continue

            # MinerU uses 0-based page_idx; fallback to 1-based page / page_number if present
            if "page_idx" in item and item["page_idx"] is not None:
                try:
                    page_num = max(1, int(item["page_idx"]) + 1)
                except (TypeError, ValueError):
                    page_num = 1
            else:
                try:
                    page_num = max(1, int(item.get("page") or item.get("page_number") or 1))
                except (TypeError, ValueError):
                    page_num = 1

            text_val = str(item.get("text") or "").strip()
            if btype == "text" and item.get("text_level") and text_val:
                heading_candidate = text_val.lstrip("#* ").rstrip("* ").strip()
                if 1 < len(heading_candidate) <= 100:
                    _flush_pending_text()
                    current_section = heading_candidate
                    pending_section = current_section
                    continue

            if active_chunker._should_skip_section(current_section):
                continue

            if btype not in ("image", "table", "equation"):
                if not text_val:
                    continue
                if pending_parts and pending_section != current_section:
                    _flush_pending_text()
                pending_section = current_section
                projected_len = sum(len(p) for p in pending_parts) + len(text_val) + 2 * len(pending_parts)
                if pending_parts and projected_len > char_limit:
                    _flush_pending_text()
                    pending_section = current_section
                pending_parts.append(text_val)
                pending_pages.append(page_num)
                continue

            _flush_pending_text()

            sec_label = current_section
            body_parts: List[str] = []

            if btype == "image":
                sec_label = f"{current_section} (Figure)"
                captions = item.get("image_caption") or item.get("img_caption") or []
                footnotes = item.get("image_footnote") or item.get("img_footnote") or []
                cap_str = " ".join(captions) if isinstance(captions, list) else str(captions or "")
                foot_str = " ".join(footnotes) if isinstance(footnotes, list) else str(footnotes or "")
                if cap_str.strip():
                    body_parts.append(f"Figure Caption: {cap_str.strip()}")
                if foot_str.strip():
                    body_parts.append(f"Figure Note: {foot_str.strip()}")
                if text_val:
                    body_parts.append(text_val)
            elif btype == "table":
                sec_label = f"{current_section} (Table)"
                captions = item.get("table_caption") or []
                footnotes = item.get("table_footnote") or []
                cap_str = " ".join(captions) if isinstance(captions, list) else str(captions or "")
                foot_str = " ".join(footnotes) if isinstance(footnotes, list) else str(footnotes or "")
                table_body = str(item.get("table_body") or text_val or "").strip()
                if cap_str.strip():
                    body_parts.append(f"Table Caption: {cap_str.strip()}")
                if table_body:
                    body_parts.append(table_body)
                if foot_str.strip():
                    body_parts.append(f"Table Note: {foot_str.strip()}")
            elif btype == "equation":
                sec_label = f"{current_section} (Equation)"
                eq_text = str(item.get("latex") or text_val or "").strip()
                if eq_text:
                    body_parts.append(eq_text)

            body = "\n".join(p for p in body_parts if p).strip()
            if not body:
                continue

            cid = f"{safe_pid}_mm_{counter}"
            counter += 1
            chunk = SectionChunk(
                chunk_id=cid,
                paper_id=paper.paper_id,
                paper_title=paper.title,
                section_title=sec_label,
                page_numbers=[page_num],
                content=body,
                token_estimate=max(1, len(body) // 4),
            )
            chunks.append(chunk)

            header = (
                f"[SOURCE_TAG: {RetrievedPassage(chunk=chunk).citation_tag} "
                f"| Title: {paper.title} | chunk_id: {cid}]"
            )
            if btype == "image":
                existing_caps = item.get("image_caption") or item.get("img_caption") or []
                cap_list = list(existing_caps) if isinstance(existing_caps, list) else [str(existing_caps)]
                item["image_caption"] = [header] + [c for c in cap_list if c]
            elif btype == "table":
                existing_caps = item.get("table_caption") or []
                cap_list = list(existing_caps) if isinstance(existing_caps, list) else [str(existing_caps)]
                item["table_caption"] = [header] + [c for c in cap_list if c]
            else:
                item["text"] = f"{header}\n{body}"
            tagged_items.append(item)

        _flush_pending_text()
        return chunks, tagged_items

    async def _insert_chunks_lightrag_async(self, paper: PaperMetadata, chunks: List[SectionChunk]) -> List[str]:
        await self._ensure_backends_async()
        assert self._lightrag is not None
        if not chunks:
            return []

        tagged_texts = [self._format_provenance_chunk(c, paper.title) for c in chunks]
        chunk_ids = [c.chunk_id for c in chunks]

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

        if isinstance(statuses, dict):
            status_items = list(statuses.values())
        elif isinstance(statuses, list):
            status_items = statuses
        else:
            status_items = []

        failed_count = 0
        for item in status_items:
            st = item.get("status") if isinstance(item, dict) else getattr(item, "status", "")
            if "failed" in str(st).lower():
                failed_count += 1
        if failed_count > 0:
            # Roll back any partially inserted chunks so no untracked orphans remain in LightRAG (Bug 32)
            if hasattr(self._lightrag, "adelete_by_doc_id"):
                for cid in chunk_ids:
                    try:
                        await self._lightrag.adelete_by_doc_id(cid)
                    except Exception:
                        pass
            raise RuntimeError(
                f"LightRAG failed to index {failed_count}/{len(chunk_ids)} chunks for '{paper.paper_id}'. "
                "Check LLM/VLM configuration."
            )

        return chunk_ids

    async def _try_ingest_multimodal_async(
        self,
        paper: PaperMetadata,
        pdf_path: Path,
    ) -> Optional[Tuple[List[SectionChunk], List[str]]]:
        """
        Attempt multimodal PDF parsing + insertion via RAG-Anything.
        Returns `(chunks, doc_ids)` on success, or `None` to trigger seamless fallback
        to `AcademicPDFParser` + `SectionAwareChunker` + `LightRAG.ainsert`.
        """
        await self._ensure_backends_async()
        ra = self._rag_anything
        if ra is None:
            return None

        safe_id = paper.paper_id.replace("/", "_")
        output_dir = settings.parsed_md_dir / safe_id
        doc_id = f"doc_{_sanitize_id_token(paper.paper_id)}"
        inserted_doc = False

        try:
            if hasattr(ra, "parse_document") and hasattr(ra, "insert_content_list"):
                output_dir.mkdir(parents=True, exist_ok=True)
                parse_fn = ra.parse_document
                if asyncio.iscoroutinefunction(parse_fn):
                    parsed_res = await parse_fn(file_path=str(pdf_path), output_dir=str(output_dir))
                else:
                    parsed_res = await asyncio.to_thread(
                        parse_fn,
                        file_path=str(pdf_path),
                        output_dir=str(output_dir),
                    )
                content_list = parsed_res[0] if isinstance(parsed_res, tuple) else parsed_res
                if not isinstance(content_list, list) or not content_list:
                    raise RuntimeError("RAG-Anything parse_document returned an empty content_list.")

                chunks, tagged_items = self._content_list_to_chunks_and_tagged_items(
                    paper,
                    content_list,
                    chunker=self.chunker,
                )
                if not chunks:
                    raise RuntimeError("No usable chunks extracted from multimodal content_list.")

                insert_fn = ra.insert_content_list
                inserted_doc = True
                try:
                    if asyncio.iscoroutinefunction(insert_fn):
                        await insert_fn(
                            content_list=tagged_items,
                            file_path=str(pdf_path),
                            doc_id=doc_id,
                        )
                    else:
                        await asyncio.to_thread(
                            insert_fn,
                            content_list=tagged_items,
                            file_path=str(pdf_path),
                            doc_id=doc_id,
                        )
                except TypeError:
                    if asyncio.iscoroutinefunction(insert_fn):
                        await insert_fn(tagged_items, str(pdf_path))
                    else:
                        await asyncio.to_thread(insert_fn, tagged_items, str(pdf_path))

                recorded_doc_ids = [doc_id] + [c.chunk_id for c in chunks]
                return chunks, recorded_doc_ids

        except Exception as exc:
            logger.warning(
                "RAG-Anything multimodal parsing unavailable or failed for '%s' (%s). "
                "Falling back seamlessly to AcademicPDFParser + SectionAwareChunker + LightRAG.",
                paper.paper_id,
                exc,
            )
            if inserted_doc and self._lightrag is not None and hasattr(self._lightrag, "adelete_by_doc_id"):
                try:
                    await self._lightrag.adelete_by_doc_id(doc_id)
                except Exception:
                    pass
            if output_dir.is_dir() and not any(output_dir.iterdir()):
                try:
                    output_dir.rmdir()
                except OSError:
                    pass
            return None

        return None

    def _register_paper_chunks(
        self,
        paper_id: str,
        chunks: List[SectionChunk],
        doc_ids: List[str],
    ) -> int:
        with self._lock:
            for chunk in chunks:
                self.chunks_by_id[chunk.chunk_id] = chunk
            dedup_ids = list(dict.fromkeys(doc_ids + [c.chunk_id for c in chunks]))
            self.doc_ids_by_paper[paper_id] = dedup_ids
            self._save_sidecar()
        return len(chunks)

    def _remove_paper_from_registry_and_lightrag(self, paper_id: str) -> int:
        with self._lock:
            target_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            stored_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            all_doc_ids = list(dict.fromkeys(stored_doc_ids + target_cids))

            if all_doc_ids and (self._lightrag is not None or importlib.util.find_spec("lightrag") is not None):
                async def _delete_from_lightrag() -> None:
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
                    self._loop_runner.run(_delete_from_lightrag())
                except Exception as exc:
                    logger.warning("LightRAG deletion encountered an error for '%s': %s", paper_id, exc)

            self.doc_ids_by_paper.pop(paper_id, None)
            for cid in target_cids:
                self.chunks_by_id.pop(cid, None)
            if target_cids or stored_doc_ids:
                self._save_sidecar()

        return len(target_cids)

    def _index_pdf_for_paper(
        self,
        paper: PaperMetadata,
        pdf_path: Path,
        preparsed_pages: Optional[List[Dict[str, Any]]] = None,
        replace_existing: bool = False,
    ) -> int:
        with self._lock:
            mm_result = self._loop_runner.run(self._try_ingest_multimodal_async(paper, pdf_path))
            if mm_result is not None:
                chunks, doc_ids = mm_result
                return self._register_paper_chunks(paper.paper_id, chunks, doc_ids)

            pages_data = (
                preparsed_pages
                if preparsed_pages is not None
                else self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper.paper_id)
            )
            chunks = self.chunker.chunk_paper(paper=paper, pages_data=pages_data)
            # Only remove old chunks after download, parse, and chunking succeeded (Bug 13)
            if replace_existing:
                self._remove_paper_from_registry_and_lightrag(paper.paper_id)
            doc_ids = self._loop_runner.run(self._insert_chunks_lightrag_async(paper, chunks))
            return self._register_paper_chunks(paper.paper_id, chunks, doc_ids)

    # ------------------------------------------------------------------
    # Public Ingestion & Deletion Contract (matching IngestionPipeline)
    # ------------------------------------------------------------------

    def ingest_topic(self, query: str, max_papers: int = 3) -> Dict[str, object]:
        """Search ArXiv for a topic, download, parse, chunk, and index all papers into LightRAG."""
        papers = self.fetcher.search_papers(query=query, max_results=max_papers)
        total_chunks = 0
        success_count = 0
        failed: List[Dict[str, str]] = []

        for paper in papers:
            try:
                total_chunks += self.ingest_single_paper(paper)
                success_count += 1
            except Exception as exc:
                failed.append({"paper_id": paper.paper_id, "error": str(exc)})

        if success_count > 0:
            self.citation_graph.resolve_reference_titles(max_nodes=40)
            self.citation_graph.save()

        return {
            "papers_ingested": success_count,
            "chunks_indexed": total_chunks,
            "failed": failed,
        }

    def ingest_single_paper(self, paper: PaperMetadata, force: bool = False) -> int:
        """Download, enrich, parse, and index a single paper into LightRAG + CitationGraphStore."""
        if not force and self.citation_graph.graph.has_node(paper.paper_id):
            if self.citation_graph.graph.nodes[paper.paper_id].get("ingested", False):
                with self._lock:
                    existing = sum(1 for c in self.chunks_by_id.values() if c.paper_id == paper.paper_id)
                if existing > 0:
                    return 0

        paper = self.fetcher.enrich_citations_openalex(paper)
        pdf_path = self.fetcher.download_pdf(paper)
        indexed_count = self._index_pdf_for_paper(
            paper=paper,
            pdf_path=pdf_path,
            replace_existing=True,
        )

        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return indexed_count

    def ingest_local_pdf(self, pdf_path: Path, title: Optional[str] = None) -> Dict[str, object]:
        """Parse, chunk, and index a user-uploaded local PDF file into LightRAG + CitationGraphStore."""
        pdf_path = Path(pdf_path)
        paper_id = sanitize_local_paper_id(pdf_path.stem)

        pages_data: Optional[List[Dict[str, Any]]] = None
        inferred_title = title or pdf_path.stem.replace("_", " ").replace("-", " ")
        if not title:
            pages_data = self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper_id)
            if pages_data:
                first_lines = [
                    line.lstrip("#* ").strip()
                    for line in pages_data[0]["text"].splitlines()
                    if line.strip() and not line.strip().startswith("<!--")
                ]
                if first_lines:
                    inferred_title = first_lines[0][:140]

        paper = PaperMetadata(
            paper_id=paper_id,
            title=inferred_title,
            authors=["Local Upload"],
            local_pdf_path=str(pdf_path),
            categories=["local-pdf"],
        )
        indexed_count = self._index_pdf_for_paper(
            paper=paper,
            pdf_path=pdf_path,
            preparsed_pages=pages_data,
            replace_existing=True,
        )
        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return {
            "paper_id": paper_id,
            "title": inferred_title,
            "chunks_indexed": indexed_count,
        }

    def delete_paper(self, paper_id: str) -> int:
        """
        Remove a paper from LightRAG (best-effort if initialized), chunk sidecar registry,
        CitationGraphStore, and delete cached raw PDF / parsed Markdown files.
        """
        removed_chunks = self._remove_paper_from_registry_and_lightrag(paper_id)
        self.citation_graph.remove_paper(paper_id)

        safe_id = paper_id.replace("/", "_")
        escaped_id = glob.escape(safe_id)
        for pdf_file in settings.raw_pdf_dir.glob(f"{escaped_id}.pdf"):
            try:
                pdf_file.unlink(missing_ok=True)
            except Exception:
                pass
        for md_file in settings.parsed_md_dir.glob(f"{escaped_id}*.md"):
            try:
                md_file.unlink(missing_ok=True)
            except Exception:
                pass
        parsed_subdir = settings.parsed_md_dir / safe_id
        if parsed_subdir.is_dir():
            shutil.rmtree(parsed_subdir, ignore_errors=True)

        return removed_chunks

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics for the LightRAG engine, chunk sidecar, and citation graph."""
        g_stats = self.citation_graph.get_stats()
        with self._lock:
            indexed_chunks = len(self.chunks_by_id)
            distinct_papers = len({c.paper_id for c in self.chunks_by_id.values()})
        return {
            "engine": "lightrag",
            "working_dir": str(self.working_dir),
            "query_mode": self._resolve_query_mode(None),
            "lightrag_initialized": self._lightrag is not None,
            "rag_anything_enabled": self._rag_anything is not None,
            "indexed_chunks": indexed_chunks,
            "ingested_papers": max(g_stats.get("ingested_papers", 0), distinct_papers),
            "total_nodes": g_stats.get("total_nodes", 0),
            "total_citation_edges": g_stats.get("total_citation_edges", 0),
            "embedder": type(self.embedder).__name__,
        }

    # ------------------------------------------------------------------
    # Two-Stage Retrieval & Grounded Synthesis Contract
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_query_mode(mode: Optional[str]) -> str:
        if mode and mode in VALID_LIGHTRAG_MODES:
            return mode
        cfg_mode = (settings.lightrag_query_mode or "hybrid").strip().lower()
        return cfg_mode if cfg_mode in VALID_LIGHTRAG_MODES else "hybrid"

    @staticmethod
    def _build_query_param(mode: str, top_k: int) -> Any:
        try:
            from lightrag import QueryParam

            return QueryParam(mode=mode, only_need_context=True, top_k=top_k)
        except ImportError:
            return _QueryParamShim(mode=mode, only_need_context=True, top_k=top_k)

    async def _query_raw_contexts_async(self, sub_queries: List[str], active_mode: str) -> List[str]:
        await self._ensure_backends_async()
        assert self._lightrag is not None
        param = self._build_query_param(mode=active_mode, top_k=settings.initial_top_k)

        async def _query_one(sq: str) -> Any:
            assert self._lightrag is not None
            if hasattr(self._lightrag, "aquery"):
                return await self._lightrag.aquery(sq, param=param)
            if hasattr(self._lightrag, "query"):
                return await asyncio.to_thread(self._lightrag.query, sq, param=param)
            raise RuntimeError("Configured LightRAG instance does not expose 'aquery' or 'query'.")

        results = await asyncio.gather(
            *(_query_one(sq) for sq in sub_queries),
            return_exceptions=True,
        )
        contexts: List[str] = []
        first_error: Optional[BaseException] = None
        for sq, res in zip(sub_queries, results):
            if isinstance(res, BaseException):
                if first_error is None:
                    first_error = res
                logger.warning("LightRAG query failed for sub-query '%s': %s", sq, res)
                continue
            if res and str(res).strip():
                contexts.append(str(res).strip())

        if sub_queries and not contexts and first_error is not None and len(results) == sum(1 for r in results if isinstance(r, BaseException)):
            raise first_error
        return contexts

    @staticmethod
    def _distill_kg_context(raw_contexts: List[str], max_chars: int = 2200) -> str:
        """
        Extract Knowledge Graph Entities & Relationships summary from LightRAG's raw context,
        stripping verbatim chunk blocks / `[SOURCE_TAG: ...]` headers to keep prompt prefill fast.
        """
        if not raw_contexts:
            return ""

        distilled_blocks: List[str] = []
        chunk_section_split = re.compile(
            r"-{3,}\s*(?:Document Chunks|Sources|Text Chunks)[^-]*-{3,}",
            flags=re.IGNORECASE,
        )
        for ctx in raw_contexts:
            head = chunk_section_split.split(ctx, maxsplit=1)[0]
            # Remove lines that are raw provenance tags or full chunk echoes following them
            cleaned_lines: List[str] = []
            for line in head.splitlines():
                if "[SOURCE_TAG:" in line:
                    continue
                cleaned_lines.append(line)
            cleaned = "\n".join(cleaned_lines).strip()
            cleaned = _SOURCE_TAG_LINE_RE.sub("", cleaned).strip()
            if cleaned and cleaned not in distilled_blocks:
                distilled_blocks.append(cleaned)

        merged = "\n\n".join(distilled_blocks).strip()
        if not merged:
            return ""
        return AgentNodes._compact(merged, max_chars)

    def _reconstruct_passages_and_kg(
        self,
        question: str,
        sub_queries: List[str],
        raw_contexts: List[str],
        paper_id_filter: Optional[str] = None,
    ) -> Tuple[List[RetrievedPassage], List[str], str]:
        combined_raw = "\n\n".join(raw_contexts)
        # Do not inject unfiltered cross-paper KG summaries when scoped to a single paper (Bug 19)
        kg_context = "" if paper_id_filter else self._distill_kg_context(raw_contexts)

        with self._lock:
            chunks_snapshot = dict(self.chunks_by_id)

        if not chunks_snapshot:
            return [], [], kg_context

        # 1. Match explicit `chunk_id: <id>` provenance markers returned in LightRAG context
        matched_ids_ordered: List[str] = []
        seen_ids = set()
        for match in _CHUNK_ID_MARKER_RE.finditer(combined_raw):
            cid = match.group(1).strip()
            if cid in chunks_snapshot and cid not in seen_ids:
                chunk = chunks_snapshot[cid]
                if paper_id_filter and chunk.paper_id != paper_id_filter:
                    continue
                seen_ids.add(cid)
                matched_ids_ordered.append(cid)

        explicit_passages: List[RetrievedPassage] = []
        for rank_idx, cid in enumerate(matched_ids_ordered):
            base_score = 1.0 / (1.0 + 0.1 * rank_idx)
            explicit_passages.append(
                RetrievedPassage(
                    chunk=chunks_snapshot[cid],
                    dense_score=base_score,
                    sparse_score=base_score,
                    rerank_score=base_score,
                )
            )

        if explicit_passages:
            explicit_passages = self.reranker.rerank(
                query=question,
                passages=explicit_passages,
                top_k=max(len(explicit_passages), settings.rerank_top_k),
            )
            # Add small provenance bonus so explicitly retrieved LightRAG chunks stay prioritized
            for p in explicit_passages:
                p.rerank_score = float(p.rerank_score) + 0.15

        # 2. Supplement with lexical + CrossEncoder reranking over stored chunks when LightRAG
        #    returns abstracted KG entity/relationship summaries with fewer than rerank_top_k tags
        target_k = min(
            max(1, settings.llm_max_context_passages),
            max(settings.rerank_top_k, len(explicit_passages)),
        )
        merged_by_id: Dict[str, RetrievedPassage] = {p.chunk.chunk_id: p for p in explicit_passages}

        if len(merged_by_id) < settings.rerank_top_k:
            remaining_chunks = [
                c
                for cid, c in chunks_snapshot.items()
                if cid not in merged_by_id and (not paper_id_filter or c.paper_id == paper_id_filter)
            ]
            if remaining_chunks:
                search_signal = " ".join([question] + sub_queries[1:] + ([kg_context[:600]] if kg_context else []))
                q_tokens = set(tokenize_scientific_text(search_signal))
                scored_Pool: List[Tuple[float, SectionChunk]] = []
                for chunk in remaining_chunks:
                    c_tokens = set(
                        tokenize_scientific_text(
                            f"{chunk.paper_title} {chunk.section_title} {chunk.content}"
                        )
                    )
                    overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
                    scored_Pool.append((overlap, chunk))

                scored_Pool.sort(key=lambda pair: pair[0], reverse=True)
                shortlist_limit = max(settings.initial_top_k * 2, 30)
                shortlist_passages = [
                    RetrievedPassage(
                        chunk=chunk,
                        dense_score=ov,
                        sparse_score=ov,
                        rerank_score=ov,
                    )
                    for ov, chunk in scored_Pool[:shortlist_limit]
                ]
                reranked_fallback = self.reranker.rerank(
                    query=question,
                    passages=shortlist_passages,
                    top_k=settings.rerank_top_k,
                )
                for p in reranked_fallback:
                    if len(merged_by_id) >= target_k:
                        break
                    merged_by_id[p.chunk.chunk_id] = p

        final_passages = sorted(
            merged_by_id.values(),
            key=lambda p: p.rerank_score,
            reverse=True,
        )[: max(1, settings.llm_max_context_passages)]

        active_paper_ids = list({p.chunk.paper_id for p in final_passages})
        related_graph_papers = self.citation_graph.get_related_papers(active_paper_ids)
        return final_passages, related_graph_papers, kg_context

    def _retrieve_stage1(
        self,
        state: ResearchAgentState,
        active_mode: str,
        active_llm: LLMClient,
    ) -> Tuple[ResearchAgentState, str]:
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        state = nodes.decompose_query(state)
        sub_queries = state.get("sub_queries") or [state["question"]]

        async def _query_with_active_llm() -> List[str]:
            token = _ACTIVE_LLM_CLIENT.set(active_llm)
            try:
                return await self._query_raw_contexts_async(
                    sub_queries=sub_queries, active_mode=active_mode
                )
            finally:
                _ACTIVE_LLM_CLIENT.reset(token)

        raw_contexts = self._loop_runner.run(_query_with_active_llm())
        passages, related_papers, kg_context = self._reconstruct_passages_and_kg(
            question=state["question"],
            sub_queries=sub_queries,
            raw_contexts=raw_contexts,
            paper_id_filter=state.get("paper_id_filter"),
        )
        state["retrieved_passages"] = passages
        state["related_papers_from_graph"] = related_papers
        return state, kg_context

    @staticmethod
    def _build_lightrag_synthesis_prompt(
        question: str,
        passages: List[RetrievedPassage],
        kg_context: str,
    ) -> str:
        limit = settings.llm_context_chars_per_passage
        context_blocks = [
            f"Source {idx} {p.citation_tag} (Title: {p.chunk.paper_title}):\n{AgentNodes._compact(p.chunk.content, limit)}"
            for idx, p in enumerate(passages, start=1)
        ]
        context_str = "\n\n---\n\n".join(context_blocks)
        kg_section = ""
        if kg_context:
            kg_section = (
                "\n\nKnowledge Graph Context (Entity & Relationship structure — "
                "use to connect concepts, and ALWAYS cite the exact [paper_id: Section, p.X] tags from Context Passages above):\n"
                f"{kg_context}"
            )
        return (
            f"Context Passages:\n{context_str}"
            f"{kg_section}\n\n"
            f"User Question: {question}\n\n"
            "Synthesized Literature Review Answer:"
        )

    def run(
        self,
        question: str,
        language: str = "vi",
        paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> SynthesisResponse:
        """Execute two-stage LightRAG Graph+Vector retrieval + grounded synthesis."""
        active_llm = llm_client or self.llm_client
        active_mode = self._resolve_query_mode(mode)
        lang = language or getattr(settings, "llm_language", "vi")

        state: ResearchAgentState = {
            "question": question,
            "language": lang,
            "paper_id_filter": paper_id_filter,
        }
        state, kg_context = self._retrieve_stage1(state, active_mode=active_mode, active_llm=active_llm)
        passages = state.get("retrieved_passages", [])
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)

        if not passages:
            state["draft_answer"] = (
                "Không tìm thấy đoạn trích phù hợp trong thư viện tài liệu đã đánh chỉ mục. "
                "Vui lòng nạp thêm bài báo ArXiv hoặc tải PDF lên."
                if (lang or "").lower().startswith("vi")
                else "No relevant passages were found in the indexed research papers. Please ingest relevant ArXiv papers first."
            )
        else:
            generated: Optional[str] = None
            if active_llm.is_configured:
                prompt = self._build_lightrag_synthesis_prompt(question, passages, kg_context)
                generated = active_llm.generate(
                    prompt,
                    temperature=0.1,
                    system=get_synthesis_system_prompt(lang),
                )
            if generated:
                state["draft_answer"] = generated
            else:
                state["draft_answer"] = AgentNodes.build_extractive_answer(
                    question,
                    passages,
                    state.get("related_papers_from_graph", []),
                    language=lang,
                )

        state = nodes.verify_grounding(state)
        return SynthesisResponse(
            question=question,
            sub_queries=state.get("sub_queries", [question]),
            answer=state.get("draft_answer", ""),
            citations=passages,
            related_papers_from_graph=state.get("related_papers_from_graph", []),
            is_grounded=state.get("is_grounded", False),
        )

    def run_stream(
        self,
        question: str,
        language: str = "vi",
        paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Two-stage streaming NDJSON pipeline matching `LiteratureReviewAgent.run_stream`:
          status (retrieval) -> sources -> status (generation) -> thinking / token / error / fallback -> done
        """
        t_start = time.perf_counter()
        active_llm = llm_client or self.llm_client
        active_mode = self._resolve_query_mode(mode)
        lang = language or getattr(settings, "llm_language", "vi")

        state: ResearchAgentState = {
            "question": question,
            "language": lang,
            "paper_id_filter": paper_id_filter,
        }

        yield {
            "type": "status",
            "stage": "retrieval",
            "message": f"Searching Knowledge Graph & sources (LightRAG {active_mode})...",
        }
        state, kg_context = self._retrieve_stage1(state, active_mode=active_mode, active_llm=active_llm)
        retrieval_ms = round((time.perf_counter() - t_start) * 1000)
        passages = state.get("retrieved_passages", [])

        yield {
            "type": "sources",
            "sub_queries": state.get("sub_queries", [question]),
            "citations": [passage_to_dict(p) for p in passages],
            "related_papers_from_graph": state.get("related_papers_from_graph", []),
            "retrieval_ms": retrieval_ms,
        }

        yield {
            "type": "status",
            "stage": "generation",
            "message": "Waiting for the model's first token...",
        }

        if not passages:
            msg = (
                "Không tìm thấy đoạn trích phù hợp trong thư viện tài liệu đã đánh chỉ mục. "
                "Vui lòng nạp thêm bài báo ArXiv hoặc tải PDF lên."
                if (lang or "").lower().startswith("vi")
                else "No relevant passages were found in the indexed research papers. Please ingest relevant ArXiv papers first."
            )
            state["draft_answer"] = msg
            yield {"type": "token", "text": msg}
        else:
            system_prompt = get_synthesis_system_prompt(lang)
            prompt = self._build_lightrag_synthesis_prompt(question, passages, kg_context)
            answer_parts: List[str] = []
            stream_error: Optional[str] = None

            if active_llm.is_configured:
                t0 = time.perf_counter()
                first_token_at: Optional[float] = None
                try:
                    for kind, text in active_llm.stream(
                        prompt,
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
                else:
                    reason = stream_error or active_llm.last_error or "the model returned an empty answer"
                    fallback = AgentNodes.build_extractive_answer(
                        question,
                        passages,
                        state.get("related_papers_from_graph", []),
                        language=lang,
                    )
                    state["draft_answer"] = fallback
                    yield {
                        "type": "fallback",
                        "message": f"LLM unavailable ({reason}). Showing extractive synthesis instead.",
                        "text": fallback,
                    }
            else:
                fallback = AgentNodes.build_extractive_answer(
                    question,
                    passages,
                    state.get("related_papers_from_graph", []),
                    language=lang,
                )
                state["draft_answer"] = fallback
                yield {
                    "type": "fallback",
                    "message": "LLM unavailable (no LLM is configured). Showing extractive synthesis instead.",
                    "text": fallback,
                }

        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        state = nodes.verify_grounding(state)
        yield {
            "type": "done",
            "answer": state.get("draft_answer", ""),
            "is_grounded": state.get("is_grounded", False),
            "grounding_score": state.get("grounding_score", 0.0),
            "is_partial": state.get("is_partial", False),
            "timings": {
                "retrieval_ms": retrieval_ms,
                "ttft_ms": state.get("ttft_ms"),
                "llm_ms": state.get("llm_ms"),
                "total_ms": round((time.perf_counter() - t_start) * 1000),
            },
        }
