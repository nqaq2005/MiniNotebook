import asyncio
import atexit
import contextvars
import hashlib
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
from typing import Any, Callable, Coroutine, Dict, Iterator, List, Optional, Sequence, Set, Tuple, TypeVar, cast

from src.agent.nodes import AgentNodes, LLMClient, normalize_chat_history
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
from src.models.schemas import ChatTurn, PaperMetadata, RetrievedPassage, SectionChunk, SynthesisResponse
from src.rag_engines.sidecar_store import (
    ChunkSidecarStore,
    cleanup_html_image_dirs,
    collect_html_image_dirs,
    content_list_to_chunks_and_tagged_items,
    content_list_to_parent_child_items,
    format_provenance_chunk,
    sanitize_id_token,
)
from src.rag_engines.vlm_client import (
    build_vlm_llm_client,
    detect_image_mime_and_b64,
    execute_vision_call,
    fold_history_into_prompt,
    is_local_ollama,
    messages_have_images,
)
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)
T = TypeVar("T")

VALID_LIGHTRAG_MODES = ("local", "global", "hybrid", "mix", "naive")
_EMPTY_KEYWORDS_JSON = '{"high_level_keywords": [], "low_level_keywords": []}'
_CHUNK_ID_MARKER_RE = re.compile(r"chunk_id:\s*([^\]|\n]+)")
_SOURCE_TAG_LINE_RE = re.compile(r"\[SOURCE_TAG:\s*(?:\[[^\]]*\]|[^\]])*\]")
_CHUNK_SECTION_SPLIT_RE = re.compile(r"-{3,}\s*(?:Document Chunks|Sources|Text Chunks)[^-]*-{3,}", re.IGNORECASE)

_ACTIVE_LLM_CLIENT: contextvars.ContextVar[Optional[LLMClient]] = contextvars.ContextVar(
    "_mininotebook_active_llm", default=None
)
_EMBED_IS_QUERY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_mininotebook_embed_is_query", default=False
)
_ENGINE_REGISTRY: Dict[str, "weakref.ref[LightRAGEngine]"] = {}


def _doc_status_value(entry: Any) -> str:
    """Normalized lowercase status of a LightRAG doc_status entry (dict or object; unwraps ``DocStatus`` enums,
    whose ``str()`` is ``'DocStatus.FAILED'`` rather than ``'failed'``)."""
    raw = entry.get("status") if isinstance(entry, dict) else getattr(entry, "status", "")
    return str(getattr(raw, "value", raw) or "").strip().lower()


def _is_delete_ok(res: Any) -> bool:
    """Return True if LightRAG deletion succeeded or the doc was already absent."""
    if res is None:
        return True
    status = getattr(res, "status", None)
    if status is None and isinstance(res, dict):
        status = res.get("status")
    if status is None:
        return True
    return str(status).strip().lower() in ("success", "not_found", "deleted", "ok")


def _content_revision_suffix(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(str(t).encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()[:8]

# Backward-compatible re-exports
_detect_image_mime_and_b64 = detect_image_mime_and_b64
_sanitize_id_token = sanitize_id_token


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


# Process-wide shared event loop & Ollama semaphore so multiple notebooks/engines
# never hit LightRAG shared_storage asyncio.Lock cross-loop errors.
_SHARED_LOOP_RUNNER = _AsyncLoopRunner()
_SHARED_OLLAMA_SEM: Optional[asyncio.Semaphore] = None
_SHARED_OLLAMA_SEM_LOCK = threading.Lock()
atexit.register(_SHARED_LOOP_RUNNER.close)


class LightRAGEngine:
    """Pluggable Multimodal Graph-RAG orchestrator wrapping LightRAG, RAG-Anything, VLM, and ChunkSidecarStore."""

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
        workspace: Optional[str] = None,
    ):
        self.embedder: EmbedderProtocol = embedder or get_default_embedder()
        self.workspace: str = (workspace or "").strip()
        self.base_working_dir = Path(working_dir or settings.lightrag_working_dir)
        model_tag = getattr(self.embedder, "model_name", None) or type(self.embedder).__name__
        self.working_dir = self.base_working_dir / f"{sanitize_id_token(str(model_tag))}_{self.embedder.dimension}"
        self.working_dir.mkdir(parents=True, exist_ok=True)

        self._reranker: Optional[CrossEncoderReranker] = reranker
        self.citation_graph: CitationGraphStore = citation_graph or CitationGraphStore()
        self.llm_client: LLMClient = llm_client or LLMClient(reasoning_effort="off")
        self.fetcher: ArxivFetcher = fetcher or ArxivFetcher()
        self.parser: AcademicPDFParser = parser or AcademicPDFParser()
        self.html_parser: ArxivHTMLParser = html_parser or ArxivHTMLParser()
        self.chunker: SectionAwareChunker = chunker or SectionAwareChunker()

        self._lightrag: Optional[Any] = lightrag_instance or (
            getattr(rag_anything_instance, "lightrag", None) if rag_anything_instance else None
        )
        self._rag_anything: Optional[Any] = rag_anything_instance
        self._lock = threading.RLock()
        self._storage_io_lock = threading.RLock()
        self._async_init_lock: Optional[asyncio.Lock] = None
        self._ollama_sem: Optional[asyncio.Semaphore] = None
        self._loop_runner = _SHARED_LOOP_RUNNER
        self._embed_role_lock = threading.Lock()
        self._active_query_count: int = 0
        self._active_ingest_count: int = 0
        self._pending_query_texts: Dict[str, int] = {}
        self._engine_id = uuid.uuid4().hex
        _ENGINE_REGISTRY[self._engine_id] = weakref.ref(self)

        self._sidecar = ChunkSidecarStore(self.working_dir / self.SIDECAR_FILENAME, lock=self._lock)
        self._sidecar.load()

    @property
    def sidecar_path(self) -> Path:
        return self._sidecar.sidecar_path

    @sidecar_path.setter
    def sidecar_path(self, value: Path) -> None:
        self._sidecar.sidecar_path = Path(value)

    @property
    def chunks_by_id(self) -> Dict[str, SectionChunk]:
        return self._sidecar.chunks_by_id

    @chunks_by_id.setter
    def chunks_by_id(self, value: Dict[str, SectionChunk]) -> None:
        self._sidecar.chunks_by_id = value

    @property
    def parents_by_id(self) -> Dict[str, str]:
        return self._sidecar.parents_by_id

    @parents_by_id.setter
    def parents_by_id(self, value: Dict[str, str]) -> None:
        self._sidecar.parents_by_id = value

    @property
    def doc_ids_by_paper(self) -> Dict[str, List[str]]:
        return self._sidecar.doc_ids_by_paper

    @doc_ids_by_paper.setter
    def doc_ids_by_paper(self, value: Dict[str, List[str]]) -> None:
        self._sidecar.doc_ids_by_paper = value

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

    def reload_storage(self, flush_existing: bool = False) -> None:
        """Reset in-memory LightRAG/RAG-Anything instances and reload sidecar after external disk updates."""
        with self._storage_io_lock:
            if flush_existing and self._lightrag is not None and hasattr(self._lightrag, "finalize_storages"):
                try:
                    self._loop_runner.run(self._lightrag.finalize_storages())
                except Exception as exc:
                    logger.debug("LightRAG finalize_storages() skipped during reload_storage: %s", exc)
            self._lightrag = None
            self._rag_anything = None
            self._sidecar.load()

    def _load_sidecar(self) -> None:
        self._sidecar.load()

    def _save_sidecar(self) -> None:
        self._sidecar.save()

    def _get_ollama_sem(self) -> asyncio.Semaphore:
        global _SHARED_OLLAMA_SEM
        if self._ollama_sem is not None:
            return self._ollama_sem
        with _SHARED_OLLAMA_SEM_LOCK:
            if _SHARED_OLLAMA_SEM is None:
                _SHARED_OLLAMA_SEM = asyncio.Semaphore(1)
            self._ollama_sem = _SHARED_OLLAMA_SEM
            return self._ollama_sem

    def _register_query_texts(self, texts: Sequence[str]) -> List[str]:
        added: List[str] = []
        with self._embed_role_lock:
            for t in texts:
                s = str(t or "").strip()
                if s:
                    self._pending_query_texts[s] = self._pending_query_texts.get(s, 0) + 1
                    added.append(s)
        return added

    def _unregister_query_texts(self, texts: Sequence[str]) -> None:
        with self._embed_role_lock:
            for s in texts:
                cnt = self._pending_query_texts.get(s, 0)
                if cnt <= 1:
                    self._pending_query_texts.pop(s, None)
                else:
                    self._pending_query_texts[s] = cnt - 1

    def _should_use_query_embedding(self, text_list: List[str]) -> bool:
        if _EMBED_IS_QUERY.get():
            return True
        with self._embed_role_lock:
            if self._active_query_count > 0 and self._active_ingest_count == 0:
                return True
            if self._active_query_count > 0 and text_list and all(t.strip() in self._pending_query_texts for t in text_list):
                return True
        return False

    def _guard_writable_embedder(self) -> None:
        if getattr(self.embedder, "_is_auto_fallback", False) and not getattr(
            settings, "allow_hashing_embedder_writes", False
        ):
            raise RuntimeError(
                "Refusing to write to fallback HashingEmbedder index while the configured neural embedder failed to load."
            )

    def _run_with_llm(self, coro_factory: Callable[[], Coroutine[Any, Any, T]], llm_client: Optional[LLMClient] = None) -> T:
        active = llm_client or self.llm_client

        async def _wrapped() -> T:
            tok = _ACTIVE_LLM_CLIENT.set(active)
            try:
                return await coro_factory()
            finally:
                _ACTIVE_LLM_CLIENT.reset(tok)

        return self._loop_runner.run(_wrapped())

    async def _async_embed(self, texts: List[str]) -> Any:
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("LightRAG embedding callback requires 'numpy'.") from exc
        text_list = [str(t) for t in texts]
        dim = self.embedder.dimension
        if not text_list:
            return np.zeros((0, dim), dtype=np.float32)
        if self._should_use_query_embedding(text_list) and hasattr(self.embedder, "embed_query"):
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
        return fold_history_into_prompt(prompt, history_messages)

    @staticmethod
    def _build_vlm_llm_client(active_llm: LLMClient) -> LLMClient:
        return build_vlm_llm_client(active_llm)

    @staticmethod
    def _is_local_ollama(client: Optional[LLMClient]) -> bool:
        return is_local_ollama(client)

    @staticmethod
    def _messages_have_images(messages: Optional[List[Dict[str, Any]]]) -> bool:
        return messages_have_images(messages)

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

        full_prompt = fold_history_into_prompt(prompt, history_messages)
        temperature = float(kwargs.get("temperature", 0.1))
        req_max_tokens = kwargs.get("max_tokens")
        eff_max_tokens: Optional[int] = None
        if isinstance(req_max_tokens, int) and req_max_tokens > 0:
            eff_max_tokens = req_max_tokens
        elif not getattr(client, "max_tokens", 0):
            cfg_cap = int(getattr(settings, "lightrag_max_tokens", 2048) or 0)
            if cfg_cap > 0:
                eff_max_tokens = cfg_cap
        call_exc: Optional[Exception] = None
        generated = ""

        def _sync_stream() -> str:
            try:
                it = client.stream(full_prompt, temperature, system_prompt, max_tokens=eff_max_tokens)
            except TypeError:
                it = client.stream(full_prompt, temperature, system_prompt)
            return "".join(t for k, t in it if k == "token").strip()

        async def _invoke() -> str:
            return await asyncio.to_thread(_sync_stream)

        try:
            if is_local_ollama(client):
                async with self._get_ollama_sem():
                    generated = await _invoke()
            else:
                generated = await _invoke()
        except Exception as exc:
            call_exc = exc
            logger.warning("LightRAG LLM callback failed: %s", exc)

        if not generated:
            if is_kw:
                return _EMPTY_KEYWORDS_JSON
            raise RuntimeError(f"LightRAG LLM call failed: {client.last_error or call_exc or 'empty response'}")
        if is_kw:
            with self._embed_role_lock:
                q_active = self._active_query_count > 0
            if q_active:
                try:
                    kw_obj = json.loads(generated)
                    if isinstance(kw_obj, dict):
                        kw_texts: List[str] = []
                        for key in ("high_level_keywords", "low_level_keywords"):
                            vals = kw_obj.get(key)
                            if isinstance(vals, list):
                                cleaned = [str(v).strip() for v in vals if str(v).strip()]
                                kw_texts.extend(cleaned)
                                if cleaned:
                                    kw_texts.append(", ".join(cleaned))
                        if kw_texts:
                            self._register_query_texts(kw_texts)
                except Exception:
                    pass
        return generated

    async def _vision_model_func(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        history_messages: Optional[List[Dict[str, Any]]] = None,
        image_data: Optional[Any] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> str:
        active_llm = _ACTIVE_LLM_CLIENT.get() or self.llm_client
        return await execute_vision_call(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            image_data=image_data,
            messages=messages,
            active_llm=active_llm,
            text_fallback=self._llm_model_func,
            ollama_sem=self._get_ollama_sem(),
            **kwargs,
        )

    async def _ensure_backends_async(self) -> Any:
        lr = self._lightrag
        if lr is not None:
            return lr
        if self._async_init_lock is None:
            self._async_init_lock = asyncio.Lock()
        async with self._async_init_lock:
            lr = self._lightrag
            if lr is not None:
                return lr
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
            local_ollama = is_local_ollama(active_llm)
            try:
                sig_params = inspect.signature(LightRAG.__init__).parameters
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                if self.workspace and ("workspace" in sig_params or accepts_var_kw):
                    lightrag_kwargs["workspace"] = self.workspace
                if local_ollama:
                    if "llm_model_max_async" in sig_params or accepts_var_kw:
                        lightrag_kwargs["llm_model_max_async"] = 1
                    if "max_parallel_insert" in sig_params or accepts_var_kw:
                        lightrag_kwargs["max_parallel_insert"] = 1
                cfg_lr_timeout = int(getattr(settings, "lightrag_llm_timeout", 0) or 0)
                llm_timeout = cfg_lr_timeout if cfg_lr_timeout > 0 else (600 if local_ollama else 240)
                if "default_llm_timeout" in sig_params or accepts_var_kw:
                    lightrag_kwargs["default_llm_timeout"] = llm_timeout
                if "default_embedding_timeout" in sig_params or accepts_var_kw:
                    lightrag_kwargs["default_embedding_timeout"] = 180 if local_ollama else 90
                desired_gleaning = settings.lightrag_max_gleaning
                if desired_gleaning is None and local_ollama:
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
                        working_dir=str(self.working_dir),
                        parser=settings.rag_anything_parser,
                        enable_image_processing=settings.rag_anything_enable_image,
                        enable_table_processing=settings.rag_anything_enable_table,
                        enable_equation_processing=settings.rag_anything_enable_equation,
                    )
                    self._rag_anything = RAGAnything(
                        config=ra_cfg,
                        lightrag=self._lightrag,
                        llm_model_func=llm_proxy,
                        vision_model_func=vision_proxy,
                        embedding_func=embedding_func,
                    )
                except Exception as exc:
                    if not isinstance(exc, ImportError):
                        logger.warning("Failed to initialize optional RAGAnything (%s); using LightRAG directly.", exc)
                    self._rag_anything = None
            return self._lightrag

    @staticmethod
    def _format_provenance_chunk(chunk: SectionChunk, paper_title: Optional[str] = None) -> str:
        return format_provenance_chunk(chunk, paper_title=paper_title)

    @staticmethod
    def _content_list_to_chunks_and_tagged_items(
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        chunker: Optional[SectionAwareChunker] = None,
        max_chars: Optional[int] = None,
    ) -> Tuple[List[SectionChunk], List[Dict[str, Any]]]:
        return content_list_to_chunks_and_tagged_items(
            paper=paper, content_list=content_list, chunker=chunker, max_chars=max_chars
        )

    @staticmethod
    def _content_list_to_parent_child_items(
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        chunker: Optional[SectionAwareChunker] = None,
        max_chars: Optional[int] = None,
    ) -> Tuple[List[SectionChunk], List[Dict[str, Any]], Dict[str, str]]:
        return content_list_to_parent_child_items(
            paper=paper, content_list=content_list, chunker=chunker, max_chars=max_chars
        )

    async def _prune_stuck_doc_status_async(self) -> int:
        """Purge orphaned PENDING/PROCESSING/FAILED doc_status entries left by crashed runs."""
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
                    st_str = _doc_status_value(entry)
                    if st_str and st_str != "processed":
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
        self,
        paper: PaperMetadata,
        chunks: List[SectionChunk],
        parents_by_id: Optional[Dict[str, str]] = None,
        prior_doc_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        self._guard_writable_embedder()
        lr = await self._ensure_backends_async()
        if lr is None or not chunks:
            return []
        await self._prune_stuck_doc_status_async()
        parents_map = dict(parents_by_id or {})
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
                tagged_texts.append(format_provenance_chunk(parent_stub, paper.title))
                chunk_ids.append(c.parent_id)
            else:
                tagged_texts.append(format_provenance_chunk(c, paper.title))
                chunk_ids.append(c.chunk_id)

        # If replacing an existing revision and any ID collides with a prior processed ID,
        # append a deterministic content-revision suffix ONLY to the backend doc ID (keep provenance chunk_id stable).
        prior_set = set(prior_doc_ids or ())
        if prior_set and any(cid in prior_set for cid in chunk_ids):
            rev = _content_revision_suffix(tagged_texts)
            chunk_ids = [f"{cid}_r{rev}" if cid in prior_set else cid for cid in chunk_ids]

        active_llm = _ACTIVE_LLM_CLIENT.get() or self.llm_client
        batch_size = 3 if is_local_ollama(active_llm) and len(tagged_texts) > 3 else max(1, len(tagged_texts))
        with self._embed_role_lock:
            self._active_ingest_count += 1
        try:
            for start in range(0, len(tagged_texts), batch_size):
                batch_texts = tagged_texts[start : start + batch_size]
                batch_ids = chunk_ids[start : start + batch_size]
                if hasattr(lr, "ainsert"):
                    try:
                        await lr.ainsert(batch_texts, ids=batch_ids)
                    except TypeError:
                        try:
                            await lr.ainsert(batch_texts)
                        except TypeError:
                            for txt in batch_texts:
                                await lr.ainsert(txt)
                elif hasattr(lr, "insert"):
                    try:
                        await asyncio.to_thread(lr.insert, batch_texts, ids=batch_ids)
                    except TypeError:
                        await asyncio.to_thread(lr.insert, batch_texts)
                else:
                    raise RuntimeError("Configured LightRAG instance does not expose 'ainsert' or 'insert'.")
        finally:
            with self._embed_role_lock:
                self._active_ingest_count = max(0, self._active_ingest_count - 1)

        await self._verify_doc_status_async(lr, chunk_ids, paper.paper_id, prior_set)
        return chunk_ids

    async def _verify_doc_status_async(self, lr: Any, doc_ids: Sequence[str], paper_id: str, prior_set: set) -> None:
        doc_status = getattr(lr, "doc_status", None)
        if doc_status is None or not hasattr(doc_status, "get_by_ids") or not doc_ids:
            return
        statuses: Any = None
        last_exc: Optional[Exception] = None
        for _ in range(3):
            try:
                statuses = await doc_status.get_by_ids(list(doc_ids))
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(0.1)
        if last_exc is not None:
            raise RuntimeError(f"LightRAG failed to verify indexing status for '{paper_id}': {last_exc}") from last_exc
        items = list(statuses.values()) if isinstance(statuses, dict) else (statuses if isinstance(statuses, list) else [])
        bad = sum(
            1
            for it in items
            if _doc_status_value(it) in ("failed", "pending", "processing")
        )
        if bad > 0:
            if hasattr(lr, "adelete_by_doc_id"):
                for did in doc_ids:
                    if did not in prior_set:
                        try:
                            await lr.adelete_by_doc_id(did)
                        except Exception:
                            pass
            raise RuntimeError(f"LightRAG failed to index {bad}/{len(doc_ids)} doc(s) for '{paper_id}'. Check LLM/VLM configuration.")

    async def _try_ingest_multimodal_async(
        self, paper: PaperMetadata, pdf_path: Path, prior_doc_ids: Optional[Sequence[str]] = None
    ) -> Optional[Tuple[List[SectionChunk], List[str], Dict[str, str]]]:
        await self._ensure_backends_async()
        ra = self._rag_anything
        if ra is None or not (hasattr(ra, "parse_document") and hasattr(ra, "insert_content_list")):
            return None
        self._guard_writable_embedder()

        output_dir = (getattr(self.parser, "output_dir", None) or settings.parsed_md_dir) / paper.paper_id.replace("/", "_")
        base_doc_id = f"doc_{sanitize_id_token(paper.paper_id)}"

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            parse_fn = ra.parse_document
            parsed_res = await (
                parse_fn(file_path=str(pdf_path), output_dir=str(output_dir))
                if inspect.iscoroutinefunction(parse_fn)
                else asyncio.to_thread(parse_fn, file_path=str(pdf_path), output_dir=str(output_dir))
            )
            content_list = parsed_res[0] if isinstance(parsed_res, tuple) else parsed_res
            if not isinstance(content_list, list) or not content_list:
                raise RuntimeError("RAG-Anything parse_document returned an empty content_list.")
            chunks, tagged_items, parents_map = content_list_to_parent_child_items(paper, content_list, chunker=self.chunker)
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

        prior_set = set(prior_doc_ids or ())
        doc_id = base_doc_id
        if doc_id in prior_set:
            rev = _content_revision_suffix([str(it.get("text") or "") for it in tagged_items])
            doc_id = f"{base_doc_id}_r{rev}"

        await self._prune_stuck_doc_status_async()
        with self._embed_role_lock:
            self._active_ingest_count += 1
        try:
            insert_fn = ra.insert_content_list
            try:
                await (
                    insert_fn(content_list=tagged_items, file_path=str(pdf_path), doc_id=doc_id)
                    if inspect.iscoroutinefunction(insert_fn)
                    else asyncio.to_thread(insert_fn, content_list=tagged_items, file_path=str(pdf_path), doc_id=doc_id)
                )
            except TypeError:
                await (
                    insert_fn(tagged_items, str(pdf_path))
                    if inspect.iscoroutinefunction(insert_fn)
                    else asyncio.to_thread(insert_fn, tagged_items, str(pdf_path))
                )
            await self._verify_doc_status_async(self._lightrag, [doc_id], paper.paper_id, prior_set)
            return chunks, [doc_id], parents_map
        except Exception as exc:
            logger.warning("RAG-Anything indexing failed for '%s' after parsing succeeded (%s); aborting without re-parsing.", paper.paper_id, exc)
            lr = self._lightrag
            if lr is not None and hasattr(lr, "adelete_by_doc_id") and doc_id not in prior_set:
                try:
                    await lr.adelete_by_doc_id(doc_id)
                except Exception:
                    pass
            raise _LightRAGIndexingError(f"LightRAG multimodal indexing failed for '{paper.paper_id}': {exc}") from exc
        finally:
            with self._embed_role_lock:
                self._active_ingest_count = max(0, self._active_ingest_count - 1)

    def _register_paper_chunks(self, paper_id: str, chunks: List[SectionChunk], doc_ids: List[str], **kw: Any) -> int:
        return self._sidecar.register_paper_chunks(paper_id, chunks, doc_ids, **kw)

    def _remove_paper_from_registry_and_lightrag(self, paper_id: str) -> int:
        with self._storage_io_lock, self._lock:
            all_doc_ids, _ = self._sidecar.get_paper_deletion_ids(paper_id)
            has_disk_store = any(self.working_dir.glob("kv_store_*.json"))
            has_lr_pkg = importlib.util.find_spec("lightrag") is not None

            if all_doc_ids:
                if self._lightrag is None and not has_lr_pkg:
                    if has_disk_store:
                        raise RuntimeError(f"LightRAG unavailable; cannot confirm deletion for '{paper_id}'.")
                else:
                    async def _del() -> List[str]:
                        try:
                            lr = await self._ensure_backends_async()
                        except ImportError as exc:
                            if has_disk_store:
                                raise RuntimeError(f"LightRAG unavailable; cannot confirm deletion for '{paper_id}'.") from exc
                            return []
                        if lr is None or not hasattr(lr, "adelete_by_doc_id"):
                            if has_disk_store:
                                raise RuntimeError(f"LightRAG backend missing adelete_by_doc_id for '{paper_id}'.")
                            return []
                        failed_ids: List[str] = []
                        for did in all_doc_ids:
                            try:
                                res = await lr.adelete_by_doc_id(did)
                                if not _is_delete_ok(res):
                                    failed_ids.append(did)
                            except Exception as exc:
                                logger.warning("LightRAG adelete_by_doc_id('%s') failed: %s", did, exc)
                                failed_ids.append(did)
                        return failed_ids

                    failed_ids = self._loop_runner.run(_del())
                    if failed_ids:
                        raise RuntimeError(
                            f"LightRAG failed to delete document(s) for '{paper_id}': {', '.join(failed_ids[:5])}"
                        )

            _, removed_count = self._sidecar.pop_paper(paper_id)
        return removed_count

    def _cleanup_stale_paper_ids(self, targets: List[str]) -> List[str]:
        lr = self._lightrag
        failed_deletions: List[str] = []
        if targets and lr is not None and hasattr(lr, "adelete_by_doc_id"):
            async def _del_stale() -> List[str]:
                failed: List[str] = []
                for did in targets:
                    try:
                        res = await lr.adelete_by_doc_id(did)
                        if not _is_delete_ok(res):
                            failed.append(did)
                    except Exception:
                        failed.append(did)
                return failed
            try:
                failed_deletions = self._loop_runner.run(_del_stale())
            except Exception:
                failed_deletions = list(targets)
        elif targets:
            failed_deletions = list(targets)
        self._sidecar.set_pending_deletions(failed_deletions)
        return failed_deletions

    def _rollback_failed_commit(self, paper_id: str, new_doc_ids: Sequence[str], prev_snap: Dict[str, Any]) -> None:
        self.citation_graph.load()
        self._sidecar.restore_snapshot(prev_snap)
        prev_ids = set(prev_snap.get("doc_ids_by_paper", {}).get(paper_id, []))
        to_del = [d for d in new_doc_ids if d not in prev_ids]
        lr = self._lightrag
        if to_del and lr is not None and hasattr(lr, "adelete_by_doc_id"):
            async def _undo() -> None:
                for d in to_del:
                    try:
                        await lr.adelete_by_doc_id(d)
                    except Exception:
                        pass
            try:
                self._loop_runner.run(_undo())
            except Exception:
                pass

    def _flush_pending_stale_deletions(self) -> None:
        if self._sidecar.pending_deletions:
            self._cleanup_stale_paper_ids(list(self._sidecar.pending_deletions))

    def _commit_replacement_chunks(
        self, paper_id: str, new_chunks: List[SectionChunk], new_doc_ids: List[str], new_parents: Dict[str, str],
        old_cids: List[str], old_doc_ids: List[str], replace_existing: bool, source_file: Optional[str] = None,
        defer_stale_cleanup: bool = False,
    ) -> int:
        with self._lock:
            backend_keep_ids = set(new_doc_ids) if new_doc_ids else {c.chunk_id for c in new_chunks}
            stale_targets: List[str] = []
            if replace_existing and (old_cids or old_doc_ids or self._sidecar.pending_deletions):
                raw_stale = list(self._sidecar.pending_deletions) + self._sidecar.collect_stale_doc_ids(old_cids, old_doc_ids, backend_keep_ids)
                stale_targets = [d for d in dict.fromkeys(raw_stale) if d not in backend_keep_ids]
            count = self._register_paper_chunks(
                paper_id, new_chunks, new_doc_ids, parents_by_id=new_parents, source_file=source_file,
                drop_old_cids=old_cids if replace_existing else None, extra_pending_deletions=stale_targets,
            )
            if stale_targets and not defer_stale_cleanup:
                self._cleanup_stale_paper_ids(stale_targets)
            return count

    def _index_pdf_for_paper(
        self,
        paper: PaperMetadata,
        pdf_path: Path,
        preparsed_pages: Optional[List[Dict[str, Any]]] = None,
        replace_existing: bool = False,
        llm_client: Optional[LLMClient] = None,
        source_file: Optional[str] = None,
        defer_stale_cleanup: bool = False,
    ) -> int:
        with self._storage_io_lock:
            old_cids, old_doc_ids = self._sidecar.get_paper_ids_for_replace(paper.paper_id) if replace_existing else ([], [])
            mm_res = self._run_with_llm(
                lambda: self._try_ingest_multimodal_async(paper, pdf_path, prior_doc_ids=old_doc_ids),
                llm_client=llm_client,
            )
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
                new_doc_ids = self._run_with_llm(
                    lambda: self._insert_chunks_lightrag_async(
                        paper, new_chunks, parents_by_id=new_parents, prior_doc_ids=old_doc_ids
                    ),
                    llm_client=llm_client,
                )

            if not new_chunks:
                raise ValueError(f"No extractable text chunks found in PDF '{pdf_path.name}' (possibly scanned or empty).")

            return self._commit_replacement_chunks(
                paper.paper_id, new_chunks, new_doc_ids, new_parents, old_cids, old_doc_ids, replace_existing,
                source_file=source_file, defer_stale_cleanup=defer_stale_cleanup,
            )

    def ingest_topic(self, query: str, max_papers: int = 3, llm_client: Optional[LLMClient] = None) -> Dict[str, Any]:
        papers = self.fetcher.search_papers(query=query, max_results=max_papers)
        total_chunks, success, failed = 0, 0, []
        for paper in papers:
            try:
                total_chunks += self.ingest_single_paper(paper, llm_client=llm_client)
                success += 1
            except Exception as exc:
                failed.append({"paper_id": paper.paper_id, "error": str(exc)})
        if success > 0:
            self.citation_graph.resolve_reference_titles(max_nodes=40)
            self.citation_graph.save()
        return {"papers_ingested": success, "chunks_indexed": total_chunks, "failed": failed}

    async def _ingest_content_list_async(
        self,
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        source_label: str,
        prior_doc_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[SectionChunk], List[str], Dict[str, str]]:
        self._guard_writable_embedder()
        await self._ensure_backends_async()
        chunks, tagged_items, parents_map = content_list_to_parent_child_items(paper, content_list, chunker=self.chunker)
        if not chunks:
            raise ValueError(f"No usable chunks extracted from '{source_label}'.")
        prior_set = set(prior_doc_ids or ())
        ra = self._rag_anything
        if ra is not None and hasattr(ra, "insert_content_list"):
            await self._prune_stuck_doc_status_async()
            base_doc_id = f"doc_{sanitize_id_token(paper.paper_id)}"
            doc_id = base_doc_id
            if doc_id in prior_set:
                rev = _content_revision_suffix([str(it.get("text") or "") for it in tagged_items])
                doc_id = f"{base_doc_id}_r{rev}"
            insert_fn = ra.insert_content_list
            with self._embed_role_lock:
                self._active_ingest_count += 1
            try:
                try:
                    await (
                        insert_fn(content_list=tagged_items, file_path=source_label, doc_id=doc_id)
                        if inspect.iscoroutinefunction(insert_fn)
                        else asyncio.to_thread(insert_fn, content_list=tagged_items, file_path=source_label, doc_id=doc_id)
                    )
                except TypeError:
                    await (
                        insert_fn(tagged_items, source_label)
                        if inspect.iscoroutinefunction(insert_fn)
                        else asyncio.to_thread(insert_fn, tagged_items, source_label)
                    )
                await self._verify_doc_status_async(self._lightrag, [doc_id], paper.paper_id, prior_set)
                return chunks, [doc_id], parents_map
            except Exception as exc:
                lr = self._lightrag
                if lr is not None and hasattr(lr, "adelete_by_doc_id") and doc_id not in prior_set:
                    try:
                        await lr.adelete_by_doc_id(doc_id)
                    except Exception:
                        pass
                raise _LightRAGIndexingError(f"LightRAG indexing failed for '{paper.paper_id}': {exc}") from exc
            finally:
                with self._embed_role_lock:
                    self._active_ingest_count = max(0, self._active_ingest_count - 1)
        try:
            new_doc_ids = await self._insert_chunks_lightrag_async(
                paper, chunks, parents_by_id=parents_map, prior_doc_ids=prior_doc_ids
            )
        except Exception as exc:
            raise _LightRAGIndexingError(f"LightRAG indexing failed for '{paper.paper_id}': {exc}") from exc
        return chunks, new_doc_ids, parents_map

    def _index_content_list_for_paper(
        self,
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        source_label: str,
        replace_existing: bool = False,
        llm_client: Optional[LLMClient] = None,
        defer_stale_cleanup: bool = False,
    ) -> int:
        with self._storage_io_lock:
            old_cids, old_doc_ids = self._sidecar.get_paper_ids_for_replace(paper.paper_id) if replace_existing else ([], [])
            new_chunks, new_doc_ids, new_parents = self._run_with_llm(
                lambda: self._ingest_content_list_async(paper, content_list, source_label, prior_doc_ids=old_doc_ids),
                llm_client=llm_client,
            )
            return self._commit_replacement_chunks(
                paper.paper_id, new_chunks, new_doc_ids, new_parents, old_cids, old_doc_ids, replace_existing,
                defer_stale_cleanup=defer_stale_cleanup,
            )

    def _cleanup_unused_html_images(
        self, paper_id: str, html_out_dir: Path, candidate_dirs: Optional[Set[Path]] = None
    ) -> None:
        if not html_out_dir.is_dir() or not candidate_dirs:
            return
        with self._lock:
            used_dirs = collect_html_image_dirs(html_out_dir, chunks=self.chunks_by_id.values(), paper_id=paper_id)
        cleanup_html_image_dirs(candidate_dirs, used_dirs)

    def ingest_single_paper(self, paper: PaperMetadata, force: bool = False, llm_client: Optional[LLMClient] = None) -> int:
        if not force and self.citation_graph.has_ingested_paper(paper.paper_id):
            with self._lock:
                if any(c.paper_id == paper.paper_id for c in self.chunks_by_id.values()):
                    return 0
        paper = self.fetcher.enrich_citations_openalex(paper)

        indexed: Optional[int] = None
        html_out_dir = (getattr(self.parser, "output_dir", None) or settings.parsed_md_dir) / paper.paper_id.replace("/", "_")
        if getattr(settings, "arxiv_prefer_html", True) and is_arxiv_paper_id(paper.paper_id):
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
                attempt_img_dirs = collect_html_image_dirs(html_out_dir, blocks=html_blocks)
                with self._storage_io_lock:
                    prev_snap = self._sidecar.export_snapshot()
                    prev_html_dirs = collect_html_image_dirs(
                        html_out_dir, chunks=prev_snap["chunks_by_id"].values(), paper_id=paper.paper_id
                    )
                    try:
                        indexed = self._index_content_list_for_paper(
                            paper=paper,
                            content_list=html_blocks,
                            source_label=self.html_parser.build_html_url(paper.paper_id),
                            replace_existing=True,
                            llm_client=llm_client,
                            defer_stale_cleanup=True,
                        )
                        self.citation_graph.add_paper(paper)
                        self.citation_graph.save()
                        self._flush_pending_stale_deletions()
                        self._cleanup_unused_html_images(paper.paper_id, html_out_dir, prev_html_dirs)
                        return indexed
                    except ValueError as exc:
                        cleanup_html_image_dirs(attempt_img_dirs, set())
                        logger.warning("ArXiv HTML yielded no usable chunks for '%s' (%s); falling back to PDF.", paper.paper_id, exc)
                        indexed = None
                    except Exception:
                        self._rollback_failed_commit(paper.paper_id, self._sidecar.doc_ids_by_paper.get(paper.paper_id, []), prev_snap)
                        cleanup_html_image_dirs(attempt_img_dirs, set())
                        raise

        pdf_path = self.fetcher.download_pdf(paper)
        with self._storage_io_lock:
            prev_snap = self._sidecar.export_snapshot()
            prev_html_dirs = collect_html_image_dirs(
                html_out_dir, chunks=prev_snap["chunks_by_id"].values(), paper_id=paper.paper_id
            )
            try:
                indexed = self._index_pdf_for_paper(
                    paper=paper,
                    pdf_path=pdf_path,
                    replace_existing=True,
                    llm_client=llm_client,
                    source_file=str(pdf_path),
                    defer_stale_cleanup=True,
                )
                self.citation_graph.add_paper(paper)
                self.citation_graph.save()
                self._flush_pending_stale_deletions()
                self._cleanup_unused_html_images(paper.paper_id, html_out_dir, prev_html_dirs)
                return indexed
            except Exception:
                self._rollback_failed_commit(paper.paper_id, self._sidecar.doc_ids_by_paper.get(paper.paper_id, []), prev_snap)
                raise

    def ingest_local_pdf(
        self,
        pdf_path: Path,
        title: Optional[str] = None,
        force: bool = False,
        llm_client: Optional[LLMClient] = None,
        paper_id_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        pdf_path = Path(pdf_path)
        paper_id = paper_id_override or sanitize_local_paper_id(pdf_path.stem)
        if not force and self.citation_graph.has_ingested_paper(paper_id):
            with self._lock:
                if any(c.paper_id == paper_id for c in self.chunks_by_id.values()):
                    node = self.citation_graph.get_paper_node(paper_id) or {}
                    existing_title = str(node.get("title") or title or pdf_path.stem)
                    logger.info("Skipping already-indexed local PDF '%s' (pass force=True to re-index).", paper_id)
                    return {"paper_id": paper_id, "title": existing_title, "chunks_indexed": 0, "skipped": True}
        pages = None if title else self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper_id)
        inferred_title = infer_pdf_title(pdf_path, pages, explicit_title=title)
        paper = PaperMetadata(
            paper_id=paper_id,
            title=inferred_title,
            authors=["Local Upload"],
            published_date=None,
            abstract="",
            pdf_url=None,
            local_pdf_path=str(pdf_path),
            categories=["local-pdf"],
            citation_count=0,
            openalex_id=None,
        )
        with self._storage_io_lock:
            prev_snap = self._sidecar.export_snapshot()
            try:
                indexed = self._index_pdf_for_paper(
                    paper=paper,
                    pdf_path=pdf_path,
                    preparsed_pages=pages,
                    replace_existing=True,
                    llm_client=llm_client,
                    source_file=str(pdf_path),
                    defer_stale_cleanup=True,
                )
                self.citation_graph.add_paper(paper)
                self.citation_graph.save()
                self._flush_pending_stale_deletions()
                return {"paper_id": paper_id, "title": inferred_title, "chunks_indexed": indexed}
            except Exception:
                self._rollback_failed_commit(paper_id, self._sidecar.doc_ids_by_paper.get(paper_id, []), prev_snap)
                raise

    def delete_paper(self, paper_id: str) -> int:
        with self._storage_io_lock:
            source_file = self._sidecar.get_source_file(paper_id)
            removed = self._remove_paper_from_registry_and_lightrag(paper_id)
            self.citation_graph.remove_paper(paper_id)
            cleanup_paper_disk_files(
                paper_id,
                raw_pdf_dir=getattr(self.fetcher, "download_dir", None) or settings.raw_pdf_dir,
                parsed_md_dir=getattr(self.parser, "output_dir", None) or settings.parsed_md_dir,
                source_file=source_file,
            )
            return removed

    def get_stats(self) -> Dict[str, Any]:
        g_stats = self.citation_graph.get_stats()
        with self._lock:
            indexed_chunks = len(self.chunks_by_id)
            distinct_papers = len({c.paper_id for c in self.chunks_by_id.values()})
        return {
            "engine": "lightrag",
            "working_dir": str(self.working_dir),
            "query_mode": settings.lightrag_query_mode,
            "embedder": type(self.embedder).__name__,
            "embedding_model": getattr(self.embedder, "model_name", settings.embedding_model),
            "embedding_dim": self.embedder.dimension,
            "reranker_model": getattr(self.reranker, "model_name", settings.reranker_model),
            "rag_anything_enabled": self._rag_anything is not None,
            "indexed_chunks": indexed_chunks,
            "indexed_papers": distinct_papers,
            **g_stats,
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
                return QueryParam(mode=cast(Any, mode), only_need_context=True, top_k=top_k)
            except TypeError:
                return QueryParam(mode=cast(Any, mode), only_need_context=True)
        except ImportError:
            return _QueryParamShim(mode=mode, only_need_context=True, top_k=top_k)

    async def _query_raw_contexts_async(self, sub_queries: List[str], active_mode: str) -> List[str]:
        lr = await self._ensure_backends_async()
        if lr is None:
            raise RuntimeError("Configured LightRAG instance is unavailable.")
        param = self._build_query_param(active_mode, top_k=settings.initial_top_k)
        raw_contexts: List[str] = []
        for sq in sub_queries:
            q_tok = _EMBED_IS_QUERY.set(True)
            with self._embed_role_lock:
                self._active_query_count += 1
            registered = self._register_query_texts([sq])
            try:
                if hasattr(lr, "aquery"):
                    res = await lr.aquery(sq, param=param)
                elif hasattr(lr, "query"):
                    res = await asyncio.to_thread(lr.query, sq, param=param)
                else:
                    raise RuntimeError("Configured LightRAG instance does not expose 'aquery' or 'query'.")
                if isinstance(res, str) and res.strip():
                    raw_contexts.append(res.strip())
                elif isinstance(res, dict) and res.get("context"):
                    raw_contexts.append(str(res["context"]).strip())
            except Exception as exc:
                logger.warning("LightRAG query failed for sub-query '%s': %s", sq, exc)
            finally:
                self._unregister_query_texts(registered)
                with self._embed_role_lock:
                    self._active_query_count = max(0, self._active_query_count - 1)
                    if self._active_query_count == 0:
                        self._pending_query_texts.clear()
                _EMBED_IS_QUERY.reset(q_tok)
        return raw_contexts

    @staticmethod
    def _distill_kg_context(raw_contexts: List[str], max_chars: int = 2200) -> str:
        blocks: List[str] = []
        for ctx in raw_contexts:
            head = _CHUNK_SECTION_SPLIT_RE.split(ctx, maxsplit=1)[0]
            cleaned = _SOURCE_TAG_LINE_RE.sub("", "\n".join(ln for ln in head.splitlines() if "[SOURCE_TAG:" not in ln)).strip()
            if cleaned and cleaned not in blocks:
                blocks.append(cleaned)
        merged = "\n\n".join(blocks).strip()
        return AgentNodes._compact(merged, max_chars) if merged else ""

    def _reconstruct_passages_and_kg(
        self,
        question: str,
        sub_queries: List[str],
        raw_contexts: List[str],
        paper_id_filter: Optional[str] = None,
        rerank_query: Optional[str] = None,
    ) -> Tuple[List[RetrievedPassage], List[str], str]:
        combined_raw = "\n\n".join(raw_contexts)
        kg_context = "" if paper_id_filter else self._distill_kg_context(raw_contexts)
        chunks_snapshot, parents_snapshot = self._sidecar.snapshot()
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

        active_rerank_query = rerank_query or question
        explicit = [
            RetrievedPassage(chunk=chunks_snapshot[cid], retrieval_score=0.0, rerank_score=0.0)
            for cid in matched_ids
        ]
        if explicit:
            explicit = self.reranker.rerank(query=active_rerank_query, passages=explicit, top_k=max(len(explicit), settings.rerank_top_k))
            for p in explicit:
                base_s = min(1.0, max(0.0, float(p.rerank_score)))
                p.rerank_score = min(1.0, base_s + 0.15 * (1.0 - base_s))

        target_k = min(max(1, settings.llm_max_context_passages), max(settings.rerank_top_k, len(explicit)))
        merged: Dict[str, RetrievedPassage] = {p.chunk.chunk_id: p for p in explicit}
        if len(merged) < settings.rerank_top_k:
            remaining = [c for cid, c in chunks_snapshot.items() if cid not in merged and (not paper_id_filter or c.paper_id == paper_id_filter)]
            if remaining:
                q_toks = set(tokenize_scientific_text(" ".join([active_rerank_query] + sub_queries + ([kg_context[:600]] if kg_context else []))))
                scored = sorted(
                    ((len(q_toks & set(tokenize_scientific_text(f"{c.paper_title} {c.section_title} {c.content}"))) / max(1, len(q_toks)), c) for c in remaining),
                    key=lambda pair: pair[0], reverse=True,
                )
                shortlist = [RetrievedPassage(chunk=c, retrieval_score=ov, rerank_score=ov) for ov, c in scored[: max(settings.initial_top_k * 2, 30)]]
                for p in self.reranker.rerank(query=active_rerank_query, passages=shortlist, top_k=settings.rerank_top_k):
                    if len(merged) >= target_k:
                        break
                    merged[p.chunk.chunk_id] = p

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
                sibling_pages = sorted(
                    {
                        pg
                        for scid in children_by_parent.get(pid, [])
                        if scid in chunks_snapshot
                        for pg in chunks_snapshot[scid].page_numbers
                    }
                ) or p.chunk.page_numbers
                expanded_chunk = p.chunk.model_copy(
                    update={
                        "content": parent_txt,
                        "page_numbers": sibling_pages,
                        "token_estimate": max(1, len(parent_txt) // 4),
                    }
                )
                final.append(RetrievedPassage(chunk=expanded_chunk, retrieval_score=p.retrieval_score, rerank_score=p.rerank_score))
            else:
                final.append(p)
        return final, self.citation_graph.get_related_papers(list({p.chunk.paper_id for p in final})), kg_context

    def _retrieve_stage1(self, state: ResearchAgentState, active_mode: str, active_llm: LLMClient) -> Tuple[ResearchAgentState, str]:
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        state = nodes.decompose_query(state)
        sub_queries = state.get("sub_queries") or [state["question"]]
        rerank_query = state.get("contextual_query") or state["question"]

        async def _query_with_llm() -> List[str]:
            tok = _ACTIVE_LLM_CLIENT.set(active_llm)
            try:
                return await self._query_raw_contexts_async(sub_queries=sub_queries, active_mode=active_mode)
            finally:
                _ACTIVE_LLM_CLIENT.reset(tok)

        raw_contexts = self._loop_runner.run(_query_with_llm())
        passages, related, kg_context = self._reconstruct_passages_and_kg(
            question=state["question"],
            sub_queries=sub_queries,
            raw_contexts=raw_contexts,
            paper_id_filter=state.get("paper_id_filter"),
            rerank_query=rerank_query,
        )
        state["retrieved_passages"] = passages
        state["related_papers_from_graph"] = related
        return state, kg_context

    @staticmethod
    def _build_lightrag_synthesis_prompt(
        question: str,
        passages: List[RetrievedPassage],
        kg_context: str,
        history: Optional[Sequence[ChatTurn]] = None,
    ) -> str:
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
        history_block = AgentNodes.format_history_block(history)
        history_sec = f"\n\n{history_block}" if history_block else ""
        return f"Context Passages:\n{ctx_str}{kg_sec}{history_sec}\n\nUser Question: {question}\n\nSynthesized Literature Review Answer:"

    def run(
        self,
        question: str,
        language: str = "vi",
        paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
        history: Optional[Sequence[Any]] = None,
    ) -> SynthesisResponse:
        active_llm = llm_client or self.llm_client
        lang = language or getattr(settings, "llm_language", "vi")
        norm_history = normalize_chat_history(history)
        state: ResearchAgentState = {
            "question": question,
            "language": lang,
            "paper_id_filter": paper_id_filter,
            "history": norm_history,
        }
        state, kg_context = self._retrieve_stage1(state, active_mode=self._resolve_query_mode(mode), active_llm=active_llm)
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        prompt = self._build_lightrag_synthesis_prompt(question, state.get("retrieved_passages", []), kg_context, history=norm_history)
        state = nodes.synthesize_answer(state, prompt_override=prompt)
        state = nodes.verify_grounding(state)
        return SynthesisResponse(
            question=question,
            sub_queries=state.get("sub_queries", [question]),
            answer=state.get("draft_answer", ""),
            citations=state.get("retrieved_passages", []),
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
        history: Optional[Sequence[Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        t_start = time.perf_counter()
        active_llm = llm_client or self.llm_client
        active_mode = self._resolve_query_mode(mode)
        lang = language or getattr(settings, "llm_language", "vi")
        norm_history = normalize_chat_history(history)
        state: ResearchAgentState = {
            "question": question,
            "language": lang,
            "paper_id_filter": paper_id_filter,
            "history": norm_history,
        }

        yield {"type": "status", "stage": "retrieval", "message": f"Searching Knowledge Graph & sources (LightRAG {active_mode})..."}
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
        yield {"type": "status", "stage": "generation", "message": "Waiting for the model's first token..."}

        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        prompt = self._build_lightrag_synthesis_prompt(question, passages, kg_context, history=norm_history)
        yield from nodes.synthesize_answer_stream(state, prompt_override=prompt)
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
