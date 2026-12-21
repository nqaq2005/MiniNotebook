"""Orchestrator wrapping LightRAG, RAG-Anything, VLM, and ChunkSidecarStore."""

import asyncio
import inspect
import json
import logging
import os
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Sequence, Tuple, TypeVar

from src.agent.nodes import LLMClient
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import EmbedderProtocol, get_default_embedder
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.arxiv_html_parser import ArxivHTMLParser
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.models.schemas import PaperMetadata, SectionChunk
from src.rag_engines.ingest_mixin import LightRAGIngestMixin
from src.rag_engines.loop_runner import (
    _ACTIVE_LLM_CLIENT as _ACTIVE_LLM_CLIENT,
)
from src.rag_engines.loop_runner import (
    _CHUNK_ID_MARKER_RE as _CHUNK_ID_MARKER_RE,
)
from src.rag_engines.loop_runner import (
    _CHUNK_SECTION_SPLIT_RE as _CHUNK_SECTION_SPLIT_RE,
)
from src.rag_engines.loop_runner import (
    _EMBED_IS_QUERY as _EMBED_IS_QUERY,
)
from src.rag_engines.loop_runner import (
    _EMPTY_KEYWORDS_JSON as _EMPTY_KEYWORDS_JSON,
)
from src.rag_engines.loop_runner import (
    _ENGINE_REGISTRY as _ENGINE_REGISTRY,
)
from src.rag_engines.loop_runner import (
    _SHARED_LOOP_RUNNER as _SHARED_LOOP_RUNNER,
)
from src.rag_engines.loop_runner import (
    _SOURCE_TAG_LINE_RE as _SOURCE_TAG_LINE_RE,
)
from src.rag_engines.loop_runner import (
    VALID_LIGHTRAG_MODES as VALID_LIGHTRAG_MODES,
)
from src.rag_engines.loop_runner import (
    _AsyncLoopRunner as _AsyncLoopRunner,
)
from src.rag_engines.loop_runner import (
    _content_revision_suffix as _content_revision_suffix,
)
from src.rag_engines.loop_runner import (
    _doc_status_value as _doc_status_value,
)
from src.rag_engines.loop_runner import (
    _EmbeddingFuncShim as _EmbeddingFuncShim,
)
from src.rag_engines.loop_runner import (
    _EngineMethodProxy as _EngineMethodProxy,
)
from src.rag_engines.loop_runner import (
    _is_delete_ok as _is_delete_ok,
)
from src.rag_engines.loop_runner import (
    _LightRAGIndexingError as _LightRAGIndexingError,
)
from src.rag_engines.loop_runner import (
    _QueryParamShim as _QueryParamShim,
)
from src.rag_engines.loop_runner import (
    get_shared_ollama_sem as get_shared_ollama_sem,
)
from src.rag_engines.query_mixin import LightRAGQueryMixin
from src.rag_engines.sidecar_store import (
    ChunkSidecarStore,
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

# Backward-compatible re-exports
_detect_image_mime_and_b64 = detect_image_mime_and_b64
_sanitize_id_token = sanitize_id_token


class LightRAGEngine(LightRAGIngestMixin, LightRAGQueryMixin):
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
        if self._ollama_sem is None:
            self._ollama_sem = get_shared_ollama_sem()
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
                except Exception as exc:
                    logger.debug("Failed to parse keyword extraction JSON for query-role tracking: %s", exc)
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

