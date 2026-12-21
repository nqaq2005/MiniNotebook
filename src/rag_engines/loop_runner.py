"""Shared asyncio event-loop runner, callback proxy, shims, and LightRAG helpers."""

import asyncio
import atexit
import contextvars
import hashlib
import logging
import re
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, List, Optional, Sequence, TypeVar

from src.agent.nodes import LLMClient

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
_ENGINE_REGISTRY: Dict[str, "weakref.ref[Any]"] = {}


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
                    except Exception as exc:
                        logger.debug("Background loop task cleanup failed during shutdown: %s", exc)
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
                pass  # loop already stopped or closed
        if thread and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=3.0)


# Process-wide shared event loop & Ollama semaphore so multiple notebooks/engines
# never hit LightRAG shared_storage asyncio.Lock cross-loop errors.
_SHARED_LOOP_RUNNER = _AsyncLoopRunner()
_SHARED_OLLAMA_SEM: Optional[asyncio.Semaphore] = None
_SHARED_OLLAMA_SEM_LOCK = threading.Lock()
atexit.register(_SHARED_LOOP_RUNNER.close)


def get_shared_ollama_sem() -> asyncio.Semaphore:
    """Return the process-wide asyncio.Semaphore(1) serializing local Ollama calls."""
    global _SHARED_OLLAMA_SEM
    with _SHARED_OLLAMA_SEM_LOCK:
        if _SHARED_OLLAMA_SEM is None:
            _SHARED_OLLAMA_SEM = asyncio.Semaphore(1)
        return _SHARED_OLLAMA_SEM
