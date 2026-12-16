import hashlib
import hmac
import json
import logging
import sys
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import __version__
from src.agent.nodes import LLMClient
from src.agent.workflow import passage_to_dict
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.ingestion.pipeline import sanitize_local_paper_id, validate_paper_id
from src.models.schemas import ChatTurn
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync
from src.storage.notebook_manager import DEFAULT_NOTEBOOK_ID, NotebookManager, NotebookWorkspace, validate_notebook_id

drive_sync: Optional[DriveSync] = DriveSync.from_settings()
active_engine: str = "lightrag"
citation_graph = CitationGraphStore()
shared_reranker = CrossEncoderReranker()
lightrag_engine = LightRAGEngine(reranker=shared_reranker, citation_graph=citation_graph)
notebook_manager = NotebookManager(
    default_engine_getter=lambda: (citation_graph, lightrag_engine),
    shared_embedder=lightrag_engine.embedder,
    shared_reranker=shared_reranker,
)
_upload_file_lock = threading.Lock()
_upload_records: Dict[Path, Dict[str, Any]] = {}

if drive_sync is not None:
    drive_sync.register_lock("citation_graph", citation_graph._lock)
    drive_sync.register_lock("lightrag_storage", lightrag_engine._storage_io_lock)


class _JobPollAccessFilter(logging.Filter):
    """Hide repetitive 200 OK polling lines for GET /api/jobs/... from uvicorn.access."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            if '"GET /api/jobs/' in msg and ' 200' in msg:
                return False
        except Exception:
            pass
        return True


logging.getLogger("uvicorn.access").addFilter(_JobPollAccessFilter())


class _BackgroundJobManager:
    """Thread-safe in-memory job runner for long-running ingest/upload tasks (avoids proxy timeouts like Cloudflare HTTP 524)."""

    MAX_HISTORY = 200
    MAX_PENDING = 20

    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._sync_cond = threading.Condition(self._lock)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._futures: Dict[str, Future[Any]] = {}
        self._cancel_cleanups: Dict[str, Callable[[], None]] = {}
        self._deleting_notebooks: Dict[str, str] = {}
        self._active_sync_ops: Dict[str, int] = {}
        self._accepting: bool = True
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mininotebook-job")

    @contextmanager
    def track_sync_op(self, notebook_id: str) -> Iterator[None]:
        with self._lock:
            if not self._accepting:
                raise HTTPException(status_code=503, detail="Server is shutting down; not accepting requests.")
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is being deleted.")
            self._active_sync_ops[notebook_id] = self._active_sync_ops.get(notebook_id, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                rem = max(0, self._active_sync_ops.get(notebook_id, 0) - 1)
                if rem == 0:
                    self._active_sync_ops.pop(notebook_id, None)
                else:
                    self._active_sync_ops[notebook_id] = rem
                self._sync_cond.notify_all()

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self.MAX_HISTORY:
            return
        finished = sorted(
            (jid for jid, j in self._jobs.items() if j["status"] in ("completed", "failed")),
            key=lambda jid: self._jobs[jid]["updated_at"],
        )
        for jid in finished[: max(0, len(self._jobs) - self.MAX_HISTORY)]:
            self._jobs.pop(jid, None)
            self._futures.pop(jid, None)
            self._cancel_cleanups.pop(jid, None)

    def reserve_or_reject(self, notebook_id: str = "default") -> None:
        with self._lock:
            if not self._accepting:
                raise HTTPException(status_code=503, detail="Server is shutting down; not accepting new jobs.")
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is being deleted.")
            active_count = sum(1 for j in self._jobs.values() if j["status"] in ("queued", "running"))
            if active_count >= self.MAX_PENDING:
                raise HTTPException(status_code=429, detail="Too many pending background jobs; please retry shortly.")

    def submit(
        self,
        kind: str,
        stage: str,
        fn: Callable[[], Dict[str, Any]],
        notebook_id: str = "default",
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:16]
        now = time.time()
        record: Dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "notebook_id": notebook_id,
            "status": "queued",
            "stage": stage,
            "created_at": now,
            "updated_at": now,
            "result": None,
            "error": None,
            "status_code": None,
        }
        cancelled_before_start = False

        def _worker() -> None:
            with self._lock:
                if (
                    cancelled_before_start
                    or not self._accepting
                    or notebook_id in self._deleting_notebooks
                    or job_id not in self._jobs
                    or self._jobs[job_id].get("status") == "failed"
                ):
                    if job_id in self._jobs:
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["stage"] = "cancelled"
                        self._jobs[job_id]["error"] = "Cancelled before execution."
                        self._jobs[job_id]["status_code"] = 499
                        self._jobs[job_id]["updated_at"] = time.time()
                    cleanup = self._cancel_cleanups.pop(job_id, None)
                    if cleanup is not None:
                        try:
                            cleanup()
                        except Exception:
                            pass
                    return
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["updated_at"] = time.time()
            try:
                res = fn()
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["stage"] = "completed"
                    self._jobs[job_id]["result"] = res
                    self._jobs[job_id]["updated_at"] = time.time()
            except HTTPException as exc:
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc.detail)
                    self._jobs[job_id]["status_code"] = exc.status_code
                    self._jobs[job_id]["updated_at"] = time.time()
            except ImportError as exc:
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = f"Thiếu thư viện Graph-RAG ({exc}). Cài đặt: pip install lightrag-hku raganything numpy"
                    self._jobs[job_id]["status_code"] = 503
                    self._jobs[job_id]["updated_at"] = time.time()
            except ValueError as exc:
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["status_code"] = 400
                    self._jobs[job_id]["updated_at"] = time.time()
            except Exception as exc:
                logger.exception("Background job %s (%s) failed", job_id, kind)
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["status_code"] = 500
                    self._jobs[job_id]["updated_at"] = time.time()

        with self._lock:
            if not self._accepting:
                raise HTTPException(status_code=503, detail="Server is shutting down; not accepting new jobs.")
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is being deleted.")
            active_count = sum(1 for j in self._jobs.values() if j["status"] in ("queued", "running"))
            if active_count >= self.MAX_PENDING:
                raise HTTPException(status_code=429, detail="Too many pending background jobs; please retry shortly.")
            self._jobs[job_id] = record
            if on_cancel is not None:
                self._cancel_cleanups[job_id] = on_cancel
            self._prune_locked()
            snapshot = dict(record)
            try:
                fut = self._executor.submit(_worker)
            except Exception:
                cancelled_before_start = True
                self._jobs.pop(job_id, None)
                self._futures.pop(job_id, None)
                self._cancel_cleanups.pop(job_id, None)
                raise
            self._futures[job_id] = fut
        return snapshot

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            out = dict(rec)
        end_t = out["updated_at"] if out["status"] in ("completed", "failed") else time.time()
        out["elapsed_seconds"] = round(max(0.0, end_t - out["created_at"]), 1)
        return out

    def list_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)[:limit]
            items = [dict(j) for j in ordered]
        now = time.time()
        for it in items:
            end_t = it["updated_at"] if it["status"] in ("completed", "failed") else now
            it["elapsed_seconds"] = round(max(0.0, end_t - it["created_at"]), 1)
        return items

    def begin_notebook_delete(self, notebook_id: str, timeout: float = 15.0) -> str:
        deadline = time.monotonic() + max(0.1, float(timeout))
        token = uuid.uuid4().hex
        with self._lock:
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is already being deleted.")
            self._deleting_notebooks[notebook_id] = token
            to_wait: List[Future[Any]] = []
            for jid, job in self._jobs.items():
                if job.get("notebook_id") != notebook_id:
                    continue
                fut = self._futures.get(jid)
                if fut is None:
                    continue
                if fut.cancel():
                    job["status"] = "failed"
                    job["stage"] = "cancelled"
                    job["error"] = f"Notebook '{notebook_id}' was deleted."
                    job["status_code"] = 409
                    job["updated_at"] = time.time()
                    cleanup = self._cancel_cleanups.pop(jid, None)
                    if cleanup is not None:
                        try:
                            cleanup()
                        except Exception:
                            pass
                elif not fut.done():
                    to_wait.append(fut)
        if to_wait:
            futures_wait(to_wait, timeout=max(0.05, deadline - time.monotonic()))
        with self._lock:
            while self._active_sync_ops.get(notebook_id, 0) > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._sync_cond.wait(timeout=rem)
            still_running = any(not f.done() for f in to_wait) or self._active_sync_ops.get(notebook_id, 0) > 0
            if still_running:
                if self._deleting_notebooks.get(notebook_id) == token:
                    self._deleting_notebooks.pop(notebook_id, None)
                raise HTTPException(
                    status_code=409,
                    detail=f"Notebook '{notebook_id}' still has active jobs running; please retry deletion shortly.",
                )
        return token

    def end_notebook_delete(self, notebook_id: str, token: Optional[str] = None) -> None:
        with self._lock:
            if token is None or self._deleting_notebooks.get(notebook_id) == token:
                self._deleting_notebooks.pop(notebook_id, None)

    def shutdown(self, timeout: float = 15.0) -> None:
        with self._lock:
            self._accepting = False
            to_wait: List[Future[Any]] = []
            for jid, fut in list(self._futures.items()):
                if fut.cancel():
                    job = self._jobs.get(jid)
                    if job is not None and job.get("status") == "queued":
                        job["status"] = "failed"
                        job["stage"] = "cancelled"
                        job["error"] = "Cancelled during server shutdown."
                        job["status_code"] = 503
                        job["updated_at"] = time.time()
                    cleanup = self._cancel_cleanups.pop(jid, None)
                    if cleanup is not None:
                        try:
                            cleanup()
                        except Exception:
                            pass
                elif not fut.done():
                    to_wait.append(fut)
        if to_wait:
            futures_wait(to_wait, timeout=timeout)
        self._executor.shutdown(wait=False, cancel_futures=True)


job_manager = _BackgroundJobManager(max_workers=2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if drive_sync is not None and not getattr(drive_sync, "_pulled", False):
        pull_rep = drive_sync.pull()
        if not pull_rep.ok:
            print(f"[MiniNotebook] DriveSync pull warnings: {pull_rep.errors}")
        if pull_rep.ok or pull_rep.copied > 0:
            citation_graph.load()
            lightrag_engine.reload_storage()
            notebook_manager.reload_all()
    yield
    job_manager.shutdown()
    notebook_manager.close_all()
    if lightrag_engine is not None:
        lightrag_engine.close()
    if drive_sync is not None:
        drive_sync.flush()


logger = logging.getLogger(__name__)
_auth_enabled = bool((getattr(settings, "api_auth_token", "") or "").strip())
app = FastAPI(
    title="MiniNotebook API",
    description="NotebookLM-Style AI Research Assistant & Multimodal Graph-RAG Workspace",
    version=__version__,
    lifespan=lifespan,
    docs_url=None if _auth_enabled else "/docs",
    redoc_url=None,
    openapi_url=None if _auth_enabled else "/openapi.json",
)


@app.middleware("http")
async def _api_auth_middleware(request: Request, call_next):
    expected = (getattr(settings, "api_auth_token", "") or "").strip()
    if expected and request.url.path.startswith("/api/") and request.method != "OPTIONS":
        auth = request.headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        provided = bearer or request.headers.get("x-api-key", "").strip()
        if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            return JSONResponse(status_code=401, content={"detail": "Unauthorized: missing or invalid API token."})
    return await call_next(request)


_cors_origins = [o.strip() for o in (getattr(settings, "cors_allow_origins", "") or "").split(",") if o.strip()] or [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
app.add_middleware(CORSMiddleware, allow_origins=_cors_origins, allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

_shared_llm_client: Optional[LLMClient] = None
HTML_PATH = Path(__file__).resolve().parent / "index.html"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _get_chunks_snapshot(engine: Optional[LightRAGEngine] = None):
    eng = engine or lightrag_engine
    with eng._lock:
        return list(eng.chunks_by_id.values())


def _get_embedder_name() -> str:
    return type(lightrag_engine.embedder).__name__


def _get_active_embedding_model() -> str:
    return getattr(lightrag_engine.embedder, "model_name", settings.embedding_model)


def _extract_notebook_id(request: Optional[Request] = None, explicit_id: Optional[str] = None) -> str:
    raw_id = (
        explicit_id
        or (request.headers.get("x-notebook-id") if request is not None else None)
        or (request.query_params.get("notebook_id") if request is not None else None)
        or "default"
    )
    try:
        return validate_notebook_id(raw_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_notebook(request: Optional[Request] = None, explicit_id: Optional[str] = None) -> NotebookWorkspace:
    nb_id = _extract_notebook_id(request, explicit_id=explicit_id)
    try:
        return notebook_manager.get_workspace(nb_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _trigger_drive_sync() -> None:
    if drive_sync is not None:
        drive_sync.schedule_push()


def get_shared_llm_client() -> LLMClient:
    global _shared_llm_client
    if _shared_llm_client is None:
        _shared_llm_client = LLMClient()
    return _shared_llm_client


class CreateNotebookRequest(BaseModel):
    title: str
    notebook_id: Optional[str] = None


class RenameNotebookRequest(BaseModel):
    title: str


class IngestRequest(BaseModel):
    query: str
    max_papers: int = 2
    notebook_id: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    api_key: Optional[str] = None
    reasoning_effort: Optional[str] = None


class AskRequest(BaseModel):
    question: str
    search_mode: str = "hybrid"
    lightrag_mode: Optional[str] = None
    paper_id_filter: Optional[str] = None
    notebook_id: Optional[str] = None
    history: List[ChatTurn] = []
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    api_key: Optional[str] = None
    reasoning_effort: Optional[str] = None
    language: Optional[str] = "vi"


def _truncate_title(title: str, max_len: int = 38) -> str:
    cleaned = " ".join(title.split())
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1].rstrip() + "…"


def _build_papers_list(
    engine: Optional[LightRAGEngine] = None,
    graph_store: Optional[CitationGraphStore] = None,
) -> List[dict]:
    eng = engine or lightrag_engine
    cg = graph_store or citation_graph
    chunks_by_paper = defaultdict(list)
    for c in _get_chunks_snapshot(eng):
        chunks_by_paper[c.paper_id].append(c)
    with cg._lock:
        nodes = [(nid, dict(attr), cg.graph.out_degree(nid)) for nid, attr in cg.graph.nodes(data=True)]
    items = []
    for node_id, attr, out_deg in nodes:
        if not attr.get("ingested", False):
            continue
        chunks = chunks_by_paper.get(node_id, [])
        abstract = next((c.content for c in chunks if c.section_title.lower() == "abstract"), "")
        items.append({
            "paper_id": node_id,
            "title": attr.get("title", node_id),
            "authors": attr.get("authors", []),
            "published_date": attr.get("published_date") or "N/A",
            "citation_count": attr.get("citation_count", 0),
            "out_refs": out_deg,
            "chunk_count": len(chunks),
            "sections": list(dict.fromkeys(c.section_title for c in chunks)),
            "abstract": abstract[:550] + ("…" if len(abstract) > 550 else ""),
        })
    return items


def _build_suggestions(papers: List[dict]) -> List[dict]:
    if not papers:
        return []
    first = papers[0]["title"]
    suggestions = [{
        "label": f"Main contributions of {_truncate_title(first, 36)}",
        "question": f"What are the main methodology, architectural innovations, and key experimental findings of '{first}'?",
    }]
    if len(papers) >= 2:
        second = papers[1]["title"]
        suggestions.append({
            "label": f"Compare: {_truncate_title(first, 20)} vs {_truncate_title(second, 20)}",
            "question": f"Compare the methodology, key differences, and experimental results between '{first}' and '{second}'.",
        })
    else:
        suggestions.append({
            "label": "Experimental setup & benchmarks",
            "question": f"What datasets, evaluation metrics, and ablation studies are reported in '{first}'?",
        })
    suggestions.append({
        "label": "Synthesis of limitations & future work",
        "question": "What are the main limitations, bottlenecks, or future work directions discussed across the indexed papers?",
    })
    return suggestions


def _build_llm_client(req: AskRequest) -> LLMClient:
    return LLMClient(
        api_key=req.api_key or None,
        model_name=req.llm_model or None,
        provider=req.llm_provider or None,
        base_url=req.llm_base_url if req.llm_base_url is not None else None,
        reasoning_effort=req.reasoning_effort or None,
    )


def _build_optional_llm_client(
    llm_provider: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Optional[LLMClient]:
    if not any(v is not None and (v == "" or str(v).strip()) for v in (llm_provider, llm_model, llm_base_url, api_key, reasoning_effort)):
        return None
    try:
        return LLMClient(
            api_key=api_key or None,
            model_name=llm_model or None,
            provider=llm_provider or None,
            base_url=llm_base_url if llm_base_url is not None else None,
            reasoning_effort=reasoning_effort or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _prepare_ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        llm_client = _build_llm_client(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    lang = req.language or getattr(settings, "llm_language", "vi")
    return question, lang, llm_client


def _file_sha256_matches(path: Path, expected_size: int, expected_digest: str) -> bool:
    if not path.exists() or not path.is_file():
        return False
    if path.stat().st_size != expected_size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest() == expected_digest


def _save_uploaded_pdf(file: UploadFile, raw_pdf_dir: Optional[Path] = None) -> tuple[Path, bool]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File size exceeds the maximum limit of 50MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format (missing %PDF- header).")

    digest = hashlib.sha256(content).hexdigest()
    target_dir = raw_pdf_dir or settings.raw_pdf_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    base_stem = sanitize_local_paper_id(Path(file.filename).stem)
    with _upload_file_lock:
        save_path = target_dir / f"{base_stem}.pdf"
        if save_path.exists():
            if _file_sha256_matches(save_path, len(content), digest):
                rec = _upload_records.setdefault(save_path, {"refs": 0, "created_new": False, "committed": True})
                rec["refs"] += 1
                return save_path, False
            save_path = target_dir / f"{base_stem}_{digest[:6]}.pdf"
            if save_path.exists():
                if _file_sha256_matches(save_path, len(content), digest):
                    rec = _upload_records.setdefault(save_path, {"refs": 0, "created_new": False, "committed": True})
                    rec["refs"] += 1
                    return save_path, False
                idx = 1
                while True:
                    cand = target_dir / f"{base_stem}_{digest[:6]}_{idx}.pdf"
                    if not cand.exists():
                        save_path = cand
                        break
                    if _file_sha256_matches(cand, len(content), digest):
                        rec = _upload_records.setdefault(cand, {"refs": 0, "created_new": False, "committed": True})
                        rec["refs"] += 1
                        return cand, False
                    idx += 1
        save_path.write_bytes(content)
        _upload_records[save_path] = {"refs": 1, "created_new": True, "committed": False}
        return save_path, True


def _commit_upload_ref(save_path: Path) -> None:
    with _upload_file_lock:
        rec = _upload_records.get(save_path)
        if rec is None:
            return
        rec["committed"] = True
        rec["refs"] = max(0, int(rec.get("refs", 0)) - 1)
        if rec["refs"] == 0:
            _upload_records.pop(save_path, None)


def _rollback_uploaded_pdf(save_path: Path, _created_new: bool = False) -> None:
    with _upload_file_lock:
        rec = _upload_records.get(save_path)
        if rec is None:
            return
        rem = max(0, int(rec.get("refs", 0)) - 1)
        rec["refs"] = rem
        if rem > 0:
            return
        should_unlink = bool(rec.get("created_new") and not rec.get("committed"))
        _upload_records.pop(save_path, None)
        if should_unlink and save_path.exists():
            try:
                save_path.unlink()
            except OSError:
                pass


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    if not HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(HTML_PATH)


@app.get("/api/notebooks")
def list_notebooks():
    return {"notebooks": notebook_manager.list_notebooks()}


@app.post("/api/notebooks", status_code=201)
def create_notebook(req: CreateNotebookRequest):
    try:
        info = notebook_manager.create_notebook(title=req.title, notebook_id=req.notebook_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _trigger_drive_sync()
    return info


@app.patch("/api/notebooks/{notebook_id:path}")
def rename_notebook(notebook_id: str, req: RenameNotebookRequest):
    try:
        info = notebook_manager.rename_notebook(notebook_id=notebook_id, title=req.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _trigger_drive_sync()
    return info


@app.delete("/api/notebooks/{notebook_id:path}")
def delete_notebook(notebook_id: str):
    try:
        nb_id = validate_notebook_id(notebook_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if nb_id == DEFAULT_NOTEBOOK_ID:
        raise HTTPException(status_code=400, detail="Cannot delete the default notebook.")
    if not notebook_manager.has_notebook_or_pending_cleanup(nb_id):
        raise HTTPException(status_code=404, detail=f"Notebook '{nb_id}' not found.")
    delete_token = job_manager.begin_notebook_delete(nb_id)
    try:
        res = notebook_manager.delete_notebook(notebook_id=nb_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        job_manager.end_notebook_delete(nb_id, delete_token)
    _trigger_drive_sync()
    return res


@app.get("/api/stats")
def get_stats(request: Request):
    ws = _resolve_notebook(request)
    g_stats = ws.citation_graph.get_stats()
    papers = _build_papers_list(ws.engine, ws.citation_graph)
    return {
        "notebook": {"notebook_id": ws.notebook_id, "title": ws.title},
        "notebooks": notebook_manager.list_notebooks(),
        "metrics": {
            "ingested_papers": len(papers),
            "indexed_chunks": len(_get_chunks_snapshot(ws.engine)),
            "total_nodes": g_stats.get("total_nodes", len(papers)),
            "total_citation_edges": g_stats.get("total_citation_edges", 0),
        },
        "config": {
            "rag_engine": active_engine,
            "embedding_backend": settings.embedding_backend,
            "reranker_backend": settings.reranker_backend,
            "lightrag_query_mode": settings.lightrag_query_mode,
            "arxiv_prefer_html": getattr(settings, "arxiv_prefer_html", True),
            "drive_sync_enabled": drive_sync is not None,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
            "llm_reasoning_effort": settings.llm_reasoning_effort,
            "llm_language": getattr(settings, "llm_language", "vi"),
            "llm_configured": get_shared_llm_client().is_configured,
            "embedder": _get_embedder_name(),
            "embedding_model": _get_active_embedding_model(),
            "reranker_model": shared_reranker.model_name,
        },
        "papers": papers,
        "suggestions": _build_suggestions(papers),
        "graph": {"total_nodes": g_stats["total_nodes"], "total_edges": g_stats["total_citation_edges"]},
        "drive_sync": drive_sync.status() if drive_sync is not None else None,
    }


@app.post("/api/ingest")
def ingest_papers(req: IngestRequest, request: Request):
    nb_id = _extract_notebook_id(request, explicit_id=req.notebook_id)
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Truy vấn tìm kiếm không được để trống.")
    override_llm = _build_optional_llm_client(
        llm_provider=req.llm_provider,
        llm_model=req.llm_model,
        llm_base_url=req.llm_base_url,
        api_key=req.api_key,
        reasoning_effort=req.reasoning_effort,
    )
    try:
        with job_manager.track_sync_op(nb_id):
            ws = _resolve_notebook(request, explicit_id=nb_id)
            kwargs: Dict[str, Any] = {"query": query, "max_papers": max(1, min(req.max_papers, 10))}
            if override_llm is not None:
                kwargs["llm_client"] = override_llm
            stats = ws.engine.ingest_topic(**kwargs)
            _trigger_drive_sync()
            return stats
    except HTTPException:
        raise
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Thiếu thư viện Graph-RAG ({exc}). Cài đặt: pip install lightrag-hku raganything numpy",
        ) from exc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi tải hoặc lập chỉ mục từ ArXiv: {str(e)}") from e


@app.post("/api/ingest/async", status_code=202)
def ingest_papers_async(req: IngestRequest, request: Request):
    nb_id = _extract_notebook_id(request, explicit_id=req.notebook_id)
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Truy vấn tìm kiếm không được để trống.")
    max_papers = max(1, min(req.max_papers, 10))
    override_llm = _build_optional_llm_client(
        llm_provider=req.llm_provider,
        llm_model=req.llm_model,
        llm_base_url=req.llm_base_url,
        api_key=req.api_key,
        reasoning_effort=req.reasoning_effort,
    )

    def _run() -> Dict[str, Any]:
        try:
            live_ws = notebook_manager.get_workspace(nb_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Notebook '{nb_id}' not found.") from exc
        kwargs: Dict[str, Any] = {"query": query, "max_papers": max_papers}
        if override_llm is not None:
            kwargs["llm_client"] = override_llm
        stats = live_ws.engine.ingest_topic(**kwargs)
        _trigger_drive_sync()
        return stats

    with job_manager.track_sync_op(nb_id):
        ws = _resolve_notebook(request, explicit_id=nb_id)
        return job_manager.submit(
            kind="ingest",
            stage=f"Đang tải & lập chỉ mục '{query}'...",
            fn=_run,
            notebook_id=ws.notebook_id,
        )


@app.post("/api/upload")
def upload_pdf(
    request: Request,
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    notebook_id: Optional[str] = Form(None),
    llm_provider: Optional[str] = Form(None),
    llm_model: Optional[str] = Form(None),
    llm_base_url: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    reasoning_effort: Optional[str] = Form(None),
):
    nb_id = _extract_notebook_id(request, explicit_id=notebook_id)
    override_llm = _build_optional_llm_client(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
    )
    with job_manager.track_sync_op(nb_id):
        ws = _resolve_notebook(request, explicit_id=nb_id)
        save_path, created_new = _save_uploaded_pdf(file, raw_pdf_dir=ws.raw_pdf_dir)
        clean_title = title.strip() if title and title.strip() else None
        try:
            kwargs: Dict[str, Any] = {"pdf_path": save_path, "title": clean_title}
            if override_llm is not None:
                kwargs["llm_client"] = override_llm
            info = ws.engine.ingest_local_pdf(**kwargs)
        except Exception as exc:
            _rollback_uploaded_pdf(save_path, created_new)
            if isinstance(exc, HTTPException):
                raise
            if isinstance(exc, ImportError):
                raise HTTPException(
                    status_code=503,
                    detail=f"Thiếu thư viện Graph-RAG ({exc}). Cài đặt: pip install lightrag-hku raganything numpy",
                ) from exc
            if isinstance(exc, ValueError):
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {exc}") from exc
        _commit_upload_ref(save_path)
        _trigger_drive_sync()
        return info


@app.post("/api/upload/async", status_code=202)
def upload_pdf_async(
    request: Request,
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    notebook_id: Optional[str] = Form(None),
    llm_provider: Optional[str] = Form(None),
    llm_model: Optional[str] = Form(None),
    llm_base_url: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    reasoning_effort: Optional[str] = Form(None),
):
    nb_id = _extract_notebook_id(request, explicit_id=notebook_id)
    override_llm = _build_optional_llm_client(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
    )
    with job_manager.track_sync_op(nb_id):
        ws = _resolve_notebook(request, explicit_id=nb_id)
        job_manager.reserve_or_reject(ws.notebook_id)
        save_path, created_new = _save_uploaded_pdf(file, raw_pdf_dir=ws.raw_pdf_dir)
        clean_title = title.strip() if title and title.strip() else None

        def _run() -> Dict[str, Any]:
            try:
                try:
                    live_ws = notebook_manager.get_workspace(nb_id)
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail=f"Notebook '{nb_id}' not found.") from exc
                kwargs: Dict[str, Any] = {"pdf_path": save_path, "title": clean_title}
                if override_llm is not None:
                    kwargs["llm_client"] = override_llm
                info = live_ws.engine.ingest_local_pdf(**kwargs)
            except Exception:
                _rollback_uploaded_pdf(save_path, created_new)
                raise
            _commit_upload_ref(save_path)
            _trigger_drive_sync()
            return info

        try:
            return job_manager.submit(
                kind="upload",
                stage=f"Đang phân tích & lập chỉ mục '{save_path.name}'...",
                fn=_run,
                notebook_id=ws.notebook_id,
                on_cancel=lambda: _rollback_uploaded_pdf(save_path, created_new),
            )
        except Exception:
            _rollback_uploaded_pdf(save_path, created_new)
            raise


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": job_manager.list_recent()}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


def _paper_exists(paper_id: str, ws: Optional[NotebookWorkspace] = None) -> bool:
    cg = ws.citation_graph if ws is not None else citation_graph
    eng = ws.engine if ws is not None else lightrag_engine
    if cg.has_ingested_paper(paper_id):
        return True
    with eng._lock:
        return any(c.paper_id == paper_id for c in eng.chunks_by_id.values())


@app.delete("/api/papers/{paper_id:path}")
def delete_paper(paper_id: str, request: Request):
    nb_id = _extract_notebook_id(request)
    try:
        validate_paper_id(paper_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with job_manager.track_sync_op(nb_id):
        ws = _resolve_notebook(request, explicit_id=nb_id)
        if not _paper_exists(paper_id, ws=ws):
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        removed_chunks = ws.engine.delete_paper(paper_id)
    _trigger_drive_sync()
    return {"paper_id": paper_id, "removed_chunks": removed_chunks}


@app.post("/api/sync/push")
def sync_push():
    if drive_sync is None:
        raise HTTPException(status_code=400, detail="DriveSync is not enabled (set DRIVE_SYNC_DIR).")
    rep = drive_sync.flush()
    return {"ok": rep.ok, **asdict(rep)}


@app.post("/api/sync/pull")
def sync_pull():
    if drive_sync is None:
        raise HTTPException(status_code=400, detail="DriveSync is not enabled (set DRIVE_SYNC_DIR).")
    reload_errors: List[str] = []
    rep = drive_sync.pull()
    if rep.ok or rep.copied > 0:
        for name, target, method in (
            ("citation_graph", citation_graph, "load"),
            ("lightrag_engine", lightrag_engine, "reload_storage"),
            ("notebook_manager", notebook_manager, "reload_all"),
        ):
            fn = getattr(target, method, None) if target is not None else None
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    logger.exception("Failed to reload %s after sync_pull", name)
                    reload_errors.append(f"reload {name}: {exc}")
    if reload_errors:
        rep.errors.extend(reload_errors)
    return {"ok": rep.ok, **asdict(rep)}


@app.post("/api/ask")
def ask_question(req: AskRequest, request: Request):
    ws = _resolve_notebook(request, explicit_id=req.notebook_id)
    question, lang, llm_client = _prepare_ask(req)
    mode = req.lightrag_mode or req.search_mode
    try:
        ask_kw: Dict[str, Any] = {
            "language": lang,
            "paper_id_filter": req.paper_id_filter,
            "mode": mode,
            "llm_client": llm_client,
        }
        if req.history:
            ask_kw["history"] = req.history
        resp = ws.engine.run(question, **ask_kw)
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Thiếu thư viện Graph-RAG ({exc}). Cài đặt: pip install lightrag-hku raganything numpy",
        ) from exc
    return {
        "question": resp.question,
        "sub_queries": resp.sub_queries,
        "answer": resp.answer,
        "is_grounded": resp.is_grounded,
        "related_papers_from_graph": resp.related_papers_from_graph,
        "citations": [passage_to_dict(p) for p in resp.citations],
    }


@app.post("/api/ask/stream")
def ask_question_stream(req: AskRequest, request: Request):
    ws = _resolve_notebook(request, explicit_id=req.notebook_id)
    question, lang, llm_client = _prepare_ask(req)
    mode = req.lightrag_mode or req.search_mode
    stream_kw: Dict[str, Any] = {
        "language": lang,
        "paper_id_filter": req.paper_id_filter,
        "mode": mode,
        "llm_client": llm_client,
    }
    if req.history:
        stream_kw["history"] = req.history
    stream_iter = ws.engine.run_stream(question, **stream_kw)

    def event_lines():
        try:
            for event in stream_iter:
                if event.get("type") == "done":
                    t = event.get("timings", {})
                    print(f"[MiniNotebook] retrieval={t.get('retrieval_ms')}ms ttft={t.get('ttft_ms')}ms llm={t.get('llm_ms')}ms total={t.get('total_ms')}ms")
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "message": f"{type(exc).__name__}: {exc}"}) + "\n"

    return StreamingResponse(event_lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
