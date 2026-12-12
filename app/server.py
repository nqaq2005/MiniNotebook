from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
import hashlib
import hmac
import json
import logging
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent.nodes import LLMClient
from src.agent.workflow import passage_to_dict
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.ingestion.pipeline import sanitize_local_paper_id, validate_paper_id
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync

drive_sync: Optional[DriveSync] = DriveSync.from_settings()
if drive_sync is not None:
    pull_rep = drive_sync.pull()
    if not pull_rep.ok:
        print(f"[MiniNotebook] DriveSync pull warnings: {pull_rep.errors}")

active_engine: str = "lightrag"
citation_graph = CitationGraphStore()
shared_reranker = CrossEncoderReranker()
lightrag_engine = LightRAGEngine(reranker=shared_reranker, citation_graph=citation_graph)

if drive_sync is not None:
    drive_sync.register_lock("citation_graph", citation_graph._lock)
    drive_sync.register_lock("lightrag_storage", lightrag_engine._storage_io_lock)


class _BackgroundJobManager:
    """Thread-safe in-memory job runner for long-running ingest/upload tasks (avoids proxy timeouts like Cloudflare HTTP 524)."""

    MAX_HISTORY = 200

    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mininotebook-job")

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self.MAX_HISTORY:
            return
        finished = sorted(
            (jid for jid, j in self._jobs.items() if j["status"] in ("completed", "failed")),
            key=lambda jid: self._jobs[jid]["updated_at"],
        )
        for jid in finished[: max(0, len(self._jobs) - self.MAX_HISTORY)]:
            self._jobs.pop(jid, None)

    def submit(self, kind: str, stage: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:16]
        now = time.time()
        record: Dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "stage": stage,
            "created_at": now,
            "updated_at": now,
            "result": None,
            "error": None,
            "status_code": None,
        }
        with self._lock:
            self._jobs[job_id] = record
            self._prune_locked()
            snapshot = dict(record)

        def _worker() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["updated_at"] = time.time()
            try:
                res = fn()
                with self._lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["stage"] = "completed"
                    self._jobs[job_id]["result"] = res
                    self._jobs[job_id]["updated_at"] = time.time()
            except HTTPException as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc.detail)
                    self._jobs[job_id]["status_code"] = exc.status_code
                    self._jobs[job_id]["updated_at"] = time.time()
            except ImportError as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = f"Thiếu thư viện Graph-RAG ({exc}). Cài đặt: pip install lightrag-hku raganything numpy"
                    self._jobs[job_id]["status_code"] = 503
                    self._jobs[job_id]["updated_at"] = time.time()
            except ValueError as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["status_code"] = 400
                    self._jobs[job_id]["updated_at"] = time.time()
            except Exception as exc:
                logger.exception("Background job %s (%s) failed", job_id, kind)
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["status_code"] = 500
                    self._jobs[job_id]["updated_at"] = time.time()

        self._executor.submit(_worker)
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

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)


job_manager = _BackgroundJobManager(max_workers=2)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    job_manager.shutdown()
    if lightrag_engine is not None:
        lightrag_engine.close()
    if drive_sync is not None:
        drive_sync.flush()


logger = logging.getLogger(__name__)
_auth_enabled = bool((getattr(settings, "api_auth_token", "") or "").strip())
app = FastAPI(
    title="MiniNotebook API",
    description="NotebookLM-Style AI Research Assistant & Multimodal Graph-RAG Workspace",
    version="0.5.0",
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
        if not provided or not hmac.compare_digest(provided, expected):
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


def _get_chunks_snapshot():
    with lightrag_engine._lock:
        return list(lightrag_engine.chunks_by_id.values())


def _get_embedder_name() -> str:
    return type(lightrag_engine.embedder).__name__


def _get_active_embedding_model() -> str:
    return getattr(lightrag_engine.embedder, "model_name", settings.embedding_model)


def _trigger_drive_sync() -> None:
    if drive_sync is not None:
        drive_sync.schedule_push()


def get_shared_llm_client() -> LLMClient:
    global _shared_llm_client
    if _shared_llm_client is None:
        _shared_llm_client = LLMClient()
    return _shared_llm_client


class IngestRequest(BaseModel):
    query: str
    max_papers: int = 2


class AskRequest(BaseModel):
    question: str
    search_mode: str = "hybrid"
    lightrag_mode: Optional[str] = None
    paper_id_filter: Optional[str] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_base_url: Optional[str] = None
    api_key: Optional[str] = None
    reasoning_effort: Optional[str] = None
    language: Optional[str] = "vi"


def _truncate_title(title: str, max_len: int = 38) -> str:
    cleaned = " ".join(title.split())
    return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 1].rstrip() + "…"


def _build_papers_list() -> List[dict]:
    chunks_by_paper = defaultdict(list)
    for c in _get_chunks_snapshot():
        chunks_by_paper[c.paper_id].append(c)
    with citation_graph._lock:
        nodes = [(nid, dict(attr), citation_graph.graph.out_degree(nid)) for nid, attr in citation_graph.graph.nodes(data=True)]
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


def _save_uploaded_pdf(file: UploadFile) -> tuple[Path, Optional[bytes]]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File size exceeds the maximum limit of 50MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format (missing %PDF- header).")

    settings.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
    base_stem = sanitize_local_paper_id(Path(file.filename).stem)
    save_path = settings.raw_pdf_dir / f"{base_stem}.pdf"
    if save_path.exists() and save_path.read_bytes() != content:
        short_hash = hashlib.sha256(content).hexdigest()[:6]
        save_path = settings.raw_pdf_dir / f"{base_stem}_{short_hash}.pdf"
    backup_bytes = save_path.read_bytes() if save_path.exists() else None
    save_path.write_bytes(content)
    return save_path, backup_bytes


def _rollback_uploaded_pdf(save_path: Path, backup_bytes: Optional[bytes]) -> None:
    try:
        if backup_bytes is not None:
            save_path.write_bytes(backup_bytes)
        elif save_path.exists():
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


@app.get("/api/stats")
def get_stats():
    g_stats = citation_graph.get_stats()
    papers = _build_papers_list()
    return {
        "metrics": {
            "ingested_papers": len(papers),
            "indexed_chunks": len(_get_chunks_snapshot()),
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
def ingest_papers(req: IngestRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Truy vấn tìm kiếm không được để trống.")
    try:
        stats = lightrag_engine.ingest_topic(query=query, max_papers=max(1, min(req.max_papers, 10)))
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
def ingest_papers_async(req: IngestRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Truy vấn tìm kiếm không được để trống.")
    max_papers = max(1, min(req.max_papers, 10))

    def _run() -> Dict[str, Any]:
        stats = lightrag_engine.ingest_topic(query=query, max_papers=max_papers)
        _trigger_drive_sync()
        return stats

    return job_manager.submit(kind="ingest", stage=f"Đang tải & lập chỉ mục '{query}'...", fn=_run)


@app.post("/api/upload")
def upload_pdf(file: UploadFile = File(...), title: Optional[str] = Form(None)):
    save_path, backup_bytes = _save_uploaded_pdf(file)
    clean_title = title.strip() if title and title.strip() else None
    try:
        info = lightrag_engine.ingest_local_pdf(pdf_path=save_path, title=clean_title)
    except Exception as exc:
        _rollback_uploaded_pdf(save_path, backup_bytes)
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
    _trigger_drive_sync()
    return info


@app.post("/api/upload/async", status_code=202)
def upload_pdf_async(file: UploadFile = File(...), title: Optional[str] = Form(None)):
    save_path, backup_bytes = _save_uploaded_pdf(file)
    clean_title = title.strip() if title and title.strip() else None

    def _run() -> Dict[str, Any]:
        try:
            info = lightrag_engine.ingest_local_pdf(pdf_path=save_path, title=clean_title)
        except Exception:
            _rollback_uploaded_pdf(save_path, backup_bytes)
            raise
        _trigger_drive_sync()
        return info

    return job_manager.submit(kind="upload", stage=f"Đang phân tích & lập chỉ mục '{save_path.name}'...", fn=_run)


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": job_manager.list_recent()}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


def _paper_exists(paper_id: str) -> bool:
    with citation_graph._lock:
        if citation_graph.graph.has_node(paper_id) and citation_graph.graph.nodes[paper_id].get("ingested", False):
            return True
    with lightrag_engine._lock:
        return any(c.paper_id == paper_id for c in lightrag_engine.chunks_by_id.values())


@app.delete("/api/papers/{paper_id:path}")
def delete_paper(paper_id: str):
    try:
        validate_paper_id(paper_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not _paper_exists(paper_id):
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
    removed_chunks = lightrag_engine.delete_paper(paper_id)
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
    if rep.ok:
        for name, target, method in (
            ("citation_graph", citation_graph, "load"),
            ("lightrag_engine", lightrag_engine, "reload_storage"),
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
def ask_question(req: AskRequest):
    question, lang, llm_client = _prepare_ask(req)
    mode = req.lightrag_mode or req.search_mode
    try:
        resp = lightrag_engine.run(question, language=lang, paper_id_filter=req.paper_id_filter, mode=mode, llm_client=llm_client)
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
def ask_question_stream(req: AskRequest):
    question, lang, llm_client = _prepare_ask(req)
    mode = req.lightrag_mode or req.search_mode
    stream_iter = lightrag_engine.run_stream(question, language=lang, paper_id_filter=req.paper_id_filter, mode=mode, llm_client=llm_client)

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
