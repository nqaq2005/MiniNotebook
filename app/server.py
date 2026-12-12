from collections import defaultdict
import contextlib
from contextlib import asynccontextmanager
from dataclasses import asdict
import hashlib
import hmac
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent.nodes import LLMClient
from src.agent.workflow import LiteratureReviewAgent, passage_to_dict
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HybridVectorStore
from src.ingestion.pipeline import IngestionPipeline, sanitize_local_paper_id, validate_paper_id
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.hybrid_retriever import HybridGraphRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync

drive_sync: Optional[DriveSync] = DriveSync.from_settings()
if drive_sync is not None:
    pull_rep = drive_sync.pull()
    if not pull_rep.ok:
        print(f"[MiniNotebook] DriveSync pull warnings: {pull_rep.errors}")

_raw_engine = (settings.rag_engine or "hybrid").strip().lower()
active_engine: str = _raw_engine if _raw_engine in ("hybrid", "lightrag") else "hybrid"

citation_graph = CitationGraphStore()
shared_reranker = CrossEncoderReranker()

if active_engine == "lightrag":
    lightrag_engine: Optional[LightRAGEngine] = LightRAGEngine(reranker=shared_reranker, citation_graph=citation_graph)
    vector_store: Optional[HybridVectorStore] = None
    pipeline: Optional[IngestionPipeline] = None
else:
    vector_store = HybridVectorStore()
    pipeline = IngestionPipeline(vector_store=vector_store, citation_graph=citation_graph)
    lightrag_engine = None

if drive_sync is not None:
    drive_sync.register_lock("citation_graph", citation_graph._lock)
    if vector_store is not None:
        drive_sync.register_lock("vector_db", vector_store._lock)
    if lightrag_engine is not None:
        drive_sync.register_lock("lightrag_storage", lightrag_engine._lock)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if lightrag_engine is not None:
        lightrag_engine.close()
    if drive_sync is not None:
        drive_sync.flush()


logger = logging.getLogger(__name__)
_auth_enabled = bool((getattr(settings, "api_auth_token", "") or "").strip())
app = FastAPI(
    title="MiniNotebook API",
    description="NotebookLM-Style AI Research Assistant & Markdown Workspace",
    version="0.3.0",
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

_retrievers: Dict[str, HybridGraphRetriever] = {}
_shared_llm_client: Optional[LLMClient] = None
HTML_PATH = Path(__file__).resolve().parent / "index.html"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _use_lightrag() -> bool:
    return active_engine == "lightrag" and lightrag_engine is not None


def _active_store():
    return lightrag_engine if _use_lightrag() else vector_store


def _active_ingestor():
    ing = lightrag_engine if _use_lightrag() else pipeline
    if ing is None:
        raise HTTPException(status_code=500, detail="No ingestion engine is initialized.")
    return ing


def get_retriever(search_mode: str) -> HybridGraphRetriever:
    if vector_store is None:
        raise RuntimeError("HybridVectorStore is not initialized in lightrag mode.")
    mode = search_mode if search_mode in ("hybrid", "dense", "sparse") else "hybrid"
    if mode not in _retrievers:
        _retrievers[mode] = HybridGraphRetriever(vector_store=vector_store, citation_graph=citation_graph, reranker=shared_reranker, search_mode=mode)
    return _retrievers[mode]


def _get_chunks_snapshot():
    store = _active_store()
    if store is None:
        return []
    with store._lock:
        return list(store.chunks_by_id.values())


def _get_embedder_name() -> str:
    store = _active_store()
    return type(store.embedder).__name__ if store is not None else "None"


def _get_active_embedding_model() -> str:
    store = _active_store()
    return getattr(store.embedder, "model_name", settings.embedding_model) if store is not None else settings.embedding_model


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


def _build_agent(req: AskRequest) -> LiteratureReviewAgent:
    return LiteratureReviewAgent(retriever=get_retriever(req.search_mode), llm_client=_build_llm_client(req))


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
        stats = _active_ingestor().ingest_topic(query=query, max_papers=max(1, min(req.max_papers, 10)))
        _trigger_drive_sync()
        return stats
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi tải hoặc lập chỉ mục từ ArXiv: {str(e)}") from e


@app.post("/api/upload")
def upload_pdf(file: UploadFile = File(...), title: Optional[str] = Form(None)):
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
    clean_title = title.strip() if title and title.strip() else None
    try:
        info = _active_ingestor().ingest_local_pdf(pdf_path=save_path, title=clean_title)
    except Exception as exc:
        # Roll back disk file if ingest fails so an existing valid PDF is never overwritten
        try:
            if backup_bytes is not None:
                save_path.write_bytes(backup_bytes)
            elif save_path.exists():
                save_path.unlink()
        except OSError:
            pass
        if isinstance(exc, HTTPException):
            raise
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=f"Failed to ingest PDF: {exc}") from exc
    _trigger_drive_sync()
    return info


def _paper_exists(paper_id: str) -> bool:
    with citation_graph._lock:
        if citation_graph.graph.has_node(paper_id) and citation_graph.graph.nodes[paper_id].get("ingested", False):
            return True
    store = _active_store()
    if store is None:
        return False
    if hasattr(store, "has_paper"):
        return bool(store.has_paper(paper_id))
    with store._lock:
        return any(c.paper_id == paper_id for c in store.chunks_by_id.values())


@app.delete("/api/papers/{paper_id:path}")
def delete_paper(paper_id: str):
    try:
        validate_paper_id(paper_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not _paper_exists(paper_id):
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
    removed_chunks = _active_ingestor().delete_paper(paper_id)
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

    @contextlib.contextmanager
    def _vector_store_paused():
        vector_store.close()
        try:
            yield
        finally:
            try:
                vector_store.reopen()
            except Exception as exc:
                logger.exception("Failed to reopen vector_store after sync_pull")
                reload_errors.append(f"reopen vector_store: {exc}")

    hooks = {"vector_db": _vector_store_paused()} if vector_store is not None else None
    rep = drive_sync.pull(hooks=hooks)
    if rep.ok:
        for name, target, method in (
            ("citation_graph", citation_graph, "load"),
            ("lightrag_engine", lightrag_engine, "_load_sidecar"),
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
    if _use_lightrag():
        resp = lightrag_engine.run(question, language=lang, paper_id_filter=req.paper_id_filter, mode=req.lightrag_mode or req.search_mode, llm_client=llm_client)
    else:
        resp = LiteratureReviewAgent(retriever=get_retriever(req.search_mode), llm_client=llm_client).run(question, language=lang, paper_id_filter=req.paper_id_filter)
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
    if _use_lightrag():
        stream_iter = lightrag_engine.run_stream(question, language=lang, paper_id_filter=req.paper_id_filter, mode=req.lightrag_mode or req.search_mode, llm_client=llm_client)
    else:
        stream_iter = LiteratureReviewAgent(retriever=get_retriever(req.search_mode), llm_client=llm_client).run_stream(question, language=lang, paper_id_filter=req.paper_id_filter)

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
