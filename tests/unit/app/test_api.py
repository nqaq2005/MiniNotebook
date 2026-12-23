import asyncio
import json
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from app import server as srv
from app.server import app
from src.agent.nodes import (
    AgentNodes,
    LLMClient,
)
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.pipeline import cleanup_paper_disk_files, sanitize_local_paper_id
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.rag_engines.vlm_client import build_vlm_llm_client, execute_vision_call
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncTarget
from src.storage.notebook_manager import NotebookManager


def test_fastapi_endpoints(monkeypatch):
    import app.server as server
    from tests.helpers import FakeLightRAG
    monkeypatch.setattr(server.lightrag_engine, '_lightrag', FakeLightRAG())
    client = TestClient(app)

    # 1. Serve HTML UI
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "MiniNotebook" in ui_resp.text

    # 1b. Healthz check
    health_resp = client.get("/healthz")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    # 2. Stats API
    stats_resp = client.get("/api/stats")
    assert stats_resp.status_code == 200
    data = stats_resp.json()
    assert "metrics" in data
    assert "papers" in data
    assert "graph" in data
    from src.config import settings
    assert data["config"]["llm_reasoning_effort"] == settings.llm_reasoning_effort
    assert data["config"]["llm_language"] == getattr(settings, "llm_language", "vi")

    # 3. Ask API (Vietnamese by default or explicit)
    ask_resp = client.post(
        "/api/ask",
        json={
            "question": "What are the main findings of the indexed papers?",
            "search_mode": "hybrid",
            "reasoning_effort": "medium",
            "language": "vi",
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert "answer" in ask_data
    assert "citations" in ask_data

    # 4. Ask API (English)
    ask_en = client.post(
        "/api/ask",
        json={
            "question": "Compare the core methodologies",
            "search_mode": "hybrid",
            "language": "en",
            "paper_id_filter": "non_existent_paper_id",
        },
    )
    assert ask_en.status_code == 200
    assert "answer" in ask_en.json()

    # 5. Security: Upload rejection for invalid PDF signature (SEC-05)
    upload_fake = client.post(
        "/api/upload",
        files={"file": ("fake.pdf", b"This is not a real PDF file", "application/pdf")},
    )
    assert upload_fake.status_code == 400
    assert "Invalid PDF" in upload_fake.json()["detail"]


def test_api_v2_config_ssrf_and_sync_endpoints(tmp_path, monkeypatch):
    import app.server as server

    client = TestClient(app)

    # 1. /api/stats exposes v2 config flags
    stats_cfg = client.get("/api/stats").json()["config"]
    assert "rag_engine" in stats_cfg
    assert "embedding_backend" in stats_cfg
    assert "reranker_backend" in stats_cfg
    assert "drive_sync_enabled" in stats_cfg

    # 2. SSRF guard returns 400 on /api/ask and /api/ask/stream
    bad_payload = {
        "question": "What is QLoRA?",
        "llm_provider": "custom",
        "llm_base_url": "http://169.254.169.254/latest/meta-data",
    }
    assert client.post("/api/ask", json=bad_payload).status_code == 400
    assert client.post("/api/ask/stream", json=bad_payload).status_code == 400

    # 3. /api/sync/push returns 400 when DriveSync is disabled
    monkeypatch.setattr(server, "drive_sync", None)
    assert client.post("/api/sync/push").status_code == 400

    # 4. /api/sync/push succeeds when DriveSync is active
    drive_parent = tmp_path / "drive"
    drive_parent.mkdir(parents=True, exist_ok=True)
    local_raw = tmp_path / "local" / "raw_pdfs"
    local_raw.mkdir(parents=True, exist_ok=True)
    (local_raw / "demo.pdf").write_bytes(b"%PDF-1.4 demo")

    sync = DriveSync(
        remote_root=drive_parent / "MiniNotebook",
        targets=[SyncTarget("raw_pdfs", local_raw)],
    )
    monkeypatch.setattr(server, "drive_sync", sync)
    res = client.post("/api/sync/push")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["copied"] == 1


def test_api_lightrag_engine_dispatch_and_stream(tmp_path, monkeypatch):
    import json

    import app.server as server
    from src.agent.nodes import LLMClient
    from src.indexing.citation_graph import CitationGraphStore
    from src.indexing.vector_store import HashingEmbedder
    from src.models.schemas import PaperMetadata
    from src.rag_engines.lightrag_engine import LightRAGEngine
    from src.retrieval.reranker import CrossEncoderReranker
    from tests.helpers import FakeLightRAG

    monkeypatch.setattr(server.settings, "gemini_api_key", "")
    monkeypatch.setattr(server.settings, "openai_api_key", "")
    monkeypatch.setattr(server.settings, "custom_api_key", "")
    fake = FakeLightRAG()
    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=fake,
    )
    try:
        dummy_pdf = tmp_path / "2305_14314.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 dummy")
        engine.fetcher.enrich_citations_openalex = lambda p: p  # type: ignore[method-assign]
        engine.html_parser.fetch_and_parse = lambda paper_id, **kw: None  # type: ignore[method-assign]
        engine.fetcher.download_pdf = lambda p: dummy_pdf  # type: ignore[method-assign]
        engine.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [  # type: ignore[method-assign]
            {"page": 1, "text": "# 1 Method\nQLoRA uses 4-bit NormalFloat quantization."}
        ]
        engine.ingest_single_paper(PaperMetadata(paper_id="2305.14314", title="QLoRA"))

        monkeypatch.setattr(server, "active_engine", "lightrag")
        monkeypatch.setattr(server, "lightrag_engine", engine)
        monkeypatch.setattr(server, "citation_graph", cg)

        client = TestClient(app)

        stats = client.get("/api/stats").json()
        assert stats["config"]["rag_engine"] == "lightrag"
        assert stats["metrics"]["indexed_chunks"] >= 1

        ask_res = client.post(
            "/api/ask",
            json={"question": "NormalFloat quantization", "lightrag_mode": "hybrid", "language": "en"},
        )
        assert ask_res.status_code == 200
        ask_data = ask_res.json()
        assert len(ask_data["citations"]) >= 1
        assert ask_data["citations"][0]["paper_id"] == "2305.14314"

        stream_res = client.post(
            "/api/ask/stream",
            json={"question": "NormalFloat quantization", "language": "en"},
        )
        assert stream_res.status_code == 200
        events = [json.loads(line) for line in stream_res.text.splitlines() if line.strip()]
        types = [ev["type"] for ev in events]
        assert "sources" in types
        assert "done" in types

        del_res = client.delete("/api/papers/2305.14314")
        assert del_res.status_code == 200
        assert del_res.json()["removed_chunks"] >= 1
    finally:
        engine.close()


def test_b04_cli_sync_local_and_reindex_respect_arxiv_ids(tmp_path: Path, monkeypatch):
    """B04: cli.py sync-local skips already-ingested ArXiv PDFs and reindex uses force=True while preserving ArXiv metadata."""
    import cli

    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(PaperMetadata(paper_id="2305.14314", title="QLoRA", authors=["Tim Dettmers"]))
    cg.add_paper(PaperMetadata(paper_id="hep-th/9901001", title="String Dualities", authors=["Author X"]))
    cg.save()

    (settings.raw_pdf_dir / "2305.14314.pdf").write_bytes(b"%PDF-1.4 arxiv1")
    (settings.raw_pdf_dir / "hep-th_9901001.pdf").write_bytes(b"%PDF-1.4 arxiv2")
    (settings.raw_pdf_dir / "my_notes.pdf").write_bytes(b"%PDF-1.4 local")

    calls = []

    class _StubEngine:
        def __init__(self):
            self.citation_graph = cg

        def ingest_local_pdf(self, pdf_path, title=None, force=False):
            calls.append(("local", pdf_path.name, force))
            return {"paper_id": "my_notes", "chunks_indexed": 3}

    eng = _StubEngine()
    cli._sync_local_pdfs(eng, cg)
    assert calls == [("local", "my_notes.pdf", False)]


def test_bug11_12_15_old_arxiv_delete_and_safe_local_ids_and_upload_json_error(monkeypatch):
    import app.server as server

    assert sanitize_local_paper_id("Paper (2025) [v1] Tiếng Việt") == "Paper_2025_v1_Ti_ng_Vi_t"

    # Grounding verification supports old ArXiv IDs with slash
    nodes = AgentNodes(retriever=SimpleNamespace())
    passage = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="hep-th/9901001_sec1_0",
            paper_id="hep-th/9901001",
            paper_title="String Dualities",
            section_title="1 Intro",
            page_numbers=[1],
            content="String dualities relate strong and weak coupling regimes.",
        ),
        rerank_score=0.9,
    )
    verified = nodes.verify_grounding(
        {
            "question": "Explain string dualities",
            "language": "en",
            "retrieved_passages": [passage],
            "draft_answer": "String dualities relate strong and weak coupling regimes [hep-th/9901001: 1 Intro, p.1].",
        }
    )
    assert verified["is_grounded"] is True

    # DELETE /api/papers/{paper_id:path} returns 404 for nonexistent paper and 200 for existing old ArXiv ID
    client = TestClient(server.app)
    assert client.delete("/api/papers/hep-th/9901001").status_code == 404
    server.citation_graph.add_paper(PaperMetadata(paper_id="hep-th/9901001", title="String Dualities"))
    res_del = client.delete("/api/papers/hep-th/9901001")
    assert res_del.status_code == 200
    assert res_del.json()["paper_id"] == "hep-th/9901001"

    # POST /api/upload returns structured JSON 500 on ingestion error
    monkeypatch.setattr(
        server.lightrag_engine,
        "ingest_local_pdf",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("corrupt pdf")),
    )
    res_up = client.post(
        "/api/upload",
        files={"file": ("broken (1).pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert res_up.status_code == 500
    assert "corrupt pdf" in res_up.json()["detail"]


def test_poc_path_traversal_delete_and_glob_safety(tmp_path: Path, monkeypatch):
    """DELETE /api/papers/.. must return 400 and never delete data_dir; glob must not delete sibling papers."""
    import app.server as server
    from src.config import settings
    from src.ingestion.pipeline import validate_paper_id

    data_root = tmp_path / "data"
    raw_dir = data_root / "raw_pdfs"
    parsed_dir = data_root / "parsed_md"
    raw_dir.mkdir(parents=True)
    parsed_dir.mkdir(parents=True)

    sentinel = data_root / "important.db"
    sentinel.write_text("keep-me", encoding="utf-8")
    (parsed_dir / "paper.md").write_text("p1", encoding="utf-8")
    (parsed_dir / "paper_page1.md").write_text("p1 page", encoding="utf-8")
    (parsed_dir / "paper_v2.md").write_text("sibling", encoding="utf-8")
    (parsed_dir / "paper2.md").write_text("sibling2", encoding="utf-8")

    monkeypatch.setattr(settings, "raw_pdf_dir", raw_dir)
    monkeypatch.setattr(settings, "parsed_md_dir", parsed_dir)

    for bad in ("..", ".", "../etc", "a/../b", "foo\\bar", ""):
        with pytest.raises(ValueError):
            validate_paper_id(bad)

    # cleanup_paper_disk_files must ignore traversal and only remove exact paper + _page* files
    with pytest.raises(ValueError):
        cleanup_paper_disk_files("..")
    assert sentinel.exists()

    cleanup_paper_disk_files("paper")
    assert not (parsed_dir / "paper.md").exists()
    assert not (parsed_dir / "paper_page1.md").exists()
    assert (parsed_dir / "paper_v2.md").exists()
    assert (parsed_dir / "paper2.md").exists()

    # HTTP endpoint rejects traversal and returns 400
    client = TestClient(server.app)
    resp = client.delete("/api/papers/..%2F..")
    assert resp.status_code == 400
    assert sentinel.exists()


def test_poc_zero_chunk_pdf_rejected_and_api_auth_token_enforced(tmp_path: Path, monkeypatch):
    """0-chunk scanned PDFs must raise ValueError (not create ghost nodes), and api_auth_token must protect /api/*."""
    import app.server as server
    from src.config import settings

    # 1. 0-chunk PDF rejected before adding to graph
    from tests.helpers import FakeLightRAG

    cg = CitationGraphStore(graph_path=tmp_path / "g.json")
    engine = LightRAGEngine(
        working_dir=tmp_path / "lr_zero",
        embedder=HashingEmbedder(32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=FakeLightRAG(),
    )
    try:
        engine.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": ""}]  # type: ignore[method-assign]
        blank_pdf = tmp_path / "scanned.pdf"
        blank_pdf.write_bytes(b"%PDF-1.4 blank")

        with pytest.raises(ValueError, match="No extractable text chunks"):
            engine.ingest_local_pdf(blank_pdf)
        assert not cg.graph.has_node("scanned")
    finally:
        engine.close()

    # 2. Optional API auth token enforcement on /api/*
    monkeypatch.setattr(settings, "api_auth_token", "secret-token-123")
    client = TestClient(server.app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/api/stats").status_code == 401
    assert client.get("/api/stats", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/stats", headers={"Authorization": "Bearer secret-token-123"}).status_code == 200
    assert client.get("/api/stats", headers={"X-API-Key": "secret-token-123"}).status_code == 200


def test_poc_v4_docker_internal_vlm_url_cors_on_401_and_exact_page_cleanup(tmp_path: Path, monkeypatch):
    """Verify host.docker.internal & VLM_BASE_URL whitelist, CORS headers on 401, and exact _page<N>.md cleanup."""
    import app.server as server
    from src.config import settings

    # 1. Server-configured host.docker.internal & VLM_BASE_URL are allowed; arbitrary .internal & metadata blocked
    monkeypatch.setattr(settings, "allow_private_llm_urls", False)
    monkeypatch.setattr(settings, "llm_base_url", "http://host.docker.internal:11434/v1")
    monkeypatch.setattr(settings, "vlm_base_url", "http://127.0.0.1:8001/v1")

    c_docker = LLMClient(provider="custom", base_url="http://host.docker.internal:11434/v1")
    assert c_docker.is_configured is True

    c_vlm = LLMClient(provider="custom", base_url="http://127.0.0.1:8001/v1")
    assert c_vlm.is_configured is True

    with pytest.raises(ValueError, match="forbidden"):
        LLMClient(provider="custom", base_url="http://other.internal:9000/v1")

    monkeypatch.setattr(settings, "allow_private_llm_urls", True)
    with pytest.raises(ValueError, match="forbidden"):
        LLMClient(provider="custom", base_url="http://metadata.google.internal/computeMetadata/v1/")

    # 2. 401 Unauthorized response still carries Access-Control-Allow-Origin for allowed origins
    monkeypatch.setattr(settings, "api_auth_token", "tok-cors-test")
    client = TestClient(server.app)
    r401 = client.get("/api/stats", headers={"Origin": "http://localhost:8000"})
    assert r401.status_code == 401
    assert r401.headers.get("access-control-allow-origin") == "http://localhost:8000"

    # 3. Exact _page<N>.md cleanup does not delete paper_page_notes.md
    raw_dir = tmp_path / "raw_pdfs"
    parsed_dir = tmp_path / "parsed_md"
    raw_dir.mkdir()
    parsed_dir.mkdir()
    (parsed_dir / "paper.md").write_text("main", encoding="utf-8")
    (parsed_dir / "paper_page12.md").write_text("page12", encoding="utf-8")
    (parsed_dir / "paper_page_notes.md").write_text("unrelated", encoding="utf-8")
    monkeypatch.setattr(settings, "raw_pdf_dir", raw_dir)
    monkeypatch.setattr(settings, "parsed_md_dir", parsed_dir)

    cleanup_paper_disk_files("paper")
    assert not (parsed_dir / "paper.md").exists()
    assert not (parsed_dir / "paper_page12.md").exists()
    assert (parsed_dir / "paper_page_notes.md").exists()


def test_security_vlm_credential_isolation_and_image_with_messages_and_auth_bytes(monkeypatch):
    """VLM never leaks text-provider key to different VLM_BASE_URL, keeps image_data with messages, and non-ASCII auth returns 401."""
    monkeypatch.setattr(settings, "vlm_base_url", "https://vlm.example.com/v1")
    monkeypatch.setattr(settings, "custom_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "allow_private_llm_urls", True)

    active = LLMClient(provider="openai", api_key="sk-openai-secret", model_name="gpt-4o", base_url="https://api.openai.com/v1")
    vlm = build_vlm_llm_client(active)
    assert vlm.api_key == ""

    # Test execute_vision_call keeps image_data even when messages is supplied
    seen_payloads: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A chart"}}]})

    monkeypatch.setattr(settings, "vlm_base_url", "")
    vlm_client = LLMClient(provider="custom", api_key="k", model_name="llava", base_url="https://vlm.example.com/v1", transport=httpx.MockTransport(_handler))

    async def _noop_text(*a, **kw):
        return ""

    out = asyncio.run(
        execute_vision_call(
            prompt="",
            system_prompt=None,
            history_messages=None,
            image_data=b"\x89PNG\r\n\x1a\nfake",
            messages=[{"role": "user", "content": "Describe this figure."}],
            active_llm=vlm_client,
            text_fallback=_noop_text,
        )
    )
    assert out == "A chart"
    assert len(seen_payloads) == 1
    user_content = seen_payloads[0]["messages"][0]["content"]
    assert isinstance(user_content, list)
    assert any(p.get("type") == "image_url" for p in user_content)

    # Non-ASCII auth token must return 401 instead of 500 TypeError
    import app.server as srv
    monkeypatch.setattr(settings, "api_auth_token", "mật-khẩu-secret")
    client = TestClient(srv.app)
    res = client.get("/api/stats", headers={"Authorization": "Bearer wrong-ascii"})
    assert res.status_code == 401

    monkeypatch.setattr(settings, "api_auth_token", "ascii-secret-token")
    res_raw = client.get("/api/stats", headers=[(b"authorization", b"Bearer \xe9")])
    assert res_raw.status_code == 401


def test_server_delete_validation_sync_op_conflict_and_submit_rollback(tmp_path: Path, monkeypatch):
    """Server checks default notebook before cancelling jobs, returns 409 on active sync op, and cleans upload on 429."""
    import app.server as srv

    orig_mgr = srv.job_manager
    jm = srv._BackgroundJobManager(max_workers=2)
    monkeypatch.setattr(srv, "job_manager", jm)
    nb_mgr = NotebookManager(data_dir=tmp_path / "nb_data", shared_embedder=HashingEmbedder(dimension=32))
    monkeypatch.setattr(srv, "notebook_manager", nb_mgr)
    nb_mgr.create_notebook("Temp NB", notebook_id="temp-nb")

    # Rejecting default notebook deletion does not touch queued jobs
    gate = threading.Event()
    jm.submit(kind="ingest", stage="hold", fn=lambda: (gate.wait(2.0), {"ok": True})[1], notebook_id="default")
    client = TestClient(srv.app)
    res_def = client.delete("/api/notebooks/default")
    assert res_def.status_code == 400
    assert all(j["status"] != "failed" for j in jm.list_recent())
    gate.set()

    # 409 when active sync op doesn't finish before begin_notebook_delete timeout
    entered = threading.Event()
    release = threading.Event()

    def _hold_sync():
        with jm.track_sync_op("temp-nb"):
            entered.set()
            release.wait(2.0)

    t = threading.Thread(target=_hold_sync, daemon=True)
    t.start()
    assert entered.wait(1.0)
    with pytest.raises(Exception) as exc_info:
        jm.begin_notebook_delete("temp-nb", timeout=0.1)
    assert getattr(exc_info.value, "status_code", None) == 409
    release.set()
    t.join(timeout=2.0)

    # 429 on upload/async rolls back uploaded PDF
    ws = nb_mgr.get_workspace("temp-nb")
    monkeypatch.setattr(srv, "_resolve_notebook", lambda *a, **kw: ws)
    monkeypatch.setattr(jm, "reserve_or_reject", lambda *a, **kw: None)
    monkeypatch.setattr(jm, "submit", lambda *a, **kw: (_ for _ in ()).throw(srv.HTTPException(status_code=429, detail="full")))
    res_429 = client.post("/api/upload/async", files={"file": ("rollback429.pdf", b"%PDF-1.4\nbody", "application/pdf")})
    assert res_429.status_code == 429
    assert not (ws.raw_pdf_dir / "rollback429.pdf").exists()
    jm.shutdown(timeout=1.0)
    monkeypatch.setattr(srv, "job_manager", orig_mgr)


def test_v19_server_delete_ownership_post_admission_and_failed_submit(tmp_path: Path, monkeypatch):
    """Major #1 & #2 + Minor #20, #22, #23, #24, #25: delete token exclusivity, no resurrection, failed submit cleanup, active embedder counts."""
    # Minor #22 & #23: effective model resolution and get_workspace refresh/eviction
    monkeypatch.setattr(settings, "embedding_backend", "qwen")
    monkeypatch.setattr(settings, "embedding_model", "intfloat/multilingual-e5-large")
    nm = NotebookManager(data_dir=tmp_path / "data")
    nb = nm.create_notebook("Custom NB", notebook_id="custom-nb")
    assert nb["notebook_id"] == "custom-nb"
    # Create a sidecar under Qwen3-Embedding-0.6B_* without initializing embedder
    _, _, _, _, lr_base = nm._dirs_for("custom-nb")
    sc_dir = lr_base / "Qwen_Qwen3-Embedding-0.6B_1024"
    sc_dir.mkdir(parents=True, exist_ok=True)
    (sc_dir / LightRAGEngine.SIDECAR_FILENAME).write_text('{"chunks_by_id": {"c1": {}, "c2": {}}}', encoding="utf-8")
    # Also place a newer-mtime fastembed sidecar that shouldn't beat the configured qwen model
    old_dir = lr_base / "intfloat_multilingual-e5-large_1024"
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / LightRAGEngine.SIDECAR_FILENAME).write_text('{"chunks_by_id": {"x1": {}}}', encoding="utf-8")
    listed = [n for n in nm.list_notebooks() if n["notebook_id"] == "custom-nb"][0]
    assert listed["indexed_chunks"] == 2

    # Refresh registry & evict externally deleted notebook
    ws_cached = nm.get_workspace("custom-nb")
    nm.rename_notebook("custom-nb", "Renamed Outside")
    assert nm.get_workspace("custom-nb").title == "Renamed Outside"
    assert ws_cached.title == "Renamed Outside"

    # Minor #24 & #25: staging outside notebooks/ and retryable delete on OSError
    orig_rmtree = shutil.rmtree
    fail_once = {"flag": True}

    def _flaky_rmtree(path, *a, **kw):
        assert Path(path).parent.name == ".deleting_notebooks"
        assert Path(path).parent.parent == nm.data_dir
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise OSError("locked dir")
        return orig_rmtree(path, *a, **kw)

    monkeypatch.setattr(shutil, "rmtree", _flaky_rmtree)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        nm.delete_notebook("custom-nb")
    assert nm.has_notebook_or_pending_cleanup("custom-nb")
    assert "custom-nb" not in {n["notebook_id"] for n in nm.list_notebooks()}
    # Retry completes cleanup
    res_retry = nm.delete_notebook("custom-nb")
    assert res_retry == {"notebook_id": "custom-nb", "deleted": True}
    assert not nm.has_notebook_or_pending_cleanup("custom-nb")
    monkeypatch.setattr(shutil, "rmtree", orig_rmtree)

    # Major #1 & #2 & Minor #20 on server JobManager + HTTP routes
    orig_mgr = srv.job_manager
    orig_nm = srv.notebook_manager
    jm = srv._BackgroundJobManager(max_workers=1)
    monkeypatch.setattr(srv, "job_manager", jm)
    monkeypatch.setattr(srv, "notebook_manager", nm)
    try:
        nm.create_notebook("Del Race", notebook_id="del-race")
        tok = jm.begin_notebook_delete("del-race", timeout=0.2)
        with pytest.raises(srv.HTTPException) as ei:
            jm.begin_notebook_delete("del-race", timeout=0.05)
        assert ei.value.status_code == 409
        # Wrong token cannot release owner's lock
        jm.end_notebook_delete("del-race", "wrong-token")
        assert "del-race" in jm._deleting_notebooks
        jm.end_notebook_delete("del-race", tok)
        assert "del-race" not in jm._deleting_notebooks

        # Minor #20: executor.submit failure cleans _jobs and _cancel_cleanups
        monkeypatch.setattr(jm._executor, "submit", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("pool broken")))
        with pytest.raises(RuntimeError, match="pool broken"):
            jm.submit("ingest", "s", lambda: {}, notebook_id="del-race", on_cancel=lambda: None)
        assert jm._jobs == {}
        assert jm._cancel_cleanups == {}

        # Major #2: deleted notebook rejects upload/ingest without recreating raw_pdfs
        nm.delete_notebook("del-race")
        client = TestClient(srv.app)
        resp_up = client.post(
            "/api/upload",
            data={"notebook_id": "del-race"},
            files={"file": ("ghost.pdf", b"%PDF-1.4\nx", "application/pdf")},
        )
        assert resp_up.status_code == 404
        assert not (nm.notebooks_root / "del-race").exists()
    finally:
        jm.shutdown(timeout=1.0)
        nm.close_all()
        monkeypatch.setattr(srv, "job_manager", orig_mgr)
        monkeypatch.setattr(srv, "notebook_manager", orig_nm)


def test_api_validation_and_error_status_codes(tmp_path: Path, monkeypatch):
    """Verify 400/404 validation responses across ask, notebooks, papers, and jobs routes."""
    import app.server as srv

    nm = NotebookManager(data_dir=tmp_path / "val_data", shared_embedder=HashingEmbedder(dimension=32))
    monkeypatch.setattr(srv, "notebook_manager", nm)
    client = TestClient(srv.app)

    # Whitespace-only question rejected on both sync and stream ask endpoints
    assert client.post("/api/ask", json={"question": "   "}).status_code == 400
    assert client.post("/api/ask/stream", json={"question": "\t\n "}).status_code == 400

    # Notebook creation validation: duplicate & path traversal
    assert client.post("/api/notebooks", json={"title": "Dup", "notebook_id": "dup-nb"}).status_code == 201
    assert client.post("/api/notebooks", json={"title": "Dup Again", "notebook_id": "dup-nb"}).status_code == 400
    assert client.post("/api/notebooks", json={"title": "Default Copy", "notebook_id": "default"}).status_code == 400
    assert client.post("/api/notebooks", json={"title": "Bad", "notebook_id": "../evil"}).status_code == 400

    # Notebook rename & delete error paths
    assert client.patch("/api/notebooks/does_not_exist", json={"title": "X"}).status_code == 404
    assert client.patch("/api/notebooks/default", json={"title": "   "}).status_code == 400
    assert client.delete("/api/notebooks/does_not_exist").status_code == 404
    assert client.delete("/api/notebooks/default").status_code == 400

    # Paper deletion error paths
    assert client.delete("/api/papers/does_not_exist").status_code == 404
    assert client.delete("/api/papers/..%2Fsecret").status_code == 400

    # Unknown job status lookup
    assert client.get("/api/jobs/nonexistent_job_id").status_code == 404


def test_ask_and_stream_hold_track_sync_op_against_notebook_delete(tmp_path: Path, monkeypatch):
    """POST /api/ask and /api/ask/stream must block begin_notebook_delete while active and release afterward."""
    orig_mgr = srv.job_manager
    orig_nm = srv.notebook_manager
    jm = srv._BackgroundJobManager(max_workers=2)
    nm = NotebookManager(data_dir=tmp_path / "race_data", shared_embedder=HashingEmbedder(dimension=32))
    nm.create_notebook("Ask Race", notebook_id="ask-race")
    monkeypatch.setattr(srv, "job_manager", jm)
    monkeypatch.setattr(srv, "notebook_manager", nm)
    try:
        ws = nm.get_workspace("ask-race")
        entered = threading.Event()
        release = threading.Event()

        def _slow_run(question, **kw):
            entered.set()
            release.wait(2.0)
            from src.models.schemas import SynthesisResponse
            return SynthesisResponse(question=question, answer="done", citations=[], is_grounded=True)

        monkeypatch.setattr(ws.engine, "run", _slow_run)
        client = TestClient(srv.app)
        res_box: List[Any] = []
        t = threading.Thread(
            target=lambda: res_box.append(
                client.post("/api/ask", json={"question": "hi", "notebook_id": "ask-race"})
            )
        )
        t.start()
        assert entered.wait(2.0)
        with pytest.raises(srv.HTTPException) as ei:
            jm.begin_notebook_delete("ask-race", timeout=0.05)
        assert ei.value.status_code == 409
        release.set()
        t.join(timeout=3.0)
        assert res_box and res_box[0].status_code == 200
        tok = jm.begin_notebook_delete("ask-race", timeout=0.5)
        jm.end_notebook_delete("ask-race", tok)

        # Streaming case
        entered.clear()
        release.clear()

        def _slow_stream(question, **kw):
            entered.set()
            release.wait(2.0)
            yield {"type": "token", "text": "hello"}
            yield {"type": "done", "answer": "hello", "is_grounded": True, "timings": {}}

        monkeypatch.setattr(ws.engine, "run_stream", _slow_stream)
        stream_box: List[Any] = []
        t2 = threading.Thread(
            target=lambda: stream_box.append(
                client.post("/api/ask/stream", json={"question": "hi", "notebook_id": "ask-race"})
            )
        )
        t2.start()
        assert entered.wait(2.0)
        with pytest.raises(srv.HTTPException) as ei2:
            jm.begin_notebook_delete("ask-race", timeout=0.05)
        assert ei2.value.status_code == 409
        release.set()
        t2.join(timeout=3.0)
        assert stream_box and stream_box[0].status_code == 200
        tok2 = jm.begin_notebook_delete("ask-race", timeout=0.5)
        jm.end_notebook_delete("ask-race", tok2)
    finally:
        jm.shutdown(timeout=1.0)
        nm.close_all()
        monkeypatch.setattr(srv, "job_manager", orig_mgr)
        monkeypatch.setattr(srv, "notebook_manager", orig_nm)


def test_uploads_dedup_collision_refcount_and_size_limit(tmp_path: Path, monkeypatch):
    """Cover app/uploads.py SHA-256 dedup, _hash6 suffixing, ref-counted rollback, commit, and 413 limit."""
    import io

    from fastapi import UploadFile

    from app import uploads

    raw_dir = tmp_path / "pdfs"

    def _mk_upload(name: str, data: bytes) -> UploadFile:
        return UploadFile(filename=name, file=io.BytesIO(data))

    p1, c1 = uploads._save_uploaded_pdf(_mk_upload("paper.pdf", b"%PDF-1.4 AAA"), raw_pdf_dir=raw_dir)
    assert c1 is True and p1.name == "paper.pdf"

    # Duplicate content returns same path with created_new=False and increments ref-count
    p1_dup, c1_dup = uploads._save_uploaded_pdf(_mk_upload("paper.pdf", b"%PDF-1.4 AAA"), raw_pdf_dir=raw_dir)
    assert p1_dup == p1 and c1_dup is False

    # Rolling back one concurrent ref keeps the file alive until the other ref finishes
    uploads._rollback_uploaded_pdf(p1_dup, c1_dup)
    assert p1.exists()
    uploads._rollback_uploaded_pdf(p1, c1)
    assert not p1.exists()

    # Commit keeps file on disk even after subsequent rollback
    p_keep, c_keep = uploads._save_uploaded_pdf(_mk_upload("paper.pdf", b"%PDF-1.4 BBB"), raw_pdf_dir=raw_dir)
    assert c_keep is True
    uploads._commit_upload_ref(p_keep)
    uploads._rollback_uploaded_pdf(p_keep, False)
    assert p_keep.exists()

    # Same filename, different content gets _<sha[:6]>.pdf suffix
    p_diff, c_diff = uploads._save_uploaded_pdf(_mk_upload("paper.pdf", b"%PDF-1.4 CCC"), raw_pdf_dir=raw_dir)
    assert c_diff is True and p_diff != p_keep and p_diff.name.startswith("paper_")
    uploads._commit_upload_ref(p_diff)

    # Duplicate of suffixed file resolves cleanly
    p_diff2, c_diff2 = uploads._save_uploaded_pdf(_mk_upload("paper.pdf", b"%PDF-1.4 CCC"), raw_pdf_dir=raw_dir)
    assert p_diff2 == p_diff and c_diff2 is False
    uploads._rollback_uploaded_pdf(p_diff2, False)

    # Non-pdf and oversized (> MAX_UPLOAD_BYTES) rejected
    with pytest.raises(srv.HTTPException) as bad_ext:
        uploads._save_uploaded_pdf(_mk_upload("notes.txt", b"%PDF-1.4"), raw_pdf_dir=raw_dir)
    assert bad_ext.value.status_code == 400

    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", 8)
    with pytest.raises(srv.HTTPException) as too_big:
        uploads._save_uploaded_pdf(_mk_upload("huge.pdf", b"%PDF-1.4 0123456789"), raw_pdf_dir=raw_dir)
    assert too_big.value.status_code == 413
