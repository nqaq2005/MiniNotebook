from fastapi.testclient import TestClient

from app.server import app


def test_fastapi_endpoints(monkeypatch):
    import app.server as server
    from tests.test_lightrag_engine import FakeLightRAG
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
    from src.storage.drive_sync import DriveSync, SyncTarget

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
    from tests.test_lightrag_engine import FakeLightRAG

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
