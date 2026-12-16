import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent.nodes import AgentNodes, LLMClient
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder, tokenize_scientific_text
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pipeline import sanitize_local_paper_id
from src.models.qwen_backends import QwenEmbedder, QwenReranker, is_multimodal_qwen_model
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine, _EngineMethodProxy
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncTarget


def test_bug5_openai_retries_without_reasoning_effort_on_400():
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": "unknown field reasoning_effort"})
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "OK without reasoning_effort"}}]},
        )

    client = LLMClient(
        provider="custom",
        base_url="http://localhost:11434/v1",
        model_name="qwen2.5:7b",
        reasoning_effort="medium",
        transport=httpx.MockTransport(handler),
    )
    out = "".join(t for k, t in client.stream("hello") if k == "token")
    assert out == "OK without reasoning_effort"
    assert len(seen_payloads) == 2
    assert "reasoning_effort" in seen_payloads[0]
    assert "reasoning_effort" not in seen_payloads[1]


def test_bug6_custom_provider_without_base_url_never_leaks_key(monkeypatch):
    monkeypatch.setattr(settings, "custom_api_key", "sk-secret-custom-key")
    client = LLMClient(provider="custom", base_url="")
    assert client.api_key == ""
    assert client.is_configured is False
    with pytest.raises(ValueError, match="base_url"):
        client.resolve_endpoint_url()


def test_bug7_placeholder_key_skipped_and_vlm_gemini_inferred(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(settings, "openai_api_key", "your_openai_api_key_here")
    monkeypatch.setattr(settings, "custom_api_key", "sk-real-fallback")
    client = LLMClient(provider="openai")
    assert client.api_key == "sk-real-fallback"

    monkeypatch.setattr(settings, "vlm_base_url", "https://generativelanguage.googleapis.com/v1beta/models")
    monkeypatch.setattr(settings, "vlm_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-real-gemini-key")
    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        llm_client=LLMClient(provider="ollama", base_url="http://127.0.0.1:11434/v1"),
    )
    try:
        vlm = engine._build_vlm_llm_client(engine.llm_client)
        assert vlm.provider == "gemini"
        assert vlm.is_openai_compatible is False
        assert vlm.api_key == "AIza-real-gemini-key"
    finally:
        engine.close()


def test_bug10_multimodal_qwen_detection_and_downgrade():
    assert is_multimodal_qwen_model("Qwen/Qwen3-VL-Embedding-2B") is True
    assert is_multimodal_qwen_model("org/custom-vision-encoder") is True
    assert is_multimodal_qwen_model("org/paper-revision-0.6B") is False
    assert is_multimodal_qwen_model("Qwen/Qwen3-Embedding-0.6B") is False

    emb = QwenEmbedder(model_name="Qwen/Qwen3-Embedding-0.6B", multimodal=True)
    assert emb.multimodal is False
    rer = QwenReranker(model_name="Qwen/Qwen3-Reranker-0.6B", multimodal=True)
    assert rer.multimodal is False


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


def test_bug13_14_ingest_preserves_old_chunks_on_failure_and_saves_graph(tmp_path: Path):
    from tests.test_lightrag_engine import FakeLightRAG

    cg_path = tmp_path / "graph.json"
    cg = CitationGraphStore(graph_path=cg_path)
    engine = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=FakeLightRAG(),
    )
    try:
        engine.chunks_by_id["p1_sec0_0"] = SectionChunk(
            chunk_id="p1_sec0_0",
            paper_id="p1",
            paper_title="Old Paper",
            section_title="Intro",
            page_numbers=[1],
            content="Original content that must survive failed re-ingest.",
        )
        engine.fetcher.enrich_citations_openalex = lambda p: p  # type: ignore[method-assign]
        engine.fetcher.download_pdf = lambda p: (_ for _ in ()).throw(RuntimeError("network down"))  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="network down"):
            engine.ingest_single_paper(PaperMetadata(paper_id="p1", title="Old Paper"), force=True)

        assert "p1_sec0_0" in engine.chunks_by_id

        dummy_pdf = tmp_path / "p2.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 ok")
        engine.fetcher.download_pdf = lambda p: dummy_pdf  # type: ignore[method-assign]
        engine.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [  # type: ignore[method-assign]
            {"page": 1, "text": "# 1 Intro\nSaved citation graph test."}
        ]
        engine.ingest_single_paper(PaperMetadata(paper_id="p2", title="New Paper"))
        assert cg_path.exists()
        assert "p2" in cg_path.read_text(encoding="utf-8")
    finally:
        engine.close()


def test_bug16_chunker_overlap_guard_and_pdf_cache_validation(monkeypatch, tmp_path: Path):
    chunker = SectionAwareChunker(max_chars=50, overlap_chars=80)
    chunks = chunker._split_text_with_overlap("A" * 130 + "\n\n" + "B" * 40)
    assert all(len(c) <= 50 for c in chunks)

    fetcher = ArxivFetcher(download_dir=tmp_path)
    monkeypatch.setattr(
        fetcher,
        "_fetch_pdf_bytes",
        lambda client, url: (_ for _ in ()).throw(RuntimeError("network disabled")),
    )
    bad_cache = tmp_path / "9999.00001.pdf"
    bad_cache.write_text("<html>Rate limited</html>", encoding="utf-8")
    paper = PaperMetadata(paper_id="9999.00001", title="Bad Cache", pdf_url="http://127.0.0.1:1/fail.pdf")
    with pytest.raises(RuntimeError, match="network disabled"):
        fetcher.download_pdf(paper)
    assert not bad_cache.exists()


def test_bug17_18_19_32_lightrag_deepcopy_per_request_llm_filter_and_finalize(tmp_path: Path):
    finalized = {"called": False}
    seen_llm_models: List[str] = []
    seen_stage1_models: List[str] = []

    class InspectableFakeLightRAG:
        def __init__(self, engine: LightRAGEngine) -> None:
            self.engine = engine

        async def aquery(self, query: str, param: Any = None) -> str:
            # Verify stage-1 callback sees the per-request LLMClient (Bug 18)
            before = len(seen_llm_models)
            await self.engine._llm_model_func("kw", keyword_extraction=True)
            seen_stage1_models.extend(seen_llm_models[before:])
            return "Entity: CrossPaperLeak\n-----Document Chunks-----\n[SOURCE_TAG: x | chunk_id: p1_c0]"

        async def finalize_storages(self) -> None:
            finalized["called"] = True

    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        llm_client=LLMClient(provider="gemini", api_key="", model_name="default-model"),
    )
    engine._lightrag = InspectableFakeLightRAG(engine)
    engine.chunks_by_id["p1_c0"] = SectionChunk(
        chunk_id="p1_c0",
        paper_id="p1",
        paper_title="Paper 1",
        section_title="Intro",
        page_numbers=[1],
        content="Filtered paper content.",
    )

    try:
        # Bug 17: deepcopy on embedding func and proxy succeeds (no RLock pickle error)
        emb_fn = engine._build_embedding_func()
        cloned_emb = copy.deepcopy(emb_fn)
        assert cloned_emb.embedding_dim == 32
        cloned_proxy = copy.deepcopy(_EngineMethodProxy(engine._engine_id, "_llm_model_func"))
        assert cloned_proxy.engine_id == engine._engine_id

        # Bug 18: per-request llm_client is used inside stage-1 _llm_model_func
        def req_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_llm_models.append(body.get("model", ""))
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"choices": [{"message": {"content": "Answer [p1: Intro, p.1]"}}]},
            )

        override_llm = LLMClient(
            provider="custom",
            base_url="http://localhost:11434/v1",
            model_name="override-request-model",
            transport=httpx.MockTransport(req_handler),
        )
        engine.run("Filtered paper content", paper_id_filter="p1", llm_client=override_llm)
        assert "override-request-model" in seen_stage1_models

        # Bug 19: paper_id_filter suppresses unfiltered kg_context
        _, _, kg_filtered = engine._reconstruct_passages_and_kg(
            question="test",
            sub_queries=["test"],
            raw_contexts=["Entity: CrossPaperLeak\n-----Document Chunks-----\n[SOURCE_TAG: x | chunk_id: p1_c0]"],
            paper_id_filter="p1",
        )
        assert kg_filtered == ""
    finally:
        engine.close()

    # Bug 32: close() called finalize_storages()
    assert finalized["called"] is True


def test_bug21_26_drivesync_nested_path_and_last_file_deletion(tmp_path: Path):
    local_raw = tmp_path / "local" / "raw_pdfs"
    local_raw.mkdir(parents=True, exist_ok=True)
    # Multi-level uncreated remote path (Bug 21)
    nested_remote = tmp_path / "deep" / "nested" / "drive_backup"
    sync = DriveSync(
        remote_root=nested_remote,
        targets=[SyncTarget(name="raw_pdfs", local_path=local_raw)],
    )
    (local_raw / "only_paper.pdf").write_bytes(b"%PDF-1.4 last")
    assert sync.push().ok
    assert (nested_remote / "raw_pdfs" / "only_paper.pdf").exists()

    # After pull(), deleting the last remaining file deletes it on Drive too (Bug 26)
    assert sync.pull().ok
    (local_raw / "only_paper.pdf").unlink()
    rep = sync.push()
    assert rep.ok
    assert rep.deleted == 1
    assert not (nested_remote / "raw_pdfs" / "only_paper.pdf").exists()


def test_bug23_vietnamese_tokenizer():
    tokens = tokenize_scientific_text("Lượng tử hóa 4-bit và mạng nơ-ron")
    assert "lượng" in tokens
    assert "tử" in tokens
    assert "hóa" in tokens
    assert "4-bit" in tokens
    assert "nơ-ron" in tokens


def test_bug29_gemini_off_sends_thinking_budget_zero():
    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        sse = 'data: {"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    client = LLMClient(
        provider="gemini",
        api_key="AIza-test",
        model_name="gemini-2.5-flash",
        reasoning_effort="off",
        transport=httpx.MockTransport(handler),
    )
    out = "".join(t for k, t in client.stream("hello") if k == "token")
    assert out == "Hi"
    assert captured["payload"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_audit_sync_pull_reloads_graph_and_lightrag_sidecar(tmp_path, monkeypatch):
    """POST /api/sync/pull must reload citation_graph and lightrag_engine sidecar cleanly."""
    from fastapi.testclient import TestClient

    import app.server as srv
    from src.indexing.citation_graph import CitationGraphStore
    from src.models.schemas import PaperMetadata, SectionChunk
    from src.storage.drive_sync import SyncReport
    from tests.test_lightrag_engine import FakeLightRAG

    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(PaperMetadata(paper_id="2401.00001", title="Old Paper"))
    cg.save()

    engine = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=FakeLightRAG(),
    )
    try:
        engine.chunks_by_id["c1"] = SectionChunk(
            chunk_id="c1", paper_id="2401.00001", paper_title="Old Paper", section_title="Intro", page_numbers=[1], content="hello"
        )
        engine._save_sidecar()

        class _FakeSync:
            def pull(self, hooks=None):
                (tmp_path / "graph.json").unlink(missing_ok=True)
                engine.sidecar_path.unlink(missing_ok=True)
                return SyncReport()

        monkeypatch.setattr(srv, "drive_sync", _FakeSync())
        monkeypatch.setattr(srv, "citation_graph", cg)
        monkeypatch.setattr(srv, "lightrag_engine", engine)

        client = TestClient(srv.app)
        resp = client.post("/api/sync/pull")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert cg.graph.number_of_nodes() == 0
        assert engine.chunks_by_id == {}
    finally:
        engine.close()


def test_audit_lightrag_atomic_reingest_preserves_old_on_failure_and_cleans_stale(tmp_path):
    """LightRAGEngine._index_pdf_for_paper must preserve old chunks on insert failure and clean stale IDs on success."""
    from src.indexing.citation_graph import CitationGraphStore
    from src.indexing.vector_store import HashingEmbedder
    from src.models.schemas import PaperMetadata, SectionChunk
    from src.rag_engines.lightrag_engine import LightRAGEngine

    deleted_ids = []

    class _FakeLR:
        def __init__(self, fail=False):
            self.fail = fail
        async def ainsert(self, texts, ids=None):
            if self.fail:
                raise RuntimeError("simulated LLM/LightRAG insert failure")
        async def adelete_by_doc_id(self, did):
            deleted_ids.append(did)

    class _FakeParser:
        def parse_pdf_to_pages(self, pdf_path, paper_id):
            return [{"page": 1, "text": "# Intro\nUpdated body text for paper."}]

    lr = _FakeLR(fail=True)
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(dimension=32),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "cg.json"),
        parser=_FakeParser(),
        lightrag_instance=lr,
    )
    try:
        old_chunk = SectionChunk(
            chunk_id="p1_old_0", paper_id="p1", paper_title="Paper 1",
            section_title="Old", page_numbers=[1], content="old content"
        )
        eng._register_paper_chunks("p1", [old_chunk], ["p1_old_0"])
        paper = PaperMetadata(paper_id="p1", title="Paper 1")
        pdf = tmp_path / "p1.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")

        # 1. Failed re-ingest must keep old_chunk intact
        try:
            eng._index_pdf_for_paper(paper, pdf, replace_existing=True)
            assert False, "Expected RuntimeError"
        except RuntimeError:
            pass
        assert "p1_old_0" in eng.chunks_by_id
        assert deleted_ids == []

        # 2. Successful re-ingest must replace with new chunk and delete stale p1_old_0
        lr.fail = False
        n = eng._index_pdf_for_paper(paper, pdf, replace_existing=True)
        assert n >= 1
        assert "p1_old_0" not in eng.chunks_by_id
        assert "p1_old_0" in deleted_ids
    finally:
        eng.close()


def test_poc_path_traversal_delete_and_glob_safety(tmp_path: Path, monkeypatch):
    """DELETE /api/papers/.. must return 400 and never delete data_dir; glob must not delete sibling papers."""
    import app.server as server
    from src.config import settings
    from src.ingestion.pipeline import cleanup_paper_disk_files, validate_paper_id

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


def test_poc_ssrf_blocks_decimal_hex_and_private_ips_while_allowing_ollama(monkeypatch):
    """_validate_base_url blocks 2852039166, 0xa9fea9fe, 127.0.0.1:6333, and 10.x, while allowing Ollama :11434."""
    from src.config import settings

    monkeypatch.setattr(settings, "allow_private_llm_urls", False)
    monkeypatch.setattr(settings, "llm_base_url", "")

    for evil in (
        "http://2852039166/",
        "http://0xa9fea9fe/",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:6333",
        "http://10.0.0.5:8080/v1",
        "http://metadata.google.internal/computeMetadata/v1/",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            LLMClient(provider="custom", base_url=evil)

    # Ollama localhost:11434 remains allowed
    ok_ollama = LLMClient(provider="ollama", base_url="http://localhost:11434/v1")
    assert ok_ollama.is_configured is True


def test_poc_env_api_key_preserved_when_ui_echoes_server_base_url(monkeypatch):
    """When UI echoes settings.llm_base_url, server .env custom_api_key must be preserved (not zeroed)."""
    from src.config import settings

    monkeypatch.setattr(settings, "llm_base_url", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(settings, "custom_api_key", "sk-or-secret-test-key")

    # Same URL as server .env -> keep server key
    c_same = LLMClient(provider="custom", base_url="https://openrouter.ai/api/v1")
    assert c_same.api_key == "sk-or-secret-test-key"

    # Arbitrary external URL -> still zero out server key (SEC-01)
    c_evil = LLMClient(provider="custom", base_url="https://evil-attacker.example.com/v1")
    assert c_evil.api_key == ""


def test_poc_legacy_networkx_links_graph_loads_and_excludes_seed_papers(tmp_path: Path):
    """Legacy graph.json with 'links' key must load on NetworkX 3.7+, and get_related_papers excludes seeds."""
    gpath = tmp_path / "legacy_graph.json"
    legacy_payload = {
        "directed": True,
        "multigraph": False,
        "graph": {},
        "nodes": [
            {"id": "p1", "title": "Paper 1", "ingested": True},
            {"id": "p2", "title": "Paper 2", "ingested": True},
            {"id": "p3", "title": "Paper 3", "ingested": False},
        ],
        "links": [
            {"source": "p1", "target": "p2", "relation": "cites"},
            {"source": "p2", "target": "p1", "relation": "cites"},
            {"source": "p1", "target": "p3", "relation": "cites"},
        ],
    }
    gpath.write_text(json.dumps(legacy_payload), encoding="utf-8")

    cg = CitationGraphStore(graph_path=gpath)
    assert cg.graph.number_of_nodes() == 3
    assert cg.graph.number_of_edges() == 3

    # Querying [p1, p2] must NOT return p1 or p2 even though they mutually cite each other
    related = cg.get_related_papers(["p1", "p2"])
    assert all("p1" not in r and "p2" not in r for r in related)
    assert any("p3" in r for r in related)


def test_poc_decompose_query_grounding_think_router_and_gemini_retry():
    """Verify decompose_query stopwords/T5, verify_grounding [Note:]/v2/multi-cite, _ThinkTagRouter, Gemini retry."""
    from src.agent.nodes import _ThinkTagRouter

    nodes = AgentNodes(retriever=SimpleNamespace())

    # 1. decompose_query must not emit 'Compare' or 'What' and must include 'T5'
    s1 = nodes.decompose_query({"question": "Compare BERT and GPT-3 and T5"})
    joined1 = " | ".join(s1["sub_queries"])
    assert "Compare methodology" not in joined1
    assert "BERT methodology" in joined1
    assert "GPT-3 methodology" in joined1
    assert "T5 methodology" in joined1

    s2 = nodes.decompose_query({"question": "What is the difference between BERT, GPT and T5?"})
    joined2 = " | ".join(s2["sub_queries"])
    assert "What methodology" not in joined2
    assert "T5 methodology" in joined2

    # 2. verify_grounding handles [Note: ...], version suffix v2, and semicolon multi-citations
    p1 = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="a_0", paper_id="2305.14314", paper_title="QLoRA",
            section_title="3 Method", page_numbers=[4],
            content="QLoRA uses 4-bit NormalFloat quantization and paged optimizers.",
        ),
        rerank_score=0.9,
    )
    p2 = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="b_0", paper_id="1706.03762", paper_title="Attention Is All You Need",
            section_title="3 Architecture", page_numbers=[3],
            content="Transformer uses multi-head self-attention without recurrence.",
        ),
        rerank_score=0.85,
    )
    ver = nodes.verify_grounding({
        "question": "Compare QLoRA and Transformer",
        "language": "en",
        "retrieved_passages": [p1, p2],
        "draft_answer": (
            "[Note: summary table] QLoRA uses 4-bit NormalFloat quantization [2305.14314v2: 3 Method, p.4] "
            "while Transformer uses multi-head self-attention [2305.14314: 3 Method, p.4; 1706.03762: 3 Architecture, p.3]."
        ),
    })
    assert ver["is_grounded"] is True
    assert "3/3" in ver["verification_notes"]

    # 3. _ThinkTagRouter handles stray </think> (Qwen3 template without opening <think>)
    router = _ThinkTagRouter()
    events = router.feed("internal reasoning</think>Final answer.") + router.flush()
    assert ("thinking", "internal reasoning") in events
    assert ("token", "Final answer.") in events
    assert all("</think>" not in txt for _, txt in events)

    # 4. Gemini retries without thinkingConfig on HTTP 400
    seen_cfgs: List[Dict[str, Any]] = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_cfgs.append(body.get("generationConfig", {}))
        if "thinkingConfig" in body.get("generationConfig", {}):
            return httpx.Response(400, json={"error": {"message": "thinkingBudget=0 unsupported"}})
        sse = 'data: {"candidates":[{"content":{"parts":[{"text":"Retried OK"}]}}]}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    gcli = LLMClient(
        provider="gemini",
        api_key="AIza-test",
        model_name="gemini-2.5-pro",
        reasoning_effort="off",
        transport=httpx.MockTransport(gemini_handler),
    )
    out = "".join(t for k, t in gcli.stream("hi") if k == "token")
    assert out == "Retried OK"
    assert len(seen_cfgs) == 2
    assert "thinkingConfig" in seen_cfgs[0]
    assert "thinkingConfig" not in seen_cfgs[1]


def test_poc_zero_chunk_pdf_rejected_and_api_auth_token_enforced(tmp_path: Path, monkeypatch):
    """0-chunk scanned PDFs must raise ValueError (not create ghost nodes), and api_auth_token must protect /api/*."""
    import app.server as server
    from src.config import settings

    # 1. 0-chunk PDF rejected before adding to graph
    from tests.test_lightrag_engine import FakeLightRAG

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


def test_poc_lightrag_content_list_list_code_and_oversized_split():
    """LightRAG content_list parser preserves list & code blocks and splits oversized text blocks."""
    paper = PaperMetadata(paper_id="2405.00001", title="Multimodal Test")
    long_text = ("This is a detailed paragraph about attention mechanisms. " * 100).strip()
    content_list = [
        {"type": "list", "list_items": ["Item alpha", "Item beta"], "page_idx": 0},
        {"type": "code", "code_caption": ["Algorithm 1"], "code_body": "def attn(q, k, v): return q @ k.T", "page_idx": 1},
        {"type": "text", "text": long_text, "page_idx": 2},
    ]
    chunks, _ = LightRAGEngine._content_list_to_chunks_and_tagged_items(paper, content_list, max_chars=500)
    combined = "\n".join(c.content for c in chunks)
    assert "Item alpha" in combined
    assert "def attn(q, k, v)" in combined
    assert len(chunks) >= 4


def test_poc_v4_docker_internal_vlm_url_cors_on_401_and_exact_page_cleanup(tmp_path: Path, monkeypatch):
    """Verify host.docker.internal & VLM_BASE_URL whitelist, CORS headers on 401, and exact _page<N>.md cleanup."""
    import app.server as server
    from src.config import settings
    from src.ingestion.pipeline import cleanup_paper_disk_files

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


def test_poc_v5_ssrf_cgnat_ipv4_mapped_dns_fail_closed(monkeypatch):
    """SSRF validator blocks IPv4-mapped IPv6, CGNAT 100.64.0.0/10, and fails closed on DNS errors."""
    from src.config import settings

    monkeypatch.setattr(settings, "allow_private_llm_urls", False)
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "vlm_base_url", "")

    for bad_url in (
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[::ffff:127.0.0.1]:6333/collections",
        "http://100.64.0.1:8080/v1",
        "http://nonexistent-host-xyz.invalid/v1",
    ):
        with pytest.raises(ValueError):
            LLMClient(provider="custom", base_url=bad_url)


def test_poc_v5_arxiv_redirect_ssrf_size_cap_and_429(tmp_path: Path):
    """PDF downloader validates redirect hops, enforces MAX_PDF_BYTES, and reports 429 cleanly."""
    fetcher = ArxivFetcher(download_dir=tmp_path)

    # 1. Redirect to private IP blocked
    def redir_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "arxiv.org":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:6333/secret"})
        return httpx.Response(200, content=b"%PDF-1.4")

    with httpx.Client(follow_redirects=False, transport=httpx.MockTransport(redir_handler)) as cli:
        with pytest.raises(ValueError, match="Forbidden"):
            fetcher._fetch_pdf_bytes(cli, "https://arxiv.org/pdf/2305.14314.pdf")

    # 2. Size cap enforced
    orig_cap = ArxivFetcher.MAX_PDF_BYTES
    ArxivFetcher.MAX_PDF_BYTES = 16
    try:
        with httpx.Client(
            follow_redirects=False,
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"%PDF-" + b"x" * 100)),
        ) as cli:
            with pytest.raises(ValueError, match="maximum allowed size"):
                fetcher._fetch_pdf_bytes(cli, "https://arxiv.org/pdf/2305.14314.pdf")
    finally:
        ArxivFetcher.MAX_PDF_BYTES = orig_cap

    # 3. 429 returns (429, None) cleanly
    with httpx.Client(
        follow_redirects=False,
        transport=httpx.MockTransport(lambda r: httpx.Response(429)),
    ) as cli:
        status, body = fetcher._fetch_pdf_bytes(cli, "https://arxiv.org/pdf/2305.14314.pdf")
        assert status == 429 and body is None


def test_poc_v5_arxiv_collision_corrupt_graph_image_sandbox_and_trust_remote_code(tmp_path: Path, monkeypatch):
    """Verify arXiv-like upload prefix, corrupt graph backup, image path sandbox, and trust_remote_code default."""
    from src.config import settings
    from src.rag_engines.lightrag_engine import _detect_image_mime_and_b64

    # 1. Upload arXiv-ID collision prevention
    assert sanitize_local_paper_id("2305.14314") == "local_2305.14314"
    assert sanitize_local_paper_id("2305.14314v2") == "local_2305.14314v2"
    assert sanitize_local_paper_id("my_notes") == "my_notes"

    # 2. Corrupt graph.json backed up instead of crashing
    bad_graph = tmp_path / "graph.json"
    bad_graph.write_text("{corrupt json", encoding="utf-8")
    cg = CitationGraphStore(graph_path=bad_graph)
    assert cg.graph.number_of_nodes() == 0
    assert (tmp_path / "graph.json.corrupt").exists()

    # 3. Image path outside data dirs rejected; inside parsed_md_dir accepted
    outside_img = tmp_path / "outside.png"
    outside_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    inside_dir = tmp_path / "parsed_md"
    inside_dir.mkdir()
    inside_img = inside_dir / "fig1.png"
    inside_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    monkeypatch.setattr(settings, "parsed_md_dir", inside_dir)
    monkeypatch.setattr(settings, "raw_pdf_dir", tmp_path / "raw_pdfs")
    monkeypatch.setattr(settings, "lightrag_working_dir", tmp_path / "lr")

    assert _detect_image_mime_and_b64(str(outside_img)) is None
    res_in = _detect_image_mime_and_b64(str(inside_img))
    assert res_in is not None and res_in[0] == "image/png"

    # 4. trust_remote_code defaults to False
    from src.config import Settings

    monkeypatch.delenv("TRUST_REMOTE_CODE", raising=False)
    assert Settings(_env_file=None).trust_remote_code is False


def test_poc_v5_chunker_word_boundaries_and_no_lost_words():
    """Chunker never cuts words mid-way, never exceeds max_chars, and preserves every word."""
    import random

    rng = random.Random(42)
    vocab = ["transformer", "attention", "quantization", "gradient", "LoRA", "benchmark", "neural", "matrix", "layer", "token"]
    for _ in range(200):
        max_c = rng.randint(40, 140)
        ov_c = rng.randint(0, max_c - 10)
        chunker = SectionAwareChunker(max_chars=max_c, overlap_chars=ov_c)
        paras = [" ".join(rng.choices(vocab, k=rng.randint(5, 45))) for _ in range(rng.randint(1, 5))]
        text = "\n\n".join(paras)
        chunks = chunker._split_text_with_overlap(text)
        assert chunks
        all_words = set(text.split())
        chunk_words = set()
        for ch in chunks:
            assert len(ch) <= max_c
            words = ch.split()
            for w in words:
                assert w in all_words, f"Mid-word fragment detected: {w!r}"
            chunk_words.update(words)
        assert chunk_words == all_words


# --- v6 Colab / GPU / LightRAG / Qwen3-VL Runtime Fixes ---


def test_config_sets_tf_onednn_suppression(tmp_path: Path):
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("TF_ENABLE_ONEDNN_OPTS", None)
    env.pop("TF_CPP_MIN_LOG_LEVEL", None)
    env["DATA_DIR"] = str(tmp_path)
    env["RAW_PDF_DIR"] = str(tmp_path / "raw_pdfs")
    env["PARSED_MD_DIR"] = str(tmp_path / "parsed_md")
    env["MODELS_CACHE_DIR"] = str(tmp_path / "models_cache")
    env["CITATION_GRAPH_PATH"] = str(tmp_path / "citation_graph" / "graph.json")
    env["LIGHTRAG_WORKING_DIR"] = str(tmp_path / "lightrag_storage")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, src.config; print(os.environ.get('TF_ENABLE_ONEDNN_OPTS'), os.environ.get('TF_CPP_MIN_LOG_LEVEL'))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "0 3"


def test_ollama_qwen3_reasoning_off_sends_think_false_and_no_think_with_400_retry():
    import json

    import httpx

    from src.agent.nodes import LLMClient

    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(400, json={"error": "unknown field: think"})
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    client = LLMClient(
        provider="ollama",
        model_name="hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M",
        base_url="http://127.0.0.1:11434/v1",
        reasoning_effort="off",
        transport=httpx.MockTransport(handler),
    )
    out = "".join(t for k, t in client.stream("Extract entities", system="You are helpful."))
    assert out == "ok"
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("think") is False
    assert "/no_think" in seen_payloads[0]["messages"][0]["content"]
    assert "think" not in seen_payloads[1]
    assert "/no_think" in seen_payloads[1]["messages"][0]["content"]


def test_lightrag_passes_max_async_1_for_local_ollama(tmp_path, monkeypatch):
    import sys
    import types

    from src.agent.nodes import LLMClient
    from src.rag_engines.lightrag_engine import LightRAGEngine

    captured = {}

    class FakeLightRAG:
        def __init__(self, working_dir, llm_model_func, embedding_func, llm_model_max_async=4, max_parallel_insert=2):
            captured["llm_model_max_async"] = llm_model_max_async
            captured["max_parallel_insert"] = max_parallel_insert

        async def initialize_storages(self):
            pass

    fake_mod = types.ModuleType("lightrag")
    fake_mod.LightRAG = FakeLightRAG
    monkeypatch.setitem(sys.modules, "lightrag", fake_mod)
    # A real lightrag install may already have imported this submodule in an earlier test; block it so the
    # engine's `except ImportError` path is exercised deterministically instead of the real (uninitialised) one.
    monkeypatch.setitem(sys.modules, "lightrag.kg.shared_storage", None)
    monkeypatch.setitem(sys.modules, "raganything", None)

    class DummyEmbedder:
        model_name = "dummy"
        dimension = 8
        def embed_documents(self, texts):
            return [[0.1] * 8 for _ in texts]

    ollama_llm = LLMClient(
        provider="ollama",
        model_name="hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M",
        base_url="http://127.0.0.1:11434/v1",
    )
    eng = LightRAGEngine(working_dir=tmp_path, embedder=DummyEmbedder(), llm_client=ollama_llm)
    eng._loop_runner.run(eng._ensure_backends_async())
    eng.close()

    assert captured["llm_model_max_async"] == 1
    assert captured["max_parallel_insert"] == 1


def test_qwen_processor_resilient_falls_back_to_snapshot_download(tmp_path, monkeypatch):
    import sys
    import types

    from src.models.qwen_backends import _load_processor_resilient

    calls = []

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(src, **kwargs):
            calls.append((src, kwargs))
            if src == "Qwen/Qwen3-VL-Reranker-2B":
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            return {"loaded_from": src}

    fake_tf = types.SimpleNamespace(AutoProcessor=FakeAutoProcessor)
    local_snap = str(tmp_path / "snap")
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = lambda repo_id, cache_dir=None: local_snap
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    proc, resolved = _load_processor_resilient(fake_tf, "Qwen/Qwen3-VL-Reranker-2B", str(tmp_path), False)
    assert resolved == local_snap
    assert proc == {"loaded_from": local_snap}
    assert len(calls) == 2


def test_qwen_vl_embedder_uses_image_text_to_text_and_unwraps_backbone(tmp_path, monkeypatch):
    import types

    from src.models.qwen_backends import QwenEmbedder

    used_classes = []

    class FakeInnerBackbone:
        def __init__(self):
            self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=2048))
        def to(self, device):
            return self
        def eval(self):
            return self

    class FakeFullVLModel:
        def __init__(self):
            self.model = FakeInnerBackbone()

    class FakeAutoModelForImageTextToText:
        @staticmethod
        def from_pretrained(src, **kwargs):
            used_classes.append(("AutoModelForImageTextToText", kwargs))
            return FakeFullVLModel()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(src, **kwargs):
            return types.SimpleNamespace(tokenizer=types.SimpleNamespace(padding_side="right", truncation_side="right"))

    fake_torch = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
    )
    fake_tf = types.SimpleNamespace(
        AutoProcessor=FakeAutoProcessor,
        AutoModelForImageTextToText=FakeAutoModelForImageTextToText,
        AutoModel=None,
    )
    monkeypatch.setattr("src.models.qwen_backends._require_ml_deps", lambda: (fake_torch, fake_tf))

    emb = QwenEmbedder(model_name="Qwen/Qwen3-VL-Embedding-2B", multimodal=True, device="cpu")
    assert emb.dimension == 2048
    assert isinstance(emb._model, FakeInnerBackbone)
    assert used_classes[0][0] == "AutoModelForImageTextToText"
    assert "dtype" in used_classes[0][1]
