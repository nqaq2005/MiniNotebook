import asyncio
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
from src.indexing.vector_store import HashingEmbedder, HybridVectorStore, tokenize_scientific_text
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pipeline import IngestionPipeline, sanitize_local_paper_id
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

    # DELETE /api/papers/{paper_id:path} accepts old ArXiv IDs containing '/'
    client = TestClient(server.app)
    res_del = client.delete("/api/papers/hep-th/9901001")
    assert res_del.status_code == 200
    assert res_del.json()["paper_id"] == "hep-th/9901001"

    # POST /api/upload returns structured JSON 500 on ingestion error
    if server.pipeline is not None:
        monkeypatch.setattr(
            server.pipeline,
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
    vs = HybridVectorStore(embedder=HashingEmbedder(32), collection_name="b13", in_memory=True)
    cg_path = tmp_path / "graph.json"
    cg = CitationGraphStore(graph_path=cg_path)
    pipe = IngestionPipeline(vector_store=vs, citation_graph=cg)

    vs.index_chunks(
        [
            SectionChunk(
                chunk_id="p1_sec0_0",
                paper_id="p1",
                paper_title="Old Paper",
                section_title="Intro",
                page_numbers=[1],
                content="Original content that must survive failed re-ingest.",
            )
        ]
    )
    pipe.fetcher.enrich_citations_openalex = lambda p: p  # type: ignore[method-assign]
    pipe.fetcher.download_pdf = lambda p: (_ for _ in ()).throw(RuntimeError("network down"))  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="network down"):
        pipe.ingest_single_paper(PaperMetadata(paper_id="p1", title="Old Paper"), force=True)

    # Old chunk survived!
    assert "p1_sec0_0" in vs.chunks_by_id

    # Successful ingest saves citation graph to disk (Bug 14)
    dummy_pdf = tmp_path / "p2.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4 ok")
    pipe.fetcher.download_pdf = lambda p: dummy_pdf  # type: ignore[method-assign]
    pipe.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [  # type: ignore[method-assign]
        {"page": 1, "text": "# 1 Intro\nSaved citation graph test."}
    ]
    pipe.ingest_single_paper(PaperMetadata(paper_id="p2", title="New Paper"))
    assert cg_path.exists()
    assert "p2" in cg_path.read_text(encoding="utf-8")


def test_bug16_chunker_overlap_guard_and_pdf_cache_validation(tmp_path: Path):
    chunker = SectionAwareChunker(max_chars=50, overlap_chars=80)
    chunks = chunker._split_text_with_overlap("A" * 130 + "\n\n" + "B" * 40)
    assert all(len(c) <= 50 for c in chunks)

    fetcher = ArxivFetcher(download_dir=tmp_path)
    bad_cache = tmp_path / "9999.00001.pdf"
    bad_cache.write_text("<html>Rate limited</html>", encoding="utf-8")
    paper = PaperMetadata(paper_id="9999.00001", title="Bad Cache", pdf_url="http://127.0.0.1:1/fail.pdf")
    with pytest.raises(RuntimeError):
        fetcher.download_pdf(paper)
    assert not bad_cache.exists()


def test_bug17_18_19_32_lightrag_deepcopy_per_request_llm_filter_and_finalize(tmp_path: Path):
    finalized = {"called": False}
    seen_llm_models: List[str] = []

    class InspectableFakeLightRAG:
        def __init__(self, engine: LightRAGEngine) -> None:
            self.engine = engine

        async def aquery(self, query: str, param: Any = None) -> str:
            # Verify stage-1 callback sees the per-request LLMClient (Bug 18)
            await self.engine._llm_model_func("kw", keyword_extraction=True)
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
        assert "override-request-model" in seen_llm_models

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


def test_audit_sync_pull_reloads_graph_and_vector_store_without_attribute_error(tmp_path, monkeypatch):
    """POST /api/sync/pull must call citation_graph.load() and vector_store._sync_bm25_from_qdrant() safely."""
    from fastapi.testclient import TestClient
    import app.server as srv
    from src.indexing.citation_graph import CitationGraphStore
    from src.indexing.vector_store import HybridVectorStore
    from src.models.schemas import PaperMetadata, SectionChunk
    from src.storage.drive_sync import SyncReport

    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(PaperMetadata(paper_id="2401.00001", title="Old Paper"))
    cg.save()

    vs = HybridVectorStore(in_memory=True)
    vs.index_chunks([
        SectionChunk(chunk_id="c1", paper_id="2401.00001", paper_title="Old Paper", section_title="Intro", page_numbers=[1], content="hello")
    ])

    class _FakeSync:
        def pull(self):
            # Simulate Drive pull removing graph file and removing c1 from Qdrant
            (tmp_path / "graph.json").unlink(missing_ok=True)
            vs.client.delete(collection_name=vs.collection_name, points_selector=[vs._chunk_id_to_uuid("c1")])
            return SyncReport()

    monkeypatch.setattr(srv, "drive_sync", _FakeSync())
    monkeypatch.setattr(srv, "citation_graph", cg)
    monkeypatch.setattr(srv, "vector_store", vs)
    monkeypatch.setattr(srv, "lightrag_engine", None)

    client = TestClient(srv.app)
    resp = client.post("/api/sync/pull")
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert cg.graph.number_of_nodes() == 0
    assert vs.chunks_by_id == {}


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
