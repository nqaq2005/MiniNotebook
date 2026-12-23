import asyncio
import copy
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from app import server as srv
from src.agent.nodes import (
    AgentNodes,
    LLMClient,
)
from src.config import Settings, settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pipeline import sanitize_local_paper_id
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import _SHARED_LOOP_RUNNER, LightRAGEngine, _EngineMethodProxy
from src.rag_engines.vlm_client import detect_image_mime_and_b64, execute_vision_call
from src.retrieval.reranker import CrossEncoderReranker
from tests.helpers import REPO_ROOT, FakeLightRAG


def _build_test_engine(tmp_path: Path, fake_lr: Optional[FakeLightRAG] = None) -> LightRAGEngine:
    return LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=fake_lr or FakeLightRAG(),
    )


def test_bug13_14_ingest_preserves_old_chunks_on_failure_and_saves_graph(tmp_path: Path):
    from tests.helpers import FakeLightRAG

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
        # Old doc ID must never be deleted on failed re-ingest; aborted new doc IDs are cleaned up.
        assert "p1_old_0" not in deleted_ids
        assert "p1_sec0_0" in deleted_ids

        # 2. Successful re-ingest must replace with new chunk and delete stale p1_old_0
        lr.fail = False
        n = eng._index_pdf_for_paper(paper, pdf, replace_existing=True)
        assert n >= 1
        assert "p1_old_0" not in eng.chunks_by_id
        assert "p1_old_0" in deleted_ids
    finally:
        eng.close()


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

    monkeypatch.delenv("TRUST_REMOTE_CODE", raising=False)
    assert Settings(_env_file=None).trust_remote_code is False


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


def test_old_style_id_ingestion_and_marker_retrieval(tmp_path: Path):
    fake = FakeLightRAG()
    engine = _build_test_engine(tmp_path, fake_lr=fake)
    try:
        dummy_pdf = tmp_path / "hep_th_9901001.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 dummy")

        engine.fetcher.enrich_citations_openalex = lambda p: p  # type: ignore[method-assign]
        engine.html_parser.fetch_and_parse = lambda *a, **kw: None  # type: ignore[method-assign]
        engine.fetcher.download_pdf = lambda p: dummy_pdf  # type: ignore[method-assign]
        engine.html_parser.fetch_and_parse = lambda *a, **kw: None  # type: ignore[method-assign]
        engine.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [  # type: ignore[method-assign]
            {
                "page": 1,
                "text": (
                    "# 1 Introduction\n"
                    "Background on string dualities.\n\n"
                    "## 2 Method\n"
                    "We evaluate the zebrafish symbolic method across all regimes."
                ),
            }
        ]

        paper = PaperMetadata(paper_id="hep-th/9901001", title="Test")
        count = engine.ingest_single_paper(paper)
        assert count >= 2
        assert set(fake.docs.keys()) == set(engine.chunks_by_id.keys())

        resp = engine.run("zebrafish method")
        assert len(resp.citations) >= 1
        assert all(c.chunk.paper_id == "hep-th/9901001" for c in resp.citations)
        assert "/" in resp.citations[0].chunk.chunk_id
    finally:
        engine.close()


def test_delete_paper_cleans_lightrag_and_sidecar(tmp_path: Path):
    fake = FakeLightRAG()
    engine = _build_test_engine(tmp_path, fake_lr=fake)
    try:
        dummy_pdf = tmp_path / "2305_14314.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 dummy")
        engine.fetcher.enrich_citations_openalex = lambda p: p  # type: ignore[method-assign]
        engine.html_parser.fetch_and_parse = lambda *a, **kw: None  # type: ignore[method-assign]
        engine.fetcher.download_pdf = lambda p: dummy_pdf  # type: ignore[method-assign]
        engine.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [  # type: ignore[method-assign]
            {"page": 1, "text": "# 1 Intro\nQLoRA uses 4-bit NormalFloat quantization."}
        ]

        paper = PaperMetadata(paper_id="2305.14314", title="QLoRA")
        engine.ingest_single_paper(paper)
        expected_ids = list(engine.chunks_by_id.keys())
        assert expected_ids

        removed = engine.delete_paper("2305.14314")
        assert removed == len(expected_ids)
        for cid in expected_ids:
            assert cid in fake.deleted
        assert engine.chunks_by_id == {}
    finally:
        engine.close()

    reloaded = _build_test_engine(tmp_path, fake_lr=FakeLightRAG())
    try:
        assert reloaded.chunks_by_id == {}
    finally:
        reloaded.close()


def test_working_dir_namespacing_by_embedder_dim(tmp_path: Path):
    engine = _build_test_engine(tmp_path)
    try:
        assert engine.working_dir.parent == tmp_path
        assert engine.working_dir.name.endswith("_64")
    finally:
        engine.close()


def test_content_list_merges_text_skips_references_and_omits_img_path():
    paper = PaperMetadata(paper_id="2401.00001", title="Multimodal Paper")
    content_list = [
        {"type": "text", "text": "1 Introduction", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "First paragraph on page one.", "page_idx": 0},
        {"type": "text", "text": "Second paragraph on page two.", "page_idx": 1},
        {
            "type": "image",
            "img_path": "/tmp/fig1.png",
            "image_caption": ["System overview diagram"],
            "page_idx": 1,
        },
        {"type": "text", "text": "References", "text_level": 1, "page_idx": 2},
        {"type": "text", "text": "[1] Author et al., 2024.", "page_idx": 2},
    ]

    chunks, tagged_items = LightRAGEngine._content_list_to_chunks_and_tagged_items(paper, content_list)

    intro_chunks = [c for c in chunks if c.section_title == "1 Introduction"]
    fig_chunks = [c for c in chunks if "(Figure)" in c.section_title]
    ref_chunks = [c for c in chunks if "References" in c.section_title]

    assert len(intro_chunks) == 1
    assert intro_chunks[0].page_numbers == [1, 2]
    assert len(fig_chunks) == 1
    assert len(ref_chunks) == 0

    img_items = [it for it in tagged_items if it.get("type") == "image"]
    assert len(img_items) == 1
    assert img_items[0]["image_caption"][0].startswith("[SOURCE_TAG:")
    assert all("Image Path" not in c.content for c in chunks)


def test_llm_model_func_raises_when_unconfigured_and_returns_empty_kw_json(tmp_path: Path):
    engine = _build_test_engine(tmp_path)
    try:
        with pytest.raises(RuntimeError):
            asyncio.run(engine._llm_model_func("extract entities"))

        kw_res = asyncio.run(engine._llm_model_func("extract keywords", keyword_extraction=True))
        assert json.loads(kw_res) == {"high_level_keywords": [], "low_level_keywords": []}
    finally:
        engine.close()


def test_vision_model_func_sends_png_data_url_and_strips_think(tmp_path: Path):
    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "<think>x</think>A chart"}}]},
        )

    vlm_llm = LLMClient(
        provider="custom",
        base_url="http://localhost:11434/v1",
        api_key="",
        model_name="qwen-vl",
        transport=httpx.MockTransport(handler),
    )
    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        llm_client=vlm_llm,
        lightrag_instance=FakeLightRAG(),
    )
    try:
        out = asyncio.run(engine._vision_model_func("describe", image_data=b"\x89PNG fakebytes"))
        assert out == "A chart"
        last_msg = captured["payload"]["messages"][-1]
        img_parts = [p for p in last_msg["content"] if p.get("type") == "image_url"]
        assert len(img_parts) == 1
        assert img_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    finally:
        engine.close()


def test_requirements_and_pyproject_include_lightrag_stack():
    root = REPO_ROOT
    req = (root / "requirements.txt").read_text(encoding="utf-8")
    pyp = (root / "pyproject.toml").read_text(encoding="utf-8")
    for pkg in ("lightrag-hku", "raganything", "numpy"):
        assert pkg in req, f"{pkg} missing from requirements.txt"
        assert pkg in pyp, f"{pkg} missing from pyproject.toml"
    assert "qdrant-client" not in pyp
    assert "rank-bm25" not in pyp


def test_captionless_image_preserved_for_vlm_and_stores_image_path(tmp_path: Path):
    paper = PaperMetadata(paper_id="2601.99999", title="Multimodal Test", authors=["A"])
    img1 = tmp_path / "fig1.png"
    img2 = tmp_path / "fig2.png"
    img1.write_bytes(b"\x89PNG")
    img2.write_bytes(b"\x89PNG")
    content_list = [
        {"type": "image", "img_path": str(img1), "image_caption": ["Fig 1: Architecture"], "page_idx": 0},
        {"type": "image", "img_path": str(img2), "image_caption": [], "page_idx": 1},
    ]
    chunks, tagged = LightRAGEngine._content_list_to_chunks_and_tagged_items(paper, content_list)
    img_chunks = [c for c in chunks if "(Figure)" in c.section_title]
    img_tagged = [it for it in tagged if it.get("type") == "image"]
    assert len(img_chunks) == 2
    assert len(img_tagged) == 2
    assert img_chunks[0].image_path == str(img1)
    assert img_chunks[1].image_path == str(img2)
    assert "fig2.png" in img_chunks[1].content


def test_async_embed_uses_embed_query_during_aquery_and_embed_documents_during_insert(tmp_path: Path):
    calls: Dict[str, int] = {"query": 0, "docs": 0}

    class SpyEmbedder:
        dimension = 4
        model_name = "spy-qwen"

        def embed_query(self, text: str):
            calls["query"] += 1
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts):
            calls["docs"] += 1
            return [[0.0, 1.0, 0.0, 0.0] for _ in texts]

    engine_holder: Dict[str, LightRAGEngine] = {}

    class QueryCallingLightRAG(FakeLightRAG):
        async def aquery(self, query: str, param: Any = None) -> str:
            await engine_holder["engine"]._async_embed([query])
            return "ctx"

    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=SpyEmbedder(),  # type: ignore[arg-type]
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        lightrag_instance=QueryCallingLightRAG(),
    )
    engine_holder["engine"] = engine
    try:
        async def _check_same_coro() -> None:
            await engine._async_embed(["doc chunk"])
            assert calls["docs"] == 1 and calls["query"] == 0

            await engine._query_raw_contexts_async(["what is X?"], active_mode="hybrid")
            assert calls["query"] == 1 and calls["docs"] == 1

            # ContextVar & active query state must be reset after query completes in the same task
            await engine._async_embed(["another doc"])
            assert calls["docs"] == 2 and calls["query"] == 1

        asyncio.run(_check_same_coro())
    finally:
        engine.close()


def test_reranker_passes_image_paths_to_qwen_reranker(tmp_path: Path):

    fig_file = tmp_path / "diagram.png"
    fig_file.write_bytes(b"\x89PNG")
    captured: Dict[str, Any] = {}

    class SpyQwenReranker:
        model_name = "Qwen/Qwen3-VL-Reranker-2B"

        def score_pairs(self, query, documents, image_paths=None):
            captured["image_paths"] = image_paths
            return [0.9 for _ in documents]

    reranker = CrossEncoderReranker(use_cross_encoder=False)
    reranker._qwen_reranker = SpyQwenReranker()
    passages = [
        RetrievedPassage(
            chunk=SectionChunk(
                chunk_id="c1",
                paper_id="p1",
                paper_title="Paper 1",
                section_title="Method (Figure)",
                page_numbers=[2],
                content="Figure on page 2 (diagram.png)",
                image_path=str(fig_file),
            )
        ),
        RetrievedPassage(
            chunk=SectionChunk(
                chunk_id="c2",
                paper_id="p1",
                paper_title="Paper 1",
                section_title="Intro",
                page_numbers=[1],
                content="Text only",
            )
        ),
    ]
    out = reranker.rerank("explain diagram", passages, top_k=2)
    assert len(out) == 2
    assert captured["image_paths"] == [str(fig_file), None]


def test_reload_storage_finalizes_and_resets_lightrag_and_rag_anything(tmp_path: Path):
    finalized = {"called": False}

    class FinalizableLightRAG(FakeLightRAG):
        async def finalize_storages(self):
            finalized["called"] = True

    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        lightrag_instance=FinalizableLightRAG(),
    )
    engine._rag_anything = object()
    try:
        # Simulate external DriveSync pull writing a new sidecar
        sidecar_payload = {
            "chunks_by_id": {
                "p_pulled_0": {
                    "chunk_id": "p_pulled_0",
                    "paper_id": "p_pulled",
                    "paper_title": "Pulled Paper",
                    "section_title": "Abstract",
                    "page_numbers": [1],
                    "content": "Fresh content from Drive",
                    "token_estimate": 5,
                }
            },
            "doc_ids_by_paper": {"p_pulled": ["p_pulled_0"]},
        }
        engine.sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        engine.sidecar_path.write_text(json.dumps(sidecar_payload), encoding="utf-8")

        # Default post-pull reload must NOT flush stale RAM over newly pulled disk files
        engine.reload_storage()
        assert finalized["called"] is False
        assert engine._lightrag is None
        assert engine._rag_anything is None
        assert "p_pulled_0" in engine.chunks_by_id

        # Explicit flush_existing=True calls finalize_storages() when requested
        engine._lightrag = FinalizableLightRAG()
        engine.reload_storage(flush_existing=True)
        assert finalized["called"] is True
        assert engine._lightrag is None
    finally:
        engine.close()


def test_storage_io_lock_held_during_lightrag_insert(tmp_path: Path):

    lock_busy_during_insert = {"blocked": False}

    class LockCheckLightRAG(FakeLightRAG):
        async def ainsert(self, texts, ids=None):
            # Try acquiring _storage_io_lock from another thread (simulating DriveSync.push)
            def _probe():
                acquired = engine._storage_io_lock.acquire(blocking=False)
                if acquired:
                    engine._storage_io_lock.release()
                lock_busy_during_insert["blocked"] = not acquired

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=2.0)

    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        lightrag_instance=LockCheckLightRAG(),
    )
    try:
        pdf_path = tmp_path / "sample.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")
        paper = PaperMetadata(paper_id="2601.77777", title="Lock Test", authors=["A"])
        pages = [{"page": 1, "text": "# Intro\nLocking test paragraph for LightRAG."}]
        engine._index_pdf_for_paper(paper=paper, pdf_path=pdf_path, preparsed_pages=pages)
        assert lock_busy_during_insert["blocked"] is True
    finally:
        engine.close()


def test_default_embedding_model_is_multilingual_and_qwen_auto_switches(monkeypatch):
    from src.models.qwen_backends import _V1_DEFAULT_EMBEDDING, _resolve_model_and_mode

    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    fresh = Settings(_env_file=None)
    assert fresh.embedding_model == "intfloat/multilingual-e5-large"
    resolved, is_mm = _resolve_model_and_mode(
        raw_name="intfloat/multilingual-e5-large",
        v1_default=_V1_DEFAULT_EMBEDDING,
        text_default="Qwen/Qwen3-Embedding-0.6B",
        vl_default="Qwen/Qwen3-VL-Embedding-2B",
        backend_setting="qwen_vl",
        multimodal=None,
        cls_name="QwenEmbedder",
    )
    assert resolved == "Qwen/Qwen3-VL-Embedding-2B" and is_mm is True


def test_default_embedding_model_supported_by_fastembed(monkeypatch):
    pytest = __import__("pytest")

    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    try:
        from fastembed import TextEmbedding
    except ImportError:
        pytest.skip("fastembed is not installed in this offline test environment")

    supported = {m["model"] for m in TextEmbedding.list_supported_models()}
    default_model = Settings(_env_file=None).embedding_model
    assert default_model in supported, f"Default model '{default_model}' is not supported by fastembed"


def test_fastembedder_applies_e5_prefixes_and_fails_loud_on_unsupported(monkeypatch):
    import numpy as np

    from src.indexing import vector_store as vs

    recorded = {"embed": [], "query": []}

    class FakeTextEmbedding:
        def embed(self, texts):
            recorded["embed"].extend(list(texts))
            return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]

        def query_embed(self, text):
            recorded["query"].append(text)
            return iter([np.array([0.0, 1.0], dtype=np.float32)])

    fe = vs.FastEmbedder.__new__(vs.FastEmbedder)
    fe.model_name = "intfloat/multilingual-e5-large"
    fe._is_e5 = vs.FastEmbedder._is_e5_model(fe.model_name)
    fe.model = FakeTextEmbedding()
    fe._dim = 2

    fe.embed_documents(["hello world", "passage: already prefixed"])
    fe.embed_query("tìm kiếm tiếng Việt")
    assert recorded["embed"] == ["passage: hello world", "passage: already prefixed"]
    assert recorded["query"] == ["query: tìm kiếm tiếng Việt"]

    # Unsupported model must fail loudly (ValueError), never silently fall back to HashingEmbedder
    def _bad_fastembed(model_name):
        raise ValueError(f"Model {model_name} is not supported in TextEmbedding")

    monkeypatch.setattr(vs, "FastEmbedder", _bad_fastembed)
    monkeypatch.setattr(vs.settings, "embedding_backend", "fastembed")
    monkeypatch.setattr(vs.settings, "embedding_model", "nonexistent/bad-model")
    import pytest as _pt
    with _pt.raises(ValueError, match="Unsupported FastEmbed model"):
        vs.get_default_embedder(in_memory=False)


def test_chunker_tracks_exact_per_chunk_page_numbers():

    chunker = SectionAwareChunker(max_chars=120, overlap_chars=0)
    paper = PaperMetadata(paper_id="2602.00001", title="Page Test", authors=["A"])
    pages_data = [
        {"page": 1, "text": "# 1 Method\n" + ("Alpha paragraph on page one. " * 3)},
        {"page": 2, "text": "Beta paragraph on page two. " * 3},
        {"page": 3, "text": "Gamma paragraph on page three. " * 3},
    ]
    chunks = chunker.chunk_paper(paper, pages_data)
    assert len(chunks) == 3
    assert chunks[0].page_numbers == [1]
    assert chunks[1].page_numbers == [2]
    assert chunks[2].page_numbers == [3]


def test_retrieved_passage_uses_honest_scores_and_no_dead_retrieve_evidence():
    from src.agent.workflow import passage_to_dict
    from src.models.schemas import RetrievedPassage

    assert not hasattr(AgentNodes, "retrieve_evidence")
    p = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="c1",
            paper_id="p1",
            paper_title="T",
            section_title="Intro",
            page_numbers=[1],
            content="Body",
        ),
        retrieval_score=0.42,
        rerank_score=0.88,
    )
    d = passage_to_dict(p)
    assert "dense_score" not in d and "sparse_score" not in d
    assert d["retrieval_score"] == 0.42 and d["rerank_score"] == 0.88


def test_upload_and_ingest_return_503_when_lightrag_missing(monkeypatch):


    def _raise_import(*args, **kwargs):
        raise ImportError("LightRAG engine requires 'lightrag-hku'.")

    monkeypatch.setattr(srv.lightrag_engine, "ingest_local_pdf", _raise_import)
    monkeypatch.setattr(srv.lightrag_engine, "ingest_topic", _raise_import)
    monkeypatch.setattr(srv.lightrag_engine, "run", _raise_import)

    client = TestClient(srv.app)
    r_up = client.post("/api/upload", files={"file": ("demo.pdf", b"%PDF-1.4\nbody", "application/pdf")})
    assert r_up.status_code == 503 and "lightrag-hku" in r_up.json()["detail"]

    r_ing = client.post("/api/ingest", json={"query": "transformers", "max_papers": 1})
    assert r_ing.status_code == 503 and "lightrag-hku" in r_ing.json()["detail"]

    r_ask = client.post("/api/ask", json={"question": "test?"})
    assert r_ask.status_code == 503 and "lightrag-hku" in r_ask.json()["detail"]


def test_verify_doc_status_rejects_enum_failed_status(tmp_path: Path):
    """LightRAG's DocStatus is a str-Enum whose str() is 'DocStatus.FAILED'; it must still count as failed."""
    from enum import Enum

    class DocStatus(str, Enum):  # mirrors lightrag.base.DocStatus  # noqa: UP042 - StrEnum.__str__ would hide the bug being tested
        PROCESSED = "processed"
        FAILED = "failed"

    deleted: List[str] = []

    class _Status:
        def __init__(self, value):
            self.value = value

        async def get_by_ids(self, ids):
            return [{"status": self.value} for _ in ids]

    class _LR:
        def __init__(self, value):
            self.doc_status = _Status(value)

        async def adelete_by_doc_id(self, did):
            deleted.append(did)

    engine = _build_test_engine(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="failed to index 1/1"):
            asyncio.run(engine._verify_doc_status_async(_LR(DocStatus.FAILED), ["d1"], "p1", set()))
        assert deleted == ["d1"]
        asyncio.run(engine._verify_doc_status_async(_LR(DocStatus.PROCESSED), ["d2"], "p2", set()))
        assert deleted == ["d1"]
    finally:
        engine.close()


def test_shared_loop_across_notebooks_and_distinct_workspace(tmp_path: Path, monkeypatch):
    """Multiple LightRAGEngine instances share one event loop and pass distinct workspaces to LightRAG."""
    seen_lr_kwargs: List[Dict[str, Any]] = []

    class FakeLightRAG:
        def __init__(self, working_dir: str, llm_model_func=None, embedding_func=None, workspace: str = "", default_llm_timeout: int = 180, **kw):
            seen_lr_kwargs.append({
                "working_dir": working_dir,
                "workspace": workspace,
                "default_llm_timeout": default_llm_timeout,
            })

        async def initialize_storages(self):
            return None

        async def finalize_storages(self):
            return None

    import sys
    fake_mod = SimpleNamespace(LightRAG=FakeLightRAG, QueryParam=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "lightrag", fake_mod)
    monkeypatch.setitem(sys.modules, "lightrag.kg", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lightrag.kg.shared_storage", SimpleNamespace(initialize_pipeline_status=lambda: asyncio.sleep(0)))

    monkeypatch.setattr(settings, "lightrag_llm_timeout", 0)
    e_def = LightRAGEngine(
        working_dir=tmp_path / "def",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "def_g.json"),
        llm_client=LLMClient(provider="ollama", model_name="qwen3:4b", base_url="http://127.0.0.1:11434/v1"),
        workspace="",
    )
    e_nb = LightRAGEngine(
        working_dir=tmp_path / "nb",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "nb_g.json"),
        llm_client=LLMClient(provider="ollama", model_name="qwen3:4b", base_url="http://127.0.0.1:11434/v1"),
        workspace="nb_robotics",
    )
    try:
        assert e_def._loop_runner is _SHARED_LOOP_RUNNER
        assert e_nb._loop_runner is _SHARED_LOOP_RUNNER

        e_def._loop_runner.run(e_def._ensure_backends_async())
        e_nb._loop_runner.run(e_nb._ensure_backends_async())

        assert len(seen_lr_kwargs) == 2
        assert seen_lr_kwargs[0]["workspace"] == ""
        assert seen_lr_kwargs[1]["workspace"] == "nb_robotics"
        # Local Ollama raises default_llm_timeout to 600s (1200s worker timeout)
        assert seen_lr_kwargs[0]["default_llm_timeout"] == 600
    finally:
        e_def.close()
        e_nb.close()


def test_vlm_client_mime_detection_dns_guard_and_400_retry(tmp_path: Path, monkeypatch):
    """VLM client inspects magic bytes, catches DNS failure, and retries without `think` on HTTP 400."""
    webp_bytes = b"RIFF\x10\x00\x00\x00WEBPVP8 "
    mime_webp = detect_image_mime_and_b64(webp_bytes)
    assert mime_webp is not None and mime_webp[0] == "image/webp"

    bad_jpg = tmp_path / "broken.jpg"
    bad_jpg.write_bytes(b"<!DOCTYPE html>not-an-image")
    monkeypatch.setattr(settings, "parsed_md_dir", tmp_path)
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    assert detect_image_mime_and_b64(str(bad_jpg)) is None

    # DNS/resolution error returns "" cleanly before any HTTP network attempt
    bad_vlm = LLMClient(provider="custom", api_key="k", model_name="llava", base_url="https://vlm.example.com/v1")

    async def _noop_text(*a, **kw):
        return ""

    called_http = {"count": 0}

    def _fail_transport(request: httpx.Request) -> httpx.Response:
        called_http["count"] += 1
        raise AssertionError(f"Unexpected outbound HTTP call to {request.url}")

    with monkeypatch.context() as mp:
        mp.setattr(LLMClient, "resolve_endpoint_url", lambda self, **kw: (_ for _ in ()).throw(ValueError("DNS resolution failed")))

        async def _run_dns_case():
            async with httpx.AsyncClient(transport=httpx.MockTransport(_fail_transport)) as client:
                return await execute_vision_call(
                    prompt="describe",
                    system_prompt=None,
                    history_messages=None,
                    image_data=webp_bytes,
                    messages=None,
                    active_llm=bad_vlm,
                    text_fallback=_noop_text,
                    http_client=client,
                )

        res_dns = asyncio.run(_run_dns_case())
    assert res_dns == ""
    assert called_http["count"] == 0

    # HTTP 400 with `think: false` retries once without `think`
    seen: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "unknown field: think"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Figure shows loss curve."}}]})

    monkeypatch.setattr(settings, "vlm_base_url", "")
    monkeypatch.setattr(settings, "vlm_model", "")
    ollama_vlm = LLMClient(
        provider="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model_name="qwen2.5vl:3b",
        reasoning_effort="off",
        transport=httpx.MockTransport(_handler),
    )
    out = asyncio.run(
        execute_vision_call(
            prompt="describe",
            system_prompt=None,
            history_messages=None,
            image_data=webp_bytes,
            messages=None,
            active_llm=ollama_vlm,
            text_fallback=_noop_text,
        )
    )
    assert out == "Figure shows loss curve."
    assert len(seen) == 2 and "think" in seen[0] and "think" not in seen[1]


def test_lightrag_reindex_provenance_rollback_and_delete_guards(tmp_path: Path, monkeypatch):
    """LightRAG keeps chunk_id stable across revisions, commits sidecar before delete, and rolls back on graph save error."""

    class _FakeDocStatus:
        def __init__(self, statuses):
            self._statuses = statuses

        async def get_by_ids(self, ids):
            return {i: {"status": self._statuses.get(i, "processed")} for i in ids}

    class _TrackingLightRAG:
        def __init__(self):
            self.docs: Dict[str, str] = {}
            self.deleted: List[str] = []
            self.doc_status = _FakeDocStatus({})

        async def ainsert(self, texts, ids=None):
            for tid, txt in zip(ids or [], texts, strict=False):
                self.docs[tid] = txt

        async def adelete_by_doc_id(self, doc_id):
            self.deleted.append(doc_id)
            self.docs.pop(doc_id, None)
            return {"status": "success"}

        async def aquery(self, query, param=None):
            return "-----Document Chunks-----\n" + "\n\n".join(self.docs.values())

    lr = _TrackingLightRAG()
    cg = CitationGraphStore(graph_path=tmp_path / "g.json")
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=lr,
    )
    try:
        pdf1 = tmp_path / "doc.pdf"
        pdf1.write_bytes(b"%PDF-1.4\n")
        eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# 1 Method\nOriginal content."}]  # type: ignore[method-assign]
        eng.ingest_local_pdf(pdf1, title="Doc")
        orig_doc_ids = list(eng._sidecar.doc_ids_by_paper["doc"])

        # Re-ingest revised text: backend gets _rREV ID, provenance marker keeps original chunk_id!
        eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# 1 Method\nUpdated content."}]  # type: ignore[method-assign]
        eng.ingest_local_pdf(pdf1, title="Doc", force=True)
        rev_doc_ids = eng._sidecar.doc_ids_by_paper["doc"]
        assert any("_r" in d for d in rev_doc_ids)
        # Stored backend text keeps logical chunk_id without _r suffix
        rev_key = [d for d in rev_doc_ids if "_r" in d][0]
        assert f"chunk_id: {orig_doc_ids[0]}]" in lr.docs[rev_key]

        # Atomic rollback when citation_graph.save() raises
        pre_snap = dict(eng.chunks_by_id)
        pdf2 = tmp_path / "fail_graph.pdf"
        pdf2.write_bytes(b"%PDF-1.4\n")
        eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# 1 Method\nShould roll back."}]  # type: ignore[method-assign]
        orig_save = cg.save
        monkeypatch.setattr(cg, "save", lambda: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            eng.ingest_local_pdf(pdf2, title="Fail Graph")
        assert set(eng.chunks_by_id.keys()) == set(pre_snap.keys())
        assert "fail_graph" not in cg.get_ingested_paper_ids()
        monkeypatch.setattr(cg, "save", orig_save)

        # Disk KV store present + missing adelete_by_doc_id refuses to silently drop sidecar
        eng.working_dir.mkdir(parents=True, exist_ok=True)
        (eng.working_dir / "kv_store_full_docs.json").write_text("{}", encoding="utf-8")
        eng._lightrag = object()
        with pytest.raises(RuntimeError, match="adelete_by_doc_id"):
            eng.delete_paper("doc")
        assert "doc" in eng._sidecar.doc_ids_by_paper

        # Stale targets are retained in pending_deletions if backend lacks adelete_by_doc_id
        eng._sidecar.set_pending_deletions([])
        failed = eng._cleanup_stale_paper_ids(["old_stale_1"])
        assert failed == ["old_stale_1"]
        assert eng._sidecar.pending_deletions == ["old_stale_1"]
    finally:
        eng.close()


def test_v19_lightrag_reindex_deletes_old_doc_defers_cleanup_and_scopes_images(tmp_path: Path, monkeypatch):
    """Major #7 & #8 + Minor #15: re-index deletes original backend doc, defers deletion until save(), and isolates image cleanup."""

    class _TrackingLightRAG:
        def __init__(self) -> None:
            self.docs: Dict[str, str] = {}
            self.deleted: List[str] = []

        async def ainsert(self, texts, ids=None):
            if isinstance(texts, str):
                texts = [texts]
            for idx, txt in enumerate(texts):
                did = ids[idx] if ids and idx < len(ids) else hashlib.sha256(txt.encode()).hexdigest()[:12]
                self.docs[did] = txt

        async def adelete_by_doc_id(self, doc_id: str):
            self.deleted.append(doc_id)
            self.docs.pop(doc_id, None)
            return {"status": "success"}

    lr = _TrackingLightRAG()
    cg = CitationGraphStore(graph_path=tmp_path / "g.json")
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=lr,
    )
    try:
        # Major #7: text re-index deletes ORIGINAL backend doc ID when inserting _rREV replacement
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# 1 Method\nVersion 1"}]  # type: ignore[method-assign]
        eng.ingest_local_pdf(pdf, title="Paper V1")
        orig_doc_ids = list(eng._sidecar.doc_ids_by_paper["paper"])
        assert orig_doc_ids and orig_doc_ids[0] in lr.docs

        eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# 1 Method\nVersion 2"}]  # type: ignore[method-assign]
        eng.ingest_local_pdf(pdf, title="Paper V2", force=True)
        rev_doc_ids = eng._sidecar.doc_ids_by_paper["paper"]
        assert any("_r" in d for d in rev_doc_ids)
        assert orig_doc_ids[0] in lr.deleted
        assert orig_doc_ids[0] not in lr.docs

        # Major #8: if citation_graph.save() raises on re-index, original backend doc stays intact!
        lr.deleted.clear()
        live_before = list(eng._sidecar.doc_ids_by_paper["paper"])
        assert live_before and live_before[0] in lr.docs
        eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# 1 Method\nVersion 3 fails save"}]  # type: ignore[method-assign]
        orig_save = cg.save
        monkeypatch.setattr(cg, "save", lambda: (_ for _ in ()).throw(OSError("graph disk full")))
        with pytest.raises(OSError, match="graph disk full"):
            eng.ingest_local_pdf(pdf, title="Paper V3", force=True)
        monkeypatch.setattr(cg, "save", orig_save)
        for did in live_before:
            assert did not in lr.deleted
            assert did in lr.docs
        assert eng._sidecar.doc_ids_by_paper["paper"] == live_before

        # Minor #15: HTML image cleanup never deletes another worker's concurrent images_* dir
        monkeypatch.setattr(settings, "parsed_md_dir", tmp_path / "parsed_md")
        monkeypatch.setattr(settings, "arxiv_prefer_html", True)
        p_meta = PaperMetadata(
            paper_id="2401.99999",
            title="Concurrent HTML",
            authors=["A"],
            abstract="Abs",
        )
        html_out_dir = settings.parsed_md_dir / "2401.99999"
        worker_other_dir = html_out_dir / "images_otherworker"
        worker_other_dir.mkdir(parents=True, exist_ok=True)
        (worker_other_dir / "fig1.png").write_bytes(b"png")

        fail_dir = html_out_dir / "images_failed"
        fail_dir.mkdir(parents=True, exist_ok=True)
        fail_img = fail_dir / "fig.png"
        fail_img.write_bytes(b"png")

        monkeypatch.setattr(
            eng.html_parser,
            "fetch_and_parse",
            lambda *a, **kw: [
                {"type": "image", "img_path": str(fail_img), "image_caption": ["cap"]},
                {"type": "text", "text": "Paragraph content", "text_level": 1},
            ],
        )
        monkeypatch.setattr(cg, "save", lambda: (_ for _ in ()).throw(RuntimeError("boom save")))
        with pytest.raises(RuntimeError, match="boom save"):
            eng.ingest_single_paper(p_meta, force=True)
        assert not fail_dir.exists()
        assert worker_other_dir.exists()
    finally:
        eng.close()


def test_mid_batch_ainsert_failure_cleans_prior_batches_and_queues_failed_deletes(tmp_path: Path):
    """Local Ollama batch_size=3: if batch 2 raises, batch 1 docs are deleted (or queued in pending_deletions)."""
    inserted: List[str] = []
    deleted: List[str] = []

    class _BatchFailLR:
        def __init__(self) -> None:
            self.calls = 0

        async def ainsert(self, texts, ids=None):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("batch 2 crashed")
            inserted.extend(ids or [])

        async def adelete_by_doc_id(self, did: str):
            deleted.append(did)
            if did.endswith("_1"):
                raise RuntimeError("delete temporarily down")
            return {"status": "success"}

    lr = _BatchFailLR()
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr_batch",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        llm_client=LLMClient(provider="ollama", base_url="http://127.0.0.1:11434/v1", model_name="qwen3:4b"),
        lightrag_instance=lr,
    )
    try:
        paper = PaperMetadata(paper_id="2501.00001", title="Batch Test")
        chunks = [
            SectionChunk(
                chunk_id=f"c_{i}",
                paper_id=paper.paper_id,
                paper_title=paper.title,
                section_title=f"Sec {i}",
                page_numbers=[i + 1],
                content=f"Chunk body {i}",
            )
            for i in range(6)
        ]
        with pytest.raises(RuntimeError, match="batch 2 crashed"):
            asyncio.run(eng._insert_chunks_lightrag_async(paper, chunks))

        assert inserted == ["c_0", "c_1", "c_2"]
        # Both batch 1 and attempted batch 2 IDs must be cleaned up
        assert deleted == ["c_0", "c_1", "c_2", "c_3", "c_4", "c_5"]
        assert eng._sidecar.pending_deletions == ["c_1"]
    finally:
        eng.close()


def test_parent_child_retrieval_backfills_distinct_parents(tmp_path: Path, monkeypatch):
    """1 matched parent with 5 children + 4 other parents in sidecar must return rerank_top_k (5) distinct parents."""
    monkeypatch.setattr(settings, "rerank_top_k", 5)
    monkeypatch.setattr(settings, "llm_max_context_passages", 6)

    eng = _build_test_engine(tmp_path)
    try:
        # Parent 0 has 5 children; parents 1..4 each have 1 child
        for ci in range(5):
            cid = f"p0_c{ci}"
            eng.chunks_by_id[cid] = SectionChunk(
                chunk_id=cid,
                paper_id="paper0",
                paper_title="Alpha Paper",
                section_title="Method",
                parent_id="p0_parent",
                page_numbers=[ci + 1],
                content=f"Alpha transformer attention detail {ci}",
            )
        eng.parents_by_id["p0_parent"] = "Full alpha transformer attention parent passage."

        for pi in range(1, 5):
            cid = f"p{pi}_c0"
            eng.chunks_by_id[cid] = SectionChunk(
                chunk_id=cid,
                paper_id=f"paper{pi}",
                paper_title=f"Paper {pi}",
                section_title="Results",
                parent_id=f"p{pi}_parent",
                page_numbers=[1],
                content=f"Paper {pi} transformer attention benchmark results",
            )
            eng.parents_by_id[f"p{pi}_parent"] = f"Full parent passage for paper {pi}."

        raw_ctx = ["-----Document Chunks-----\n[SOURCE_TAG: [paper0: Method, p.1] | Title: Alpha | chunk_id: p0_parent]"]
        passages, _, _ = eng._reconstruct_passages_and_kg(
            question="transformer attention benchmark",
            sub_queries=["transformer attention benchmark"],
            raw_contexts=raw_ctx,
        )
        assert len(passages) == 5
        assert {p.chunk.paper_id for p in passages} == {"paper0", "paper1", "paper2", "paper3", "paper4"}
    finally:
        eng.close()


def test_vlm_client_detect_image_and_gemini_multimodal_parts(tmp_path: Path, monkeypatch):
    """detect_image_mime_and_b64 rejects missing paths/malformed data URIs, decodes raw base64 PNG; Gemini handles image parts & thinkingBudget retry."""
    import base64

    missing = tmp_path / "does_not_exist.png"
    assert detect_image_mime_and_b64(str(missing)) is None
    assert detect_image_mime_and_b64(missing) is None
    assert detect_image_mime_and_b64("data:image/png;notbase64") is None
    assert detect_image_mime_and_b64("data:image/png;base64,!!!invalid!!!") is None

    # Valid raw base64 PNG gets image/png MIME type
    png_raw = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    png_b64 = base64.b64encode(png_raw).decode("ascii")
    res_b64 = detect_image_mime_and_b64(png_b64)
    assert res_b64 is not None and res_b64[0] == "image/png"

    # Gemini native execute_vision_call handles image_url (dict & str), image, input_image, list system prompt, and thinkingBudget=0 retry
    seen_payloads: List[Dict[str, Any]] = []

    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "thinkingConfig" in body.get("generationConfig", {}):
            return httpx.Response(400, json={"error": "thinkingBudget unsupported"})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Gemini vision OK"}]}}]},
        )

    monkeypatch.setattr(settings, "vlm_base_url", "")
    monkeypatch.setattr(settings, "vlm_model", "")
    gemini_llm = LLMClient(
        provider="gemini",
        api_key="AIza-test",
        model_name="gemini-2.5-flash",
        reasoning_effort="off",
        transport=httpx.MockTransport(_gemini_handler),
    )

    async def _noop_text(*a, **kw):
        return ""

    data_url = f"data:image/png;base64,{png_b64}"
    out = asyncio.run(
        execute_vision_call(
            prompt="",
            system_prompt=None,
            history_messages=None,
            image_data=None,
            messages=[
                {"role": "system", "content": [{"type": "text", "text": "Be precise."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze figures"},
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "image", "image": png_b64},
                        {"type": "input_image", "url": data_url},
                    ],
                },
            ],
            active_llm=gemini_llm,
            text_fallback=_noop_text,
        )
    )
    assert out == "Gemini vision OK"
    assert len(seen_payloads) == 2
    assert seen_payloads[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert "thinkingConfig" not in seen_payloads[1]["generationConfig"]
    assert seen_payloads[0]["systemInstruction"]["parts"][0]["text"] == "Be precise."
    inline_parts = [p for p in seen_payloads[0]["contents"][0]["parts"] if "inline_data" in p]
    assert len(inline_parts) == 3
    assert all(p["inline_data"]["mime_type"] == "image/png" for p in inline_parts)
