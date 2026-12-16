import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest

from src.agent.nodes import LLMClient
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.models.schemas import PaperMetadata, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker


class FakeLightRAG:
    """In-memory LightRAG double for unit testing without lightrag-hku or torch."""

    def __init__(self) -> None:
        self.docs: Dict[str, str] = {}
        self.deleted: List[str] = []

    async def ainsert(self, texts: Any, ids: Optional[List[str]] = None) -> None:
        text_list = [texts] if isinstance(texts, str) else list(texts)
        if ids is None:
            ids = [f"doc_{len(self.docs) + i}" for i in range(len(text_list))]
        for doc_id, text in zip(ids, text_list, strict=False):
            self.docs[str(doc_id)] = str(text)

    async def aquery(self, query: str, param: Any = None) -> str:
        q_words = {w.strip(".,?!:;()[]\"'") for w in query.lower().split() if w.strip()}
        matched = [
            text
            for text in self.docs.values()
            if q_words & {w.strip(".,?!:;()[]\"'") for w in text.lower().split() if w.strip()}
        ]
        return "-----Document Chunks-----\n" + "\n".join(matched)

    async def adelete_by_doc_id(self, doc_id: str) -> None:
        self.deleted.append(doc_id)
        self.docs.pop(doc_id, None)


def _build_test_engine(tmp_path: Path, fake_lr: Optional[FakeLightRAG] = None) -> LightRAGEngine:
    return LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=fake_lr or FakeLightRAG(),
    )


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
    root = Path(__file__).resolve().parent.parent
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
    from src.models.schemas import RetrievedPassage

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
    import threading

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
    from src.config import Settings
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
    from src.config import Settings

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
    from src.ingestion.chunker import SectionAwareChunker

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
    from src.agent.nodes import AgentNodes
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
    from fastapi.testclient import TestClient

    import app.server as srv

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
