import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx
import pytest
from qdrant_client import QdrantClient

from src.agent.nodes import LLMClient
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder, HybridVectorStore
from src.ingestion.pipeline import IngestionPipeline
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
        for doc_id, text in zip(ids, text_list):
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
        engine.fetcher.download_pdf = lambda p: dummy_pdf  # type: ignore[method-assign]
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


def test_pipeline_delete_paper_no_settings_nameerror(tmp_path: Path):
    pipeline = IngestionPipeline(
        vector_store=HybridVectorStore(
            embedder=HashingEmbedder(64),
            collection_name="t",
            in_memory=True,
        ),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
    )
    assert pipeline.delete_paper("nonexistent_paper_xyz") == 0


def test_qdrant_dimension_mismatch_auto_migration():
    shared_client = QdrantClient(":memory:")
    store1 = HybridVectorStore(
        embedder=HashingEmbedder(dimension=64),
        collection_name="mig",
        in_memory=True,
        client=shared_client,
    )
    store1.index_chunks(
        [
            SectionChunk(
                chunk_id="p1_sec1_0",
                paper_id="p1",
                paper_title="Paper One",
                section_title="1 Intro",
                page_numbers=[1],
                content="Graph retrieval augments language models with structured entities.",
            ),
            SectionChunk(
                chunk_id="p2_sec1_0",
                paper_id="p2",
                paper_title="Paper Two",
                section_title="2 Method",
                page_numbers=[2],
                content="Multimodal embeddings align charts and text in vector space.",
            ),
        ]
    )

    store2 = HybridVectorStore(
        embedder=HashingEmbedder(dimension=128),
        collection_name="mig",
        in_memory=True,
        client=shared_client,
    )
    assert store2.collection_name == "mig_d128"
    assert len(store2.chunks_by_id) == 2
    assert len(store2.hybrid_search("structured entities")) > 0
