from pathlib import Path

from src.agent.nodes import LLMClient
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.chunker import SectionAwareChunker
from src.models.schemas import PaperMetadata
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker


def test_hierarchical_breadcrumbs_and_parent_child_chunking():
    paper = PaperMetadata(
        paper_id="2401.08740",
        title="Scalable Interpolant Transformers",
        abstract="Short abstract.",
    )
    long_para_a = " ".join(f"alpha_sentence_{i} explains velocity field training." for i in range(22))
    long_para_b = " ".join(f"beta_sentence_{i} explains stochastic interpolant sampling." for i in range(22))
    pages_data = [
        {
            "page": 1,
            "text": (
                "# 1 Introduction\nOverview paragraph.\n\n"
                "## 2 Method\nHigh-level method overview.\n\n"
                "### 2.1 Training Objective\n" + long_para_a + "\n\n" + long_para_b
            ),
        },
        {
            "page": 2,
            "text": "# 3 Experiments\nImageNet FID results.\n\n# References\n## 3.1 Ignored Ref Sub\n[1] Doe 2023.",
        },
    ]

    chunker = SectionAwareChunker(
        chunking_mode="parent_child",
        parent_max_chars=3000,
        child_max_chars=900,
        overlap_chars=120,
    )
    chunks, parents = chunker.chunk_paper_with_parents(paper, pages_data)

    # Top-level sections are siblings; subsection 2.1 nests under 2 Method
    titles = [c.section_title for c in chunks]
    assert "1 Introduction" in titles
    assert "2 Method" in titles
    assert "2 Method > 2.1 Training Objective" in titles
    assert "3 Experiments" in titles
    assert not any("References" in t or "Ignored Ref Sub" in t for t in titles)

    # Long subsection 2.1 splits into multiple <=900-char child chunks sharing a parent_id
    sub_chunks = [c for c in chunks if c.section_title == "2 Method > 2.1 Training Objective"]
    assert len(sub_chunks) >= 2
    assert all(c.section_path == ["2 Method", "2.1 Training Objective"] for c in sub_chunks)
    parent_ids = {c.parent_id for c in sub_chunks}
    assert len(parent_ids) == 1
    pid = next(iter(parent_ids))
    assert pid is not None and pid in parents
    assert "alpha_sentence_0" in parents[pid] and "beta_sentence_21" in parents[pid]
    assert all(len(c.content) <= 920 for c in sub_chunks)


def test_lightrag_parent_child_reduces_llm_docs_and_expands_on_retrieval(tmp_path: Path):
    class _FakeLightRAG:
        def __init__(self):
            self.docs = {}

        async def ainsert(self, texts, ids=None):
            for tid, txt in zip(ids or [], texts, strict=False):
                self.docs[tid] = txt

        async def aquery(self, query, param=None):
            # Return the parent doc containing the provenance marker
            return "\n\n".join(self.docs.values())

    long_text_1 = " ".join(f"velocity_term_{i} in flow matching." for i in range(40))
    long_text_2 = " ".join(f"diffusion_term_{i} in score matching." for i in range(40))
    other_text = " ".join(f"baseline_metric_{i} in ablation tables." for i in range(25))
    content_list = [
        {"type": "text", "text": "2 Method", "text_level": 2, "page_idx": 0},
        {"type": "text", "text": "2.1 Stochastic Interpolants", "text_level": 3, "page_idx": 0},
        {"type": "text", "text": long_text_1, "page_idx": 0},
        {"type": "text", "text": long_text_2, "page_idx": 1},
        {"type": "text", "text": "3 Experiments", "text_level": 2, "page_idx": 2},
        {"type": "text", "text": other_text, "page_idx": 2},
    ]

    paper = PaperMetadata(paper_id="2401.08740", title="SiT Paper", abstract="SiT abstract.")
    fake_lr = _FakeLightRAG()
    engine = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=fake_lr,
        chunker=SectionAwareChunker(chunking_mode="parent_child", parent_max_chars=3000, child_max_chars=800, overlap_chars=100),
    )
    try:
        n_chunks = engine._index_content_list_for_paper(paper, content_list, source_label="https://arxiv.org/html/2401.08740")
        # Multiple child chunks stored in sidecar, but grouped into 2 parent docs (+1 abstract) in LightRAG!
        assert n_chunks >= 4
        assert len(engine.parents_by_id) == 2
        assert len(fake_lr.docs) == 3  # Abstract + 2 Parent docs

        # Sidecar persists parents_by_id across reload
        engine.reload_storage(flush_existing=False)
        assert len(engine.parents_by_id) == 2
        engine._lightrag = fake_lr

        # Retrieval resolves parent_id -> reranks children -> deduplicates siblings -> ranks matching parent first
        resp = engine.run("velocity_term_5 and diffusion_term_10")
        assert resp.citations
        assert resp.citations[0].chunk.section_title == "2 Method > 2.1 Stochastic Interpolants"
        method_passages = [p for p in resp.citations if "2.1 Stochastic Interpolants" in p.chunk.section_title]
        assert len(method_passages) == 1  # siblings deduplicated into 1 parent passage
        assert "velocity_term_0" in method_passages[0].chunk.content
        assert "diffusion_term_39" in method_passages[0].chunk.content
    finally:
        engine.close()
