import hashlib
import logging
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import server as srv
from cli import _resolve_existing_arxiv_id_for_pdf
from src.agent.nodes import (
    LLMClient,
    extract_citation_ids,
    normalize_arxiv_citation_id,
)
from src.config import settings
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.arxiv_html_parser import ArxivHTMLParser, _LatexmlContentParser, is_arxiv_paper_id
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import allocate_local_paper_ids, cleanup_paper_disk_files
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk, SynthesisResponse
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.rag_engines.sidecar_store import content_list_to_parent_child_items
from src.retrieval.reranker import CrossEncoderReranker

SAMPLE_ARXIV_HTML = r"""<!DOCTYPE html>
<html>
<head><title>Sample Paper</title></head>
<body>
<nav class="ltx_page_navbar">Navigation</nav>
<article class="ltx_document">
  <h1 class="ltx_title ltx_title_document">Sample Paper Title</h1>
  <section class="ltx_section">
    <h2 class="ltx_title ltx_title_section">1 Introduction</h2>
    <p class="ltx_p">We introduce a fast method with complexity <math alttext="O(n \log n)"><mi>O</mi></math> for graph retrieval.</p>
    <p class="ltx_p">Our experiments confirm significant speedups over PDF OCR baselines across diverse benchmarks.</p>
  </section>
  <section class="ltx_section">
    <h2 class="ltx_title ltx_title_section">2 Method</h2>
    <p class="ltx_p">The objective minimizes the contrastive loss defined below.</p>
    <table class="ltx_equation"><tr><td><math alttext="\mathcal{L} = -\log \frac{e^{s_+}}{e^{s_+} + e^{s_-}}"></math></td></tr></table>
    <figure class="ltx_table">
      <figcaption class="ltx_caption">Table 1: Benchmark results.</figcaption>
      <table class="ltx_tabular">
        <tr><th>Model</th><th>F1</th></tr>
        <tr><td>Baseline</td><td>78.4</td></tr>
        <tr><td>Ours</td><td>86.2</td></tr>
      </table>
    </figure>
    <figure class="ltx_figure">
      <img src="x1.png" alt="Architecture" />
      <figcaption class="ltx_caption">Figure 1: System architecture overview.</figcaption>
    </figure>
  </section>
  <section class="ltx_bibliography">
    <h2 class="ltx_title">References</h2>
    <p class="ltx_p">Should be skipped completely.</p>
  </section>
</article>
</body>
</html>
"""


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_b02_arxiv_html_parser_void_tags_and_div_caption():
    """B02: Void tags (<br>, <img>, <input>) in skipped/equation blocks and <div class='ltx_caption'> must not corrupt parsing."""
    html = """<article>
      <div class="ltx_authors">Author A<br>Author B<img src="logo.png"/><input type="hidden"/></div>
      <nav class="ltx_page_navbar"><hr/>Nav</nav>
      <h2>1 Introduction</h2>
      <p>Paragraph 1 preserved.</p>
      <table class="ltx_equation"><tr><td><br/><math alttext="E = mc^2"></math></td></tr></table>
      <p>Paragraph 2 preserved.</p>
      <figure class="ltx_table">
        <div class="ltx_caption">Table 1: Benchmark scores.</div>
        <table><tr><th>Model</th><th>Acc</th></tr><tr><td>Ours</td><td>95.1</td></tr></table>
      </figure>
      <p>Paragraph 3 preserved.</p>
    </article>"""
    blocks = ArxivHTMLParser().parse_html(html, download_images=False)
    texts = [b["text"] for b in blocks if b.get("type") == "text" and not b.get("text_level")]
    assert len(texts) == 3
    assert any("Paragraph 3 preserved." in t for t in texts)
    tables = [b for b in blocks if b.get("type") == "table"]
    assert len(tables) == 1
    assert tables[0]["table_caption"] == ["Table 1: Benchmark scores."]
    assert "| Model | Acc |" in tables[0]["table_body"]
    assert "| Ours | 95.1 |" in tables[0]["table_body"]


def test_b03_b11_chunker_appendix_conclusion_and_multipage_parent_child():
    """B03 & B11a: Unnumbered Appendix/Conclusion after numbered sections stay top-level, and multi-page child pages are exact."""
    paper = PaperMetadata(paper_id="2401.00001", title="Test Paper")
    p1 = " ".join(f"page1_sentence_{i}." for i in range(45))
    p2 = " ".join(f"page2_sentence_{i}." for i in range(45))
    pages = [
        {
            "page": 1,
            "text": "## 1 Introduction\nIntro text.\n\n## 5 Experiments\n" + p1,
        },
        {
            "page": 2,
            "text": p2 + "\n\n## Conclusion\nFinal remarks.\n\n## 6 References\n[1] Doe 2024.\n\n## Appendix A\nCrucial appendix proof.",
        },
    ]
    chunker = SectionAwareChunker(
        chunking_mode="parent_child",
        parent_max_chars=1200,
        child_max_chars=450,
        overlap_chars=50,
    )
    chunks, _ = chunker.chunk_paper_with_parents(paper, pages)
    titles = [c.section_title for c in chunks]
    assert "Conclusion" in titles
    assert "5 Experiments > Conclusion" not in titles
    assert "Appendix A" in titles
    assert not any("References" in t for t in titles)

    # Multi-page child chunks from 5 Experiments must attribute page 2 to page2_sentence content
    exp_chunks = [c for c in chunks if c.section_title == "5 Experiments"]
    assert any(2 in c.page_numbers and "page2_sentence" in c.content for c in exp_chunks)


def test_b07_html_url_normalization_dedup_abstract_and_flat_mineru_headings():
    """B07: HTML URLs normalize to ArXiv ID; content_list skips duplicate Abstract and infers subsection levels."""
    assert ArxivFetcher.ARXIV_ID_REGEX.match("https://arxiv.org/html/2401.08740v2")
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/html/2401.08740v2") == "2401.08740"
    assert ArxivFetcher.normalize_arxiv_id("https://ar5iv.labs.arxiv.org/html/2305.14314.html") == "2305.14314"

    paper = PaperMetadata(paper_id="2401.08740", title="SiT", abstract="Unique paper abstract.")
    content_list = [
        {"type": "text", "text": "Abstract", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "Unique paper abstract repeated in HTML.", "page_idx": 0},
        {"type": "text", "text": "2 Method", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "2.1 Flow Matching", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "Velocity field formulation.", "page_idx": 0},
    ]
    chunks, _ = LightRAGEngine._content_list_to_chunks_and_tagged_items(paper, content_list)
    abstracts = [c for c in chunks if c.section_title == "Abstract"]
    assert len(abstracts) == 1
    assert any(c.section_title == "2 Method > 2.1 Flow Matching" for c in chunks)


def test_b15_pdf_parser_fallback_and_html_cleanup(tmp_path: Path, monkeypatch):
    """B15: AcademicPDFParser falls back to PyMuPDF on pymupdf4llm failure; cleanup removes _html.md."""
    import pymupdf

    pdf_path = tmp_path / "demo.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Fallback PyMuPDF content")
    doc.save(str(pdf_path))
    doc.close()

    import pymupdf4llm

    monkeypatch.setattr(pymupdf4llm, "to_markdown", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("layout crash")))
    parser = AcademicPDFParser(output_dir=tmp_path / "parsed")
    pages = parser.parse_pdf_to_pages(pdf_path, "demo")
    assert len(pages) == 1
    assert "Fallback PyMuPDF content" in pages[0]["text"]

    # cleanup_paper_disk_files deletes _html.md as well
    html_md = settings.parsed_md_dir / "2401.08740_html.md"
    html_md.write_text("# Title", encoding="utf-8")
    cleanup_paper_disk_files("2401.08740")
    assert not html_md.exists()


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


def test_normalize_arxiv_id():
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/abs/2305.14314v2") == "2305.14314"
    assert ArxivFetcher.normalize_arxiv_id("2401.00001v1") == "2401.00001"
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/pdf/2305.14314v1.pdf") == "2305.14314"


def test_openalex_fallback_helpers():
    mock_work = {
        "doi": "https://doi.org/10.48550/arXiv.2305.14314",
        "abstract_inverted_index": {"We": [0], "present": [1], "QLoRA.": [2]},
    }
    assert ArxivFetcher.extract_arxiv_id_from_work(mock_work) == "2305.14314"
    assert ArxivFetcher.reconstruct_openalex_abstract(mock_work["abstract_inverted_index"]) == "We present QLoRA."


def test_section_aware_chunker_splits_sections_and_skips_references():
    paper = PaperMetadata(
        paper_id="2305.14314",
        title="QLoRA: Efficient Finetuning of Quantized LLMs",
        authors=["Tim Dettmers"],
        abstract="We present QLoRA, an efficient finetuning approach.",
    )
    pages_data = [
        {
            "page": 1,
            "text": "# 1 Introduction\nFinetuning large language models is expensive.\n\n## 2 Methodology\nWe introduce 4-bit NormalFloat quantization.",
        },
        {
            "page": 2,
            "text": "# 3 Experiments\nWe evaluate on MMLU benchmark.\n\n# References\n[1] Hu et al., LoRA 2021.",
        },
    ]

    chunker = SectionAwareChunker(max_chars=500, overlap_chars=50, skip_references=True)
    chunks = chunker.chunk_paper(paper, pages_data)

    section_titles = [c.section_title for c in chunks]
    assert "Abstract" in section_titles
    assert "1 Introduction" in section_titles
    assert "2 Methodology" in section_titles
    assert "3 Experiments" in section_titles
    assert "References" not in section_titles


def test_openalex_fallback_uses_lowercase_filter_and_direct_id_lookup(monkeypatch, tmp_path):
    import httpx

    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "/https://doi.org/10.48550/arXiv.2305.14314" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "doi": "https://doi.org/10.48550/arXiv.2305.14314",
                    "title": "QLoRA",
                    "publication_date": "2023-05-23",
                    "authorships": [{"author": {"display_name": "Tim Dettmers"}}],
                    "abstract_inverted_index": {"Efficient": [0], "finetuning.": [1]},
                    "cited_by_count": 100,
                    "referenced_works": [],
                },
            )
        assert "Indexed_in" not in str(request.url)
        assert "indexed_in%3Aarxiv" in str(request.url) or "indexed_in:arxiv" in str(request.url)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "doi": "https://doi.org/10.48550/arXiv.2305.14314",
                        "title": "QLoRA",
                        "publication_date": "2023-05-23",
                        "authorships": [],
                        "abstract_inverted_index": {"QLoRA": [0]},
                        "cited_by_count": 50,
                        "referenced_works": [],
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))

    fetcher = ArxivFetcher(download_dir=tmp_path)
    id_res = fetcher.search_papers_openalex_fallback("2305.14314", max_results=1)
    assert len(id_res) == 1
    assert id_res[0].paper_id == "2305.14314"
    assert any("/https://doi.org/10.48550/arXiv.2305.14314" in u for u in seen_urls)

    kw_res = fetcher.search_papers_openalex_fallback("QLoRA", max_results=2)
    assert len(kw_res) == 1
    assert kw_res[0].title == "QLoRA"
    assert any("indexed_in" in u for u in seen_urls)


def test_semantic_scholar_fallback_parses_arxiv_and_open_access_pdf(monkeypatch, tmp_path):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "paperId": "abc123",
                        "title": "3D Gaussian Splatting",
                        "abstract": "Real-time radiance field rendering.",
                        "publicationDate": "2023-08-01",
                        "citationCount": 420,
                        "authors": [{"name": "Bernhard Kerbl"}],
                        "externalIds": {"ArXiv": "2308.04079"},
                        "openAccessPdf": {"url": "https://arxiv.org/pdf/2308.04079.pdf"},
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))

    fetcher = ArxivFetcher(download_dir=tmp_path)
    papers = fetcher.search_papers_semantic_scholar_fallback("3D Gaussian Splatting", max_results=2)
    assert len(papers) == 1
    assert papers[0].paper_id == "2308.04079"
    assert papers[0].authors == ["Bernhard Kerbl"]
    assert papers[0].pdf_url == "https://arxiv.org/pdf/2308.04079.pdf"


def test_download_pdf_rejects_html_and_falls_back_to_valid_pdf(monkeypatch, tmp_path):
    import httpx

    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "export.arxiv.org" in str(request.url):
            return httpx.Response(200, content=b"%PDF-1.4 real pdf bytes")
        return httpx.Response(200, content=b"<html><body>Rate limited</body></html>")

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=transport))

    fetcher = ArxivFetcher(download_dir=tmp_path)
    paper = PaperMetadata(
        paper_id="2305.14314",
        title="QLoRA",
        pdf_url="https://arxiv.org/pdf/2305.14314.pdf",
    )
    out_path = fetcher.download_pdf(paper)
    assert out_path.exists()
    assert out_path.read_bytes().startswith(b"%PDF-")
    assert len(seen_urls) >= 2
    assert "arxiv.org/pdf/2305.14314" in seen_urls[0]
    assert any("export.arxiv.org" in u for u in seen_urls[1:])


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


def test_arxiv_html_parser_extracts_sections_math_tables_and_figures(tmp_path):
    assert is_arxiv_paper_id("2401.08740")
    assert is_arxiv_paper_id("2401.08740v2")
    assert not is_arxiv_paper_id("local_my_notes")

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://arxiv.org/html/2401.08740":
            return httpx.Response(200, text=SAMPLE_ARXIV_HTML, headers={"content-type": "text/html; charset=utf-8"})
        if str(request.url) == "https://arxiv.org/html/2401.08740/x1.png":
            return httpx.Response(200, content=png_bytes, headers={"content-type": "image/png"})
        return httpx.Response(404, text="Not found")

    parser = ArxivHTMLParser(transport=httpx.MockTransport(handler))
    blocks = parser.fetch_and_parse("2401.08740", output_dir=tmp_path, download_images=True)
    assert blocks is not None

    # Verify headings, inline math, display equation, table, image, and bibliography exclusion
    headings = [b["text"] for b in blocks if b.get("type") == "text" and b.get("text_level")]
    assert "1 Introduction" in headings
    assert "2 Method" in headings
    assert "References" not in headings

    texts = [b["text"] for b in blocks if b.get("type") == "text" and not b.get("text_level")]
    assert any("$O(n \\log n)$" in t for t in texts)
    assert not any("Should be skipped" in t for t in texts)

    equations = [b for b in blocks if b.get("type") == "equation"]
    assert len(equations) == 1
    assert "\\mathcal{L}" in equations[0]["latex"]

    tables = [b for b in blocks if b.get("type") == "table"]
    assert len(tables) == 1
    assert "| Model | F1 |" in tables[0]["table_body"]
    assert "86.2" in tables[0]["table_body"]
    assert tables[0]["table_caption"] == ["Table 1: Benchmark results."]

    images = [b for b in blocks if b.get("type") == "image"]
    assert len(images) == 1
    assert Path(images[0]["img_path"]).is_file()
    assert images[0]["image_caption"] == ["Figure 1: System architecture overview."]

    # Markdown archive also written
    assert (tmp_path / "2401.08740_html.md").is_file()


def test_arxiv_html_parser_returns_none_on_404_or_non_arxiv():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not Found")

    parser = ArxivHTMLParser(transport=httpx.MockTransport(handler))
    assert parser.fetch_and_parse("2401.99999") is None
    assert parser.fetch_and_parse("local_doc_1") is None


def test_is_local_ollama_detects_docker_ollama_host():
    c_docker = LLMClient(provider="custom", base_url="http://ollama:11434/v1", model_name="qwen3:4b")
    c_gemini = LLMClient(provider="gemini", model_name="gemini-2.5-flash", api_key="test-key")
    assert LightRAGEngine._is_local_ollama(c_docker) is True
    assert LightRAGEngine._is_local_ollama(c_gemini) is False


def test_ingest_single_paper_prefers_arxiv_html_and_falls_back_to_pdf(tmp_path, monkeypatch):
    class _FakeLightRAG:
        def __init__(self):
            self.inserted = []

        async def ainsert(self, texts, ids=None):
            self.inserted.append((texts, ids))

    class _FakeFetcher:
        def __init__(self):
            self.pdf_downloads = 0

        def enrich_citations_openalex(self, paper):
            return paper

        def download_pdf(self, paper):
            self.pdf_downloads += 1
            p = tmp_path / f"{paper.paper_id}.pdf"
            p.write_bytes(b"%PDF-1.4\n")
            return p

    class _FakeParser:
        def parse_pdf_to_pages(self, pdf_path, paper_id):
            return [{"page": 1, "text": "# Intro\nFallback PDF text content."}]

    class _StubHTMLParser:
        def __init__(self, blocks):
            self._blocks = blocks

        @staticmethod
        def build_html_url(pid):
            return f"https://arxiv.org/html/{pid}"

        def fetch_and_parse(self, paper_id, output_dir=None, download_images=True):
            return self._blocks

    monkeypatch.setattr(settings, "arxiv_prefer_html", True)
    monkeypatch.setattr(settings, "parsed_md_dir", tmp_path / "parsed_md")

    # 1. HTML available => skips download_pdf completely
    fetcher1 = _FakeFetcher()
    html_blocks = [
        {"type": "text", "text": "Introduction", "text_level": 2, "page_idx": 0},
        {"type": "text", "text": "HTML content paragraph one.", "page_idx": 0},
    ]
    eng1 = LightRAGEngine(
        working_dir=tmp_path / "lr1",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g1.json"),
        fetcher=fetcher1,
        parser=_FakeParser(),
        html_parser=_StubHTMLParser(html_blocks),
        lightrag_instance=_FakeLightRAG(),
    )
    paper1 = PaperMetadata(paper_id="2401.08740", title="HTML Paper", abstract="Short abstract.")
    n1 = eng1.ingest_single_paper(paper1)
    assert n1 >= 2
    assert fetcher1.pdf_downloads == 0
    eng1.close()

    # 2. HTML returns None => falls back cleanly to PDF
    fetcher2 = _FakeFetcher()
    eng2 = LightRAGEngine(
        working_dir=tmp_path / "lr2",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g2.json"),
        fetcher=fetcher2,
        parser=_FakeParser(),
        html_parser=_StubHTMLParser(None),
        lightrag_instance=_FakeLightRAG(),
    )
    paper2 = PaperMetadata(paper_id="2401.00001", title="PDF Fallback Paper", abstract="Abs.")
    n2 = eng2.ingest_single_paper(paper2)
    assert n2 >= 1
    assert fetcher2.pdf_downloads == 1
    eng2.close()


def test_async_ingest_and_upload_job_endpoints(monkeypatch, tmp_path):

    monkeypatch.setattr(settings, "api_auth_token", "")
    monkeypatch.setattr(settings, "raw_pdf_dir", tmp_path / "raw_pdfs")
    monkeypatch.setattr(
        srv.lightrag_engine,
        "ingest_topic",
        lambda query, max_papers=2: {"papers_ingested": 1, "chunks_indexed": 7, "failed": []},
    )
    monkeypatch.setattr(srv, "_trigger_drive_sync", lambda: None)

    client = TestClient(srv.app)

    # 1. Async ingest succeeds
    r = client.post("/api/ingest/async", json={"query": "2401.08740", "max_papers": 1})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    done = _wait_for_job(client, job_id)
    assert done["status"] == "completed"
    assert done["result"] == {"papers_ingested": 1, "chunks_indexed": 7, "failed": []}

    # 2. Unknown job returns 404
    assert client.get("/api/jobs/does_not_exist").status_code == 404

    # 3. Async upload propagates ImportError as failed job with status_code 503 and rolls back file
    def _raise_import(pdf_path, title=None):
        p = Path(pdf_path)
        assert p.exists() and p.read_bytes().startswith(b"%PDF-1.4")
        raise ImportError("No module named 'lightrag'")

    monkeypatch.setattr(srv.lightrag_engine, "ingest_local_pdf", _raise_import)
    r_up = client.post(
        "/api/upload/async",
        files={"file": ("sample.pdf", b"%PDF-1.4\n%test\n", "application/pdf")},
    )
    assert r_up.status_code == 202
    up_done = _wait_for_job(client, r_up.json()["job_id"])
    assert up_done["status"] == "failed"
    assert up_done["status_code"] == 503
    assert "lightrag" in up_done["error"].lower()
    assert not (tmp_path / "raw_pdfs" / "sample.pdf").exists()

    # 4. List jobs endpoint works
    r_list = client.get("/api/jobs")
    assert r_list.status_code == 200
    assert any(j["job_id"] == job_id for j in r_list.json()["jobs"])


def test_chunker_nonpositive_guard_and_eval_local_id_soft_wrap():
    """Chunker rejects nonpositive limits; EvalPipeline keeps local studyv2 separate from study and joins soft wraps."""
    with pytest.raises(ValueError):
        SectionAwareChunker(max_chars=0)

    assert normalize_arxiv_citation_id("2305.14314v2") == "2305.14314"
    assert normalize_arxiv_citation_id("studyv2") == "studyv2"
    assert extract_citation_ids("[2305.14314: Results; Ablation: Accuracy, p.4]") == ["2305.14314"]
    assert extract_citation_ids("[notes: Intro, p.1]", valid_ids={"notes"}) == ["notes"]

    ev = RAGEvaluator()
    chunk = SectionChunk(
        chunk_id="c1",
        paper_id="study",
        paper_title="Study",
        section_title="Method",
        page_numbers=[1],
        content="The sample contains quartz basalt feldspar granite.",
    )
    resp = SynthesisResponse(
        question="What rocks?",
        answer="The sample contains quartz basalt feldspar granite\n[study: Method, p.1].",
        citations=[RetrievedPassage(chunk=chunk, retrieval_score=1.0, rerank_score=1.0)],
        is_grounded=True,
    )
    m = ev.evaluate_response(EvalSample(question="What rocks?", expected_paper_ids=["study"]), resp)
    assert m.citation_faithfulness > 0.8


def test_html_lists_table_budget_unknown_page_pdf_fallback_and_id_allocation(tmp_path: Path):
    """HTML parser keeps <li> lists, caps colspan*rowspan, emits page_idx=None -> no p.1; allocator avoids collisions."""
    html = """<!DOCTYPE html><html><body><article>
      <h2>1 Setup</h2>
      <ul><li>Calibrate sensor A</li><li>Verify baseline B</li></ul>
      <table><tr><td rowspan="500" colspan="500">Big</td><td>Tail</td></tr></table>
      <p>Paragraph three completes validation cleanly.</p>
    </article></body></html>"""
    parser = ArxivHTMLParser()
    blocks = parser.parse_html(html, min_text_blocks=2)
    assert any(b.get("type") == "list" and "Calibrate sensor A" in b["list_items"] for b in blocks)
    assert all(b.get("page_idx") is None for b in blocks)

    paper = PaperMetadata(paper_id="2401.08740", title="Test Paper")
    chunks, _, _ = content_list_to_parent_child_items(paper, blocks)
    assert chunks and all(c.page_numbers == [] for c in chunks)
    assert ", p." not in RetrievedPassage(chunk=chunks[0]).citation_tag

    # Chunker handles tab/newline word boundaries & preserves overlap page numbers
    chunker = SectionAwareChunker(max_chars=45, overlap_chars=25)
    assert chunker._rfind_ws("abc\tdefghij", 0, 8) == 3
    segs = [(1, "Alpha\n\nBeta tail"), (2, "Gamma next section content")]
    split_res = chunker._split_page_segments_with_overlap(segs, limit=30, overlap=18)
    assert len(split_res) >= 2

    # Local paper ID allocator handles a+b.pdf, a_b.pdf, a_b_300273.pdf
    p1 = tmp_path / "a+b.pdf"
    p2 = tmp_path / "a_b.pdf"
    p3 = tmp_path / "a_b_300273.pdf"
    id_map = allocate_local_paper_ids([p1, p2, p3])
    assert len(set(id_map.values())) == 3
    assert id_map[p3] == "a_b_300273"
    # Adding a_b.pdf later preserves original a+b.pdf's `a_b` ID
    later = allocate_local_paper_ids([p1, p2], existing_ids={"a_b"}, source_files_by_paper={"a_b": str(p1)})
    assert later[p1] == "a_b"
    assert later[p2] != "a_b"

    # PDF parser clears partial results before PyMuPDF plain-text fallback
    import pymupdf
    import pymupdf4llm

    pdf_file = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 72), "Page one unique text.")
    doc.save(str(pdf_file))
    doc.close()

    def _partial_fail(*a, **kw):
        def _gen():
            yield {"metadata": {"page": 1}, "text": "Partial page 1"}
            raise RuntimeError("boom on page 2")
        return _gen()

    mp = AcademicPDFParser(output_dir=tmp_path / "md")
    orig_to_md = pymupdf4llm.to_markdown
    pymupdf4llm.to_markdown = _partial_fail  # type: ignore[assignment]
    try:
        pages = mp.parse_pdf_to_pages(pdf_file, "sample")
    finally:
        pymupdf4llm.to_markdown = orig_to_md  # type: ignore[assignment]
    assert len(pages) == 1 and "Page one unique text" in pages[0]["text"]


def test_v19_cli_pipeline_html_parser_and_ocr_warning(tmp_path: Path, caplog, monkeypatch):
    """Major #5 & #6 + Minor #11, #12, #19, #30."""
    # Major #5: _resolve_existing_arxiv_id_for_pdf ignores local-pdf stems & non-arXiv stems
    cg = CitationGraphStore(graph_path=tmp_path / "cg.json")
    cg.add_paper(PaperMetadata(paper_id="my_notes", title="My Notes", authors=["Local"], categories=["local-pdf"]))
    cg.add_paper(PaperMetadata(paper_id="2401.12345", title="ArXiv One", authors=["A"], categories=["cs.CL"]))
    assert _resolve_existing_arxiv_id_for_pdf(tmp_path / "my_notes.pdf", cg) is None
    assert _resolve_existing_arxiv_id_for_pdf(tmp_path / "2401.12345.pdf", cg) == "2401.12345"

    # Major #6 & Minor #19: single legacy owner + basename fallback across moved dir
    p1 = tmp_path / "dir_a" / "a+b.pdf"
    p2 = tmp_path / "dir_a" / "a_b.pdf"
    p1.parent.mkdir(parents=True)
    p1.write_bytes(b"%PDF")
    p2.write_bytes(b"%PDF")
    alloc_legacy = allocate_local_paper_ids([p1, p2], existing_ids={"a_b"}, source_files_by_paper={})
    assert alloc_legacy[p2] == "a_b"
    assert alloc_legacy[p1] != "a_b"
    assert len(set(alloc_legacy.values())) == 2

    moved_pdf = tmp_path / "new_location" / "unique_report.pdf"
    moved_pdf.parent.mkdir()
    moved_pdf.write_bytes(b"%PDF")
    alloc_moved = allocate_local_paper_ids(
        [moved_pdf],
        existing_ids={"custom_owner_id"},
        source_files_by_paper={"custom_owner_id": "/old/deleted/path/unique_report.pdf"},
    )
    assert alloc_moved[moved_pdf] == "custom_owner_id"

    # Minor #12: digest-exhausted collision fallback terminates (mock sha256 collisions for stem 'dup!')
    existing_many = {"dup"}
    d = hashlib.sha256(b"dup!").hexdigest()
    for n in range(6, len(d) + 1, 2):
        existing_many.add(f"dup_{d[:n]}")
    f_dup = tmp_path / "dup!.pdf"
    f_dup.write_bytes(b"%PDF")
    alloc_fin = allocate_local_paper_ids([f_dup], existing_ids=existing_many, source_files_by_paper={"dup": "/elsewhere/other.pdf"})
    assert alloc_fin[f_dup] == f"dup_{d}_1"

    # Minor #11: nested <li> tail text preserved in ArXiv HTML parser
    parser = _LatexmlContentParser()
    parser.feed("<article><ul><li>Outer<ul><li>Inner</li></ul>Tail</li></ul></article>")
    parser.close()
    list_blocks = [b for b in parser.blocks if b.get("type") == "list"]
    assert list_blocks
    items = list_blocks[0]["list_items"]
    assert any("Outer" in it and "Tail" in it for it in items), items
    assert "Inner" in items

    # Minor #30: pdf_parser emits clear warning on empty scanned PDF when rapidocr_onnxruntime is absent
    import importlib.util

    import pymupdf4llm

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: None if name == "rapidocr_onnxruntime" else orig_find_spec(name, *a, **kw))
    monkeypatch.setattr(pymupdf4llm, "to_markdown", lambda *a, **kw: [{"metadata": {"page": 1}, "text": ""}])
    pdf_p = tmp_path / "scan.pdf"
    pdf_p.write_bytes(b"%PDF-1.4\n")
    with caplog.at_level(logging.WARNING):
        AcademicPDFParser(output_dir=tmp_path / "md").parse_pdf_to_pages(pdf_p, "scan_id")
    assert any("rapidocr-onnxruntime" in r.message for r in caplog.records)


def test_arxiv_fetcher_null_citations_s2_bad_json_and_bounded_fallbacks(tmp_path: Path, monkeypatch):
    """OpenAlex cited_by_count=None coerces to 0; Semantic Scholar bad JSON returns []; _oa_fallbacks is bounded."""
    paper = ArxivFetcher._work_to_paper(
        {
            "id": "https://openalex.org/W123",
            "doi": "https://doi.org/10.48550/arXiv.2401.00001",
            "title": "Null Citations",
            "cited_by_count": None,
            "referenced_works": [],
        }
    )
    assert paper is not None and paper.citation_count == 0

    def _null_oa_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "https://openalex.org/W123", "cited_by_count": None, "referenced_works": []})

    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(_null_oa_handler)))
    fetcher = ArxivFetcher(download_dir=tmp_path)
    enriched = fetcher.enrich_citations_openalex(paper)
    assert enriched.citation_count == 0

    # Semantic Scholar returning invalid JSON should return [] cleanly
    def _bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(_bad_json_handler)))
    assert fetcher.search_papers_semantic_scholar_fallback("test") == []

    # _oa_fallbacks stays bounded at 256 entries
    def _many_s2_handler(request: httpx.Request) -> httpx.Response:
        data = [
            {
                "paperId": f"p{i}",
                "title": f"Paper {i}",
                "externalIds": {"ArXiv": f"2401.{i:05d}"},
                "openAccessPdf": {"url": f"https://example.org/{i}.pdf"},
            }
            for i in range(270)
        ]
        return httpx.Response(200, json={"data": data})

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: real_client(transport=httpx.MockTransport(_many_s2_handler)))
    fetcher.search_papers_semantic_scholar_fallback("many", max_results=270)
    assert len(fetcher._oa_fallbacks) == 256


def test_citation_graph_local_pdf_path_and_cli_commands(tmp_path: Path, monkeypatch, capsys):
    """CitationGraphStore persists local_pdf_path; cli reindex preserves Abstract & rolls back; CLI main() covers stats/notebooks/sync-local."""
    import json

    import cli

    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    local_pdf = tmp_path / "local.pdf"
    local_pdf.write_bytes(b"%PDF-1.4\n")
    cg.add_paper(
        PaperMetadata(
            paper_id="local_paper",
            title="Local Paper",
            local_pdf_path=str(local_pdf),
            categories=["local-pdf"],
        )
    )
    assert cg.get_paper_node("local_paper")["local_pdf_path"] == str(local_pdf)

    # Downgrading a cited paper clears stale local_pdf_path
    cg.add_paper(PaperMetadata(paper_id="citer", title="Citer", references=["local_paper"]))
    cg.remove_paper("local_paper")
    assert "local_pdf_path" not in (cg.get_paper_node("local_paper") or {})

    # cli.py reindex preserves Abstract and calls reindex_paper_pdf
    cg_re = CitationGraphStore(graph_path=settings.citation_graph_path)
    arxiv_pdf = settings.raw_pdf_dir / "2401.12345.pdf"
    arxiv_pdf.write_bytes(b"%PDF-1.4\n")
    cg_re.add_paper(
        PaperMetadata(
            paper_id="2401.12345",
            title="Reindex Paper",
            authors=["A"],
            categories=["cs.LG"],
            local_pdf_path=str(arxiv_pdf),
        )
    )
    cg_re.save()

    eng = LightRAGEngine(
        working_dir=settings.lightrag_working_dir,
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg_re,
        llm_client=LLMClient(provider="gemini", api_key=""),
    )
    eng.chunks_by_id["2401.12345_abstract_0"] = SectionChunk(
        chunk_id="2401.12345_abstract_0",
        paper_id="2401.12345",
        paper_title="Reindex Paper",
        section_title="Abstract",
        page_numbers=[1],
        content="Preserved abstract text.",
    )
    seen_reindexed: list[PaperMetadata] = []

    def _fake_reindex(paper, pdf_path, llm_client=None):
        seen_reindexed.append(paper)
        return 2

    monkeypatch.setattr(eng, "reindex_paper_pdf", _fake_reindex)
    from contextlib import contextmanager

    @contextmanager
    def _fake_open(_nb):
        yield eng

    monkeypatch.setattr(cli, "_open_lightrag", _fake_open)
    monkeypatch.setattr("sys.argv", ["cli.py", "reindex"])
    cli.main()
    capsys.readouterr()
    assert seen_reindexed and seen_reindexed[0].abstract == "Preserved abstract text."
    eng.close()

    # cli.py stats & notebooks list
    monkeypatch.setattr("sys.argv", ["cli.py", "stats"])
    cli.main()
    out_stats = json.loads(capsys.readouterr().out)
    assert out_stats["engine"] == "lightrag"

    monkeypatch.setattr("sys.argv", ["cli.py", "notebooks", "list"])
    cli.main()
    out_nbs = json.loads(capsys.readouterr().out)
    assert any(n["notebook_id"] == "default" for n in out_nbs["notebooks"])

    # cli.py reindex_paper_pdf rollback when citation_graph.save() raises
    from tests.helpers import FakeLightRAG

    rb_cg = CitationGraphStore(graph_path=tmp_path / "rb_graph.json")
    rb_eng = LightRAGEngine(
        working_dir=tmp_path / "rb_lr",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=rb_cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=FakeLightRAG(),
    )
    try:
        rb_eng.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [{"page": 1, "text": "# Intro\nRollback test body."}]  # type: ignore[method-assign]
        monkeypatch.setattr(rb_cg, "save", lambda: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            rb_eng.reindex_paper_pdf(PaperMetadata(paper_id="rb1", title="RB"), local_pdf)
        assert rb_eng.chunks_by_id == {}
    finally:
        rb_eng.close()
