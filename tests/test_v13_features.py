from pathlib import Path
import time

from fastapi.testclient import TestClient
import httpx
import pytest

from src.agent.nodes import LLMClient
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.arxiv_html_parser import ArxivHTMLParser, is_arxiv_paper_id
from src.models.schemas import PaperMetadata
from src.rag_engines.lightrag_engine import LightRAGEngine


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


def test_async_ingest_and_upload_job_endpoints(monkeypatch, tmp_path):
    import app.server as srv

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
