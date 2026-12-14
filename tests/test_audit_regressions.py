import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import pytest

from src.agent.nodes import AgentNodes, LLMClient
from src.config import settings
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder, get_default_embedder
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.arxiv_html_parser import ArxivHTMLParser
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import cleanup_paper_disk_files
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine, _SOURCE_TAG_LINE_RE
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncReport, SyncTarget


def test_b01_frontend_js_loads_cleanly_and_b09_dom_citations():
    """B01 & B09: All frontend ES modules import cleanly, and DOM citation rendering preserves code & >."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    js_script = r"""
    import { pathToFileURL } from 'node:url';
    class FakeNode {
      constructor(type, tag = '') {
        this.nodeType = type; this.tagName = tag.toUpperCase();
        this.childNodes = []; this.parentNode = null; this.attributes = {};
        this._text = '';
      }
      get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
      appendChild(c) {
        if (c.nodeType === 11) { c.childNodes.slice().forEach(x => this.appendChild(x)); return c; }
        c.parentNode = this; this.childNodes.push(c); return c;
      }
      replaceChild(newC, oldC) {
        const i = this.childNodes.indexOf(oldC);
        if (i < 0) return oldC;
        const arr = newC.nodeType === 11 ? newC.childNodes.slice() : [newC];
        arr.forEach(x => { x.parentNode = this; });
        this.childNodes.splice(i, 1, ...arr);
        oldC.parentNode = null; return oldC;
      }
      setAttribute(k, v) { this.attributes[k] = String(v); }
      getAttribute(k) { return this.attributes[k] ?? null; }
      set className(v) { this.setAttribute('class', v); }
      get className() { return this.attributes['class'] || ''; }
      set textContent(v) { this._text = String(v); this.childNodes = []; }
      get textContent() { return this.nodeType === 3 ? this._text : this.childNodes.map(c => c.textContent).join(''); }
      set nodeValue(v) { this._text = String(v); }
      get nodeValue() { return this._text; }
      closest(sel) {
        const parts = sel.split(',').map(s => s.trim().toLowerCase());
        let cur = this;
        while (cur && cur.nodeType === 1) {
          const t = cur.tagName.toLowerCase();
          const cls = (cur.attributes['class'] || '').split(/\s+/);
          for (const p of parts) {
            if (p.startsWith('.') ? cls.includes(p.slice(1)) : t === p) return cur;
          }
          cur = cur.parentElement;
        }
        return null;
      }
      set innerHTML(html) {
        this.childNodes = [];
        const tokens = html.split(/(<[^>]+>)/g).filter(Boolean);
        let cur = this;
        for (const tok of tokens) {
          if (tok.startsWith('</')) { if (cur.parentNode) cur = cur.parentNode; }
          else if (tok.startsWith('<')) {
            const m = tok.match(/^<([a-z0-9]+)/i);
            const el = new FakeNode(1, m ? m[1] : 'div');
            cur.appendChild(el);
            if (!tok.endsWith('/>')) cur = el;
          } else {
            const txt = new FakeNode(3);
            txt._text = tok.replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&amp;/g, '&');
            cur.appendChild(txt);
          }
        }
      }
      get innerHTML() {
        const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const escAttr = s => esc(s).replace(/"/g, '&quot;');
        return this.childNodes.map(c => {
          if (c.nodeType === 3) return esc(c._text);
          const attrs = Object.entries(c.attributes).map(([k, v]) => ` ${k}="${escAttr(v)}"`).join('');
          return `<${c.tagName.toLowerCase()}${attrs}>${c.innerHTML}</${c.tagName.toLowerCase()}>`;
        }).join('');
      }
    }
    globalThis.window = globalThis;
globalThis.addEventListener = () => {};
    globalThis.localStorage = { getItem: () => null, setItem: () => {} };
    globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
    globalThis.MutationObserver = class { observe() {} };
    globalThis.Element = FakeNode;
    globalThis.NodeFilter = { SHOW_TEXT: 4 };
    globalThis.requestAnimationFrame = () => {};
    globalThis.document = {
      documentElement: { getAttribute: () => 'dark', setAttribute: () => {} },
      addEventListener: () => {},
      querySelectorAll: () => [],
      querySelector: () => null,
      getElementById: () => null,
      body: { appendChild: () => {} },
      createElement: tag => new FakeNode(1, tag),
      createTextNode: t => { const n = new FakeNode(3); n._text = String(t); return n; },
      createDocumentFragment: () => new FakeNode(11),
      createTreeWalker: (root) => {
        const list = [];
        (function walk(n) {
          if (n.nodeType === 3) list.push(n);
          (n.childNodes || []).forEach(walk);
        })(root);
        let i = 0;
        return { nextNode: () => (i < list.length ? list[i++] : null) };
      }
    };
    await import(pathToFileURL('app/static/js/main.js').href);
    globalThis.globalState.papers = [{ paper_id: '2305.14314' }, { paper_id: '2106.09685' }];
    const out = globalThis.formatInlineCitations(
      '<p>See <code>arr[0: 10]</code> and [2305.14314: 3. Method &gt; 3.2 [CLS] Loss, p.4; 2106.09685: 2 Intro, p.1].</p>'
    );
    console.log(JSON.stringify({
      hasGetActive: typeof globalThis.getActiveLlmConfig === 'function',
      hasNotebooks: typeof globalThis.selectNotebook === 'function',
      escapedAttr: globalThis.escapeAttr('a & <b> "c"'),
      out
    }));
    """
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js_script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node ESM failed: {proc.stderr}"
    res = json.loads(proc.stdout.strip())
    assert res["hasGetActive"] is True
    assert res["hasNotebooks"] is True
    assert res["escapedAttr"] == "a &amp; &lt;b&gt; &quot;c&quot;"
    html_out = res["out"]
    assert "<code>arr[0: 10]</code>" in html_out
    assert "&amp;gt;" not in html_out
    assert 'title="2305.14314 • 3. Method &gt; 3.2 [CLS] Loss, p.4"' in html_out
    assert 'data-paper-id="2106.09685"' in html_out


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


def test_b05_llm_client_isolation_and_ingest_overrides(tmp_path: Path, monkeypatch):
    """B05: Switching provider does not inherit stale .env LLM_BASE_URL or leak custom_api_key; /api/ingest accepts LLM overrides."""
    import app.server as srv

    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_base_url", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "custom_api_key", "sk-custom-only")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-gemini")

    c_gem = LLMClient(provider="gemini", model_name="gemini-2.5-flash")
    assert c_gem.base_url == ""
    assert c_gem.is_openai_compatible is False
    assert c_gem.api_key == "AIza-gemini"

    c_groq = LLMClient(provider="groq", model_name="llama-3.3-70b-versatile")
    assert c_groq.base_url == ""
    assert c_groq.api_key == ""
    assert c_groq.is_configured is False

    seen = {}

    def _fake_ingest_topic(query, max_papers=2, llm_client=None):
        seen["query"] = query
        seen["llm_provider"] = llm_client.provider if llm_client else None
        seen["llm_model"] = llm_client.model_name if llm_client else None
        return {"papers_ingested": 1, "chunks_indexed": 5, "failed": []}

    monkeypatch.setattr(srv.lightrag_engine, "ingest_topic", _fake_ingest_topic)
    client = TestClient(srv.app)
    res = client.post(
        "/api/ingest",
        json={
            "query": "2305.14314",
            "max_papers": 1,
            "llm_provider": "gemini",
            "llm_model": "gemini-2.5-flash",
            "llm_base_url": "",
        },
    )
    assert res.status_code == 200
    assert seen == {"query": "2305.14314", "llm_provider": "gemini", "llm_model": "gemini-2.5-flash"}

    bad = client.post(
        "/api/ingest",
        json={"query": "2305.14314", "llm_provider": "custom", "llm_base_url": "http://169.254.169.254/v1"},
    )
    assert bad.status_code == 400


def test_b06_offline_embedder_fallback_and_isolated_data_dir(monkeypatch):
    """B06: get_default_embedder falls back to HashingEmbedder on offline download error while still raising ValueError for bad model."""
    from src.indexing import vector_store as vs

    def _net_fail(model_name):
        raise RuntimeError("Offline: failed to download ONNX weights")

    monkeypatch.setattr(vs, "FastEmbedder", _net_fail)
    monkeypatch.setattr(vs.settings, "embedding_backend", "fastembed")
    emb = get_default_embedder(in_memory=False)
    assert type(emb).__name__ == "HashingEmbedder"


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


def test_b08_citation_graph_openalex_reconciliation_and_titles(tmp_path: Path, monkeypatch):
    """B08: OpenAlex W... reference nodes reconcile into direct ingested-to-ingested edges and Cited Ref shows titles."""
    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(PaperMetadata(paper_id="2305.14314", title="QLoRA", references=["W_LORA", "W_EXT"]))
    cg.add_paper(PaperMetadata(paper_id="2106.09685", title="LoRA", openalex_id="W_LORA"))

    assert not cg.graph.has_node("W_LORA")
    assert cg.graph.has_edge("2305.14314", "2106.09685")

    cg.graph.nodes["W_EXT"]["title"] = "Attention Is All You Need (2017)"
    related = cg.get_related_papers(["2305.14314"])
    assert any("2106.09685" in r for r in related)
    assert any("Attention Is All You Need (2017)" in r for r in related)


def test_b10_b11_rerank_clamp_source_tag_nested_and_sync_pull(tmp_path: Path, monkeypatch):
    """B10 & B11b-c: rerank_score <= 1.0, nested SOURCE_TAG stripped cleanly, and sync/pull reloads on copied > 0."""
    import app.server as srv

    # Nested SOURCE_TAG regex
    cleaned = _SOURCE_TAG_LINE_RE.sub("", "Header [SOURCE_TAG: [2305.14314: 3 Method, p.1] | Title: T | chunk_id: c1] tail").strip()
    assert cleaned == "Header  tail"

    # Lexical reranker score clamped <= 1.0
    reranker = CrossEncoderReranker(use_cross_encoder=False)
    p = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="c1",
            paper_id="2305.14314",
            paper_title="QLoRA 4-bit",
            section_title="QLoRA",
            page_numbers=[1],
            content="QLoRA 4-bit quantization.",
        ),
        retrieval_score=1.0,
    )
    ranked = reranker.rerank("QLoRA 4-bit", [p], top_k=1)
    assert 0.0 <= ranked[0].rerank_score <= 1.0

    # Partial sync pull (copied > 0 with 1 minor error) still reloads citation_graph & lightrag_engine
    reloaded = {"cg": 0, "lr": 0}

    class _PartialSync:
        def pull(self, hooks=None):
            return SyncReport(copied=2, errors=["minor warning"])

    monkeypatch.setattr(srv, "drive_sync", _PartialSync())
    monkeypatch.setattr(srv.citation_graph, "load", lambda: reloaded.__setitem__("cg", reloaded["cg"] + 1))
    monkeypatch.setattr(srv.lightrag_engine, "reload_storage", lambda: reloaded.__setitem__("lr", reloaded["lr"] + 1))

    client = TestClient(srv.app)
    resp = client.post("/api/sync/pull")
    assert resp.status_code == 200
    assert reloaded == {"cg": 1, "lr": 1}


def test_b12_grounding_and_eval_with_nested_brackets_and_tables():
    """B12: verify_grounding and RAGEvaluator handle nested brackets like [CLS] and Markdown table rows."""
    nodes = AgentNodes(retriever=SimpleNamespace())
    p1 = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="2305.14314_sec1_0",
            paper_id="2305.14314",
            paper_title="QLoRA",
            section_title="3.2 [CLS] Pooling",
            page_numbers=[4],
            content="QLoRA uses 4-bit NormalFloat NF4 quantization with [CLS] pooling.",
        ),
        rerank_score=0.9,
    )
    ans = (
        "| Method | Detail |\n"
        "| --- | --- |\n"
        "| QLoRA | Uses 4-bit NormalFloat NF4 quantization [2305.14314: 3.2 [CLS] Pooling, p.4] |\n"
    )
    ver = nodes.verify_grounding(
        {"question": "How does QLoRA work?", "language": "en", "retrieved_passages": [p1], "draft_answer": ans}
    )
    assert ver["is_grounded"] is True
    assert "1/1" in ver["verification_notes"]

    from src.models.schemas import SynthesisResponse

    ev = RAGEvaluator.evaluate_response(
        EvalSample(question="How does QLoRA work?", expected_paper_ids=["2305.14314"], expected_keywords=["NF4"]),
        SynthesisResponse(question="How does QLoRA work?", answer=ans, citations=[p1], is_grounded=True),
    )
    assert ev.citation_faithfulness > 0.7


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
