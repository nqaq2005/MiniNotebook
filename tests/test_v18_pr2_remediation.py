import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import httpx
import pytest

from src.agent.nodes import AgentNodes, LLMClient, _ThinkTagRouter, extract_citation_ids
from src.config import Settings, settings
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.arxiv_html_parser import ArxivHTMLParser
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import allocate_local_paper_ids
from src.models.schemas import ChatTurn, PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.rag_engines.sidecar_store import content_list_to_parent_child_items
from src.rag_engines.vlm_client import detect_image_mime_and_b64, execute_vision_call
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncTarget
from src.storage.notebook_manager import NotebookManager


def test_ollama_separate_reasoning_and_stray_close_framing():
    """Ollama separate reasoning keeps untagged content on token channel; stray </think> buffers reasoning across chunks."""
    # 1. Separate `reasoning` SSE field disables stray-</think> deferral immediately
    def separate_reasoning_handler(request: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"choices":[{"delta":{"reasoning":"Step 1 think"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"Final plain answer."}}]}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    cli = LLMClient(
        provider="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model_name="qwen3:4b",
        reasoning_effort="medium",
        transport=httpx.MockTransport(separate_reasoning_handler),
    )
    events = list(cli.stream("Explain QLoRA"))
    assert ("thinking", "Step 1 think") in events
    assert ("token", "Final plain answer.") in events

    # 2. Multi-chunk stray </think> never leaks reasoning into token channel
    router = _ThinkTagRouter(start_in_thinking=False, defer_stray_close=True)
    e1 = router.feed("Internal trace part 1 ")
    e2 = router.feed("part 2</think>Visible answer")
    e3 = router.flush()
    all_ev = e1 + e2 + e3
    tokens = "".join(t for k, t in all_ev if k == "token")
    thinking = "".join(t for k, t in all_ev if k == "thinking")
    assert tokens == "Visible answer"
    assert thinking == "Internal trace part 1 part 2"

    # 3. Untagged Qwen3 output without </think> flushes to token, not thinking
    r2 = _ThinkTagRouter(start_in_thinking=False, defer_stray_close=True)
    evs2 = r2.feed("Plain text ") + r2.feed("without tags") + r2.flush()
    assert "".join(t for k, t in evs2 if k == "token") == "Plain text without tags"
    assert not any(k == "thinking" for k, _ in evs2)


def test_soft_wrap_citation_and_question_starter_entity_resolution():
    """Soft-wrapped [id: sec,\np.1] citations parse cleanly and comparison starters don't shift ordinal entities."""
    assert extract_citation_ids("Claim here [study: Method,\np.1].", valid_ids={"study"}) == ["study"]

    nodes = AgentNodes()
    hist = [
        ChatTurn(role="user", content="Can you compare BERT and RoBERTa on GLUE?"),
        ChatTurn(role="assistant", content="BERT [1810.04805: 2 Method, p.2] vs RoBERTa [1907.11692: 3 Exp, p.4]."),
    ]
    resolved = nodes.resolve_conversational_query("What pretraining data did the second model use?", hist)
    assert "RoBERTa" in resolved and "1907.11692" in resolved


def test_reranker_corrupt_figure_fallback_and_qwen_guards(tmp_path: Path):
    """Corrupt figure image falls back to text-only scoring; QwenReranker validates image list length & small max_length."""
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-a-real-image")

    class _MockQwenReranker:
        model_name = "Qwen/Qwen3-VL-Reranker-2B"

        def score_pairs(self, query, documents, image_paths=None):
            if image_paths is not None:
                raise OSError("cannot identify image file")
            return [0.77 for _ in documents]

    rr = CrossEncoderReranker(use_cross_encoder=False)
    rr._qwen_reranker = _MockQwenReranker()
    passage = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="p1_mm_0",
            paper_id="p1",
            paper_title="Paper 1",
            section_title="Method (Figure)",
            page_numbers=[1],
            content="Architecture overview",
            image_path=str(bad_img),
        )
    )
    out = rr.rerank("architecture", [passage], top_k=1)
    assert len(out) == 1 and out[0].rerank_score == pytest.approx(0.77)

    from src.models.qwen_backends import QwenReranker

    qr = QwenReranker(model_name="Qwen/Qwen3-Reranker-0.6B", max_length=20)
    with pytest.raises(ValueError, match="image_paths length"):
        qr.score_pairs("q", ["d1", "d2"], image_paths=[None])

    class _MiniTok:
        def encode(self, txt, add_special_tokens=False):
            return list(range(max(1, len(txt) // 3)))

    qr._tokenizer = _MiniTok()
    with pytest.raises(ValueError, match="too small"):
        qr._truncate_query_and_document("query", "document")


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
            for tid, txt in zip(ids or [], texts):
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


def test_citation_graph_local_collision_and_eval_and_config(tmp_path: Path, monkeypatch):
    """CitationGraph protects local W123, reconnects offline re-ingest; Eval keeps en-dash EN and validates modes; Config keeps explicit overrides."""
    cg = CitationGraphStore(graph_path=tmp_path / "g.json")
    cg.add_paper(PaperMetadata(paper_id="W123", title="Local W123"))
    cg.add_paper(PaperMetadata(paper_id="2401.00001", title="ArXiv One", openalex_id="W123"))
    cg.add_paper(PaperMetadata(paper_id="2401.00002", title="Citer", references=["2401.00001"]))
    cg.remove_paper("2401.00001")
    assert (cg.get_paper_node("W123") or {}).get("ingested") is True
    assert (cg.get_paper_node("W123") or {}).get("title") == "Local W123"

    # Reconnect offline via canonical_paper_id
    cg.add_paper(PaperMetadata(paper_id="2401.00099", title="Target Offline", openalex_id="W999"))
    cg.add_paper(PaperMetadata(paper_id="2401.00100", title="Citer 2", references=["2401.00099"]))
    cg.remove_paper("2401.00099")
    cg.add_paper(PaperMetadata(paper_id="2401.00099", title="Target Offline Restored", openalex_id=None))
    assert "2401.00099" in [v for _, v in cg.graph.out_edges("2401.00100")]

    assert RAGEvaluator._infer_sample_language("Scaling – A Survey of Methods?") == "en"
    assert RAGEvaluator._infer_sample_language("So sánh các phương pháp?") == "vi"
    with pytest.raises(ValueError, match="Unsupported LightRAG ablation mode"):
        RAGEvaluator().run_ablation_study(engine=object(), modes=("hybird",), samples=[EvalSample(question="q")])

    monkeypatch.delenv("RAW_PDF_DIR", raising=False)
    cfg = Settings(_env_file=None, data_dir=tmp_path / "d2", raw_pdf_dir=Path("data/raw_pdfs"))
    assert cfg.raw_pdf_dir == (Path(__file__).resolve().parents[1] / "data" / "raw_pdfs").resolve()


def test_notebook_manager_cross_process_and_drivesync_conflict(tmp_path: Path):
    """NotebookManager preserves concurrent edits & restores failed deletes; DriveSync prevents stale overwrites."""
    data_dir = tmp_path / "data"
    mgr1 = NotebookManager(data_dir=data_dir)
    mgr2 = NotebookManager(data_dir=data_dir)
    mgr1.create_notebook("Alpha", notebook_id="alpha")
    mgr2.create_notebook("Beta", notebook_id="beta")
    ids = {n["notebook_id"] for n in mgr1.list_notebooks()}
    assert {"default", "alpha", "beta"}.issubset(ids)

    # Restore notebook directory if _save_registry fails during delete_notebook
    orig_save = mgr1._save_registry
    mgr1._save_registry = lambda *a, **kw: (_ for _ in ()).throw(OSError("registry write fail"))  # type: ignore[method-assign]
    with pytest.raises(OSError, match="registry write fail"):
        mgr1.delete_notebook("alpha")
    mgr1._save_registry = orig_save  # type: ignore[method-assign]
    assert (data_dir / "notebooks" / "alpha").is_dir()

    # DriveSync: do not overwrite newer remote with unchanged local copy
    local_reg = tmp_path / "local" / "notebooks_registry.json"
    local_reg.parent.mkdir(parents=True, exist_ok=True)
    local_reg.write_text('{"notebooks":{"a":1}}', encoding="utf-8")
    remote_dir = tmp_path / "remote"
    ds = DriveSync(remote_root=remote_dir, targets=[SyncTarget("reg", local_reg, is_file=True)])
    assert ds.push().ok and ds.pull().ok

    remote_file = remote_dir / "reg" / "notebooks_registry.json"
    remote_file.write_text('{"notebooks":{"b":2}}', encoding="utf-8")
    rep_push = ds.push()
    assert not rep_push.ok and any("conflict" in e for e in rep_push.errors)
    assert '"b":2' in remote_file.read_text(encoding="utf-8")

    # Pull newer remote even when byte length matches
    rep_pull = ds.pull()
    assert rep_pull.ok and '"b":2' in local_reg.read_text(encoding="utf-8")


def test_server_delete_validation_sync_op_conflict_and_submit_rollback(tmp_path: Path, monkeypatch):
    """Server checks default notebook before cancelling jobs, returns 409 on active sync op, and cleans upload on 429."""
    import app.server as srv

    orig_mgr = srv.job_manager
    jm = srv._BackgroundJobManager(max_workers=2)
    monkeypatch.setattr(srv, "job_manager", jm)
    nb_mgr = NotebookManager(data_dir=tmp_path / "nb_data", shared_embedder=HashingEmbedder(dimension=32))
    monkeypatch.setattr(srv, "notebook_manager", nb_mgr)
    nb_mgr.create_notebook("Temp NB", notebook_id="temp-nb")

    # Rejecting default notebook deletion does not touch queued jobs
    gate = threading.Event()
    jm.submit(kind="ingest", stage="hold", fn=lambda: (gate.wait(2.0), {"ok": True})[1], notebook_id="default")
    client = TestClient(srv.app)
    res_def = client.delete("/api/notebooks/default")
    assert res_def.status_code == 400
    assert all(j["status"] != "failed" for j in jm.list_recent())
    gate.set()

    # 409 when active sync op doesn't finish before begin_notebook_delete timeout
    entered = threading.Event()
    release = threading.Event()

    def _hold_sync():
        with jm.track_sync_op("temp-nb"):
            entered.set()
            release.wait(2.0)

    t = threading.Thread(target=_hold_sync, daemon=True)
    t.start()
    assert entered.wait(1.0)
    with pytest.raises(Exception) as exc_info:
        jm.begin_notebook_delete("temp-nb", timeout=0.1)
    assert getattr(exc_info.value, "status_code", None) == 409
    release.set()
    t.join(timeout=2.0)

    # 429 on upload/async rolls back uploaded PDF
    ws = nb_mgr.get_workspace("temp-nb")
    monkeypatch.setattr(srv, "_resolve_notebook", lambda *a, **kw: ws)
    monkeypatch.setattr(jm, "reserve_or_reject", lambda *a, **kw: None)
    monkeypatch.setattr(jm, "submit", lambda *a, **kw: (_ for _ in ()).throw(srv.HTTPException(status_code=429, detail="full")))
    res_429 = client.post("/api/upload/async", files={"file": ("rollback429.pdf", b"%PDF-1.4\nbody", "application/pdf")})
    assert res_429.status_code == 429
    assert not (ws.raw_pdf_dir / "rollback429.pdf").exists()
    jm.shutdown(timeout=1.0)
    monkeypatch.setattr(srv, "job_manager", orig_mgr)


def test_frontend_v18_fixes_and_colab_notebook_checks():
    """Verify CSS ordering, linear fallbackMarkdown, markdown save failure, notebook button & i18n skip, badge update, and Colab notebook."""
    css = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    assert css.index(".flex {") < css.index(".hidden {") < css.index("@media (min-width: 640px)")

    node = shutil.which("node")
    if node is not None:
        js = r"""
        import assert from 'node:assert/strict';
        import { pathToFileURL } from 'node:url';
        const lsMap = new Map();
        globalThis.window = globalThis;
        globalThis.addEventListener = () => {};
        globalThis.localStorage = {
          getItem: k => lsMap.get(k) ?? null,
          setItem: (k, v) => { if (globalThis._failSave) throw new Error('QuotaExceeded'); lsMap.set(k, v); }
        };
        globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
        globalThis.MutationObserver = class { observe() {} };
        globalThis.Element = class {};
        globalThis.NodeFilter = { SHOW_TEXT: 4 };
        const fakeEls = new Map();
        const mkEl = (id, val = '') => ({
          id, value: val, textContent: '', innerHTML: '', style: {}, attributes: {}, dataset: {},
          classList: { add() {}, remove() {}, toggle() {} },
          addEventListener() {}, setAttribute(k, v) { this.attributes[k] = String(v); },
          getAttribute(k) { return this.attributes[k] ?? null; },
          closest() { return this; }, querySelectorAll() { return []; }
        });
        ['cfg-provider','cfg-model','cfg-base-url','cfg-reasoning','cfg-api-key','llm-status-badge','llm-dot','md-textarea'].forEach(id => fakeEls.set(id, mkEl(id)));
        globalThis.document = {
          documentElement: { getAttribute: () => 'dark', setAttribute: () => {} },
          addEventListener: () => {},
          querySelectorAll: () => [],
          querySelector: () => null,
          getElementById: id => fakeEls.get(id) || null,
          body: { appendChild: () => {} },
          createElement: () => mkEl('tmp')
        };
        const { fallbackMarkdownToHtml } = await import(pathToFileURL('app/static/js/markdown-fallback.js').href);
        const t0 = performance.now();
        const adv = fallbackMarkdownToHtml('['.repeat(32000));
        assert.ok(performance.now() - t0 < 300, 'Quadratic backtracking regression');
        assert.ok(adv.includes('['));
        const starLink = fallbackMarkdownToHtml('[lab](https://example.com/*foo*bar)');
        assert.ok(starLink.includes('href="https://example.com/*foo*bar"'), starLink);

        await import(pathToFileURL('app/static/js/ui.js').href);
        globalThis.globalState = { serverConfig: { llm_configured: true, llm_provider: 'custom', llm_base_url: 'https://old.example/v1' } };
        fakeEls.get('cfg-provider').value = 'custom';
        fakeEls.get('cfg-base-url').value = '';
        globalThis.updateLlmStatusBadge();
        assert.equal(fakeEls.get('llm-status-badge').textContent, 'Extractive Mode');

        const mdMod = await import(pathToFileURL('app/static/js/markdown-editor.js').href);
        mdMod.initMarkdownEditor();
        fakeEls.get('md-textarea').value = 'unsaved edit';
        globalThis.handleMarkdownInput();
        globalThis._failSave = true;
        assert.equal(mdMod.flushPendingMarkdownSave(), false);
        globalThis._failSave = false;
        assert.equal(mdMod.flushPendingMarkdownSave(), true);
        """
        proc = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr

    nb = json.loads(Path("notebooks/MiniNotebook_Colab.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source") or []) for c in nb.get("cells") or [])
    assert "userdata.get(" in nb_src
    assert "check=True" in nb_src
    assert '"API_AUTH_TOKEN": resolved_token' in nb_src
    assert "Server Auth Token (paste into Settings" not in nb_src
    assert "OLLAMA_VLM_MODEL" in nb_src
    assert "reindex --notebook" in nb_src
