import asyncio
from concurrent.futures import Future
import hashlib
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from app import server as srv
from cli import _resolve_existing_arxiv_id_for_pdf
from src.agent.nodes import LLMClient
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.arxiv_html_parser import _LatexmlContentParser
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import allocate_local_paper_ids
from src.models.schemas import PaperMetadata
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncTarget
from src.storage.notebook_manager import NotebookManager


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


def test_v19_server_delete_ownership_post_admission_and_failed_submit(tmp_path: Path, monkeypatch):
    """Major #1 & #2 + Minor #20, #22, #23, #24, #25: delete token exclusivity, no resurrection, failed submit cleanup, active embedder counts."""
    # Minor #22 & #23: effective model resolution and get_workspace refresh/eviction
    monkeypatch.setattr(settings, "embedding_backend", "qwen")
    monkeypatch.setattr(settings, "embedding_model", "intfloat/multilingual-e5-large")
    nm = NotebookManager(data_dir=tmp_path / "data")
    nb = nm.create_notebook("Custom NB", notebook_id="custom-nb")
    assert nb["notebook_id"] == "custom-nb"
    # Create a sidecar under Qwen3-Embedding-0.6B_* without initializing embedder
    _, _, _, _, lr_base = nm._dirs_for("custom-nb")
    sc_dir = lr_base / "Qwen_Qwen3-Embedding-0.6B_1024"
    sc_dir.mkdir(parents=True, exist_ok=True)
    (sc_dir / LightRAGEngine.SIDECAR_FILENAME).write_text('{"chunks_by_id": {"c1": {}, "c2": {}}}', encoding="utf-8")
    # Also place a newer-mtime fastembed sidecar that shouldn't beat the configured qwen model
    old_dir = lr_base / "intfloat_multilingual-e5-large_1024"
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / LightRAGEngine.SIDECAR_FILENAME).write_text('{"chunks_by_id": {"x1": {}}}', encoding="utf-8")
    listed = [n for n in nm.list_notebooks() if n["notebook_id"] == "custom-nb"][0]
    assert listed["indexed_chunks"] == 2

    # Refresh registry & evict externally deleted notebook
    ws_cached = nm.get_workspace("custom-nb")
    nm.rename_notebook("custom-nb", "Renamed Outside")
    assert nm.get_workspace("custom-nb").title == "Renamed Outside"
    assert ws_cached.title == "Renamed Outside"

    # Minor #24 & #25: staging outside notebooks/ and retryable delete on OSError
    orig_rmtree = shutil.rmtree
    fail_once = {"flag": True}

    def _flaky_rmtree(path, *a, **kw):
        assert Path(path).parent.name == ".deleting_notebooks"
        assert Path(path).parent.parent == nm.data_dir
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise OSError("locked dir")
        return orig_rmtree(path, *a, **kw)

    monkeypatch.setattr(shutil, "rmtree", _flaky_rmtree)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        nm.delete_notebook("custom-nb")
    assert nm.has_notebook_or_pending_cleanup("custom-nb")
    assert "custom-nb" not in {n["notebook_id"] for n in nm.list_notebooks()}
    # Retry completes cleanup
    res_retry = nm.delete_notebook("custom-nb")
    assert res_retry == {"notebook_id": "custom-nb", "deleted": True}
    assert not nm.has_notebook_or_pending_cleanup("custom-nb")
    monkeypatch.setattr(shutil, "rmtree", orig_rmtree)

    # Major #1 & #2 & Minor #20 on server JobManager + HTTP routes
    orig_mgr = srv.job_manager
    orig_nm = srv.notebook_manager
    jm = srv._BackgroundJobManager(max_workers=1)
    monkeypatch.setattr(srv, "job_manager", jm)
    monkeypatch.setattr(srv, "notebook_manager", nm)
    try:
        nm.create_notebook("Del Race", notebook_id="del-race")
        tok = jm.begin_notebook_delete("del-race", timeout=0.2)
        with pytest.raises(srv.HTTPException) as ei:
            jm.begin_notebook_delete("del-race", timeout=0.05)
        assert ei.value.status_code == 409
        # Wrong token cannot release owner's lock
        jm.end_notebook_delete("del-race", "wrong-token")
        assert "del-race" in jm._deleting_notebooks
        jm.end_notebook_delete("del-race", tok)
        assert "del-race" not in jm._deleting_notebooks

        # Minor #20: executor.submit failure cleans _jobs and _cancel_cleanups
        monkeypatch.setattr(jm._executor, "submit", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("pool broken")))
        with pytest.raises(RuntimeError, match="pool broken"):
            jm.submit("ingest", "s", lambda: {}, notebook_id="del-race", on_cancel=lambda: None)
        assert jm._jobs == {}
        assert jm._cancel_cleanups == {}

        # Major #2: deleted notebook rejects upload/ingest without recreating raw_pdfs
        nm.delete_notebook("del-race")
        client = TestClient(srv.app)
        resp_up = client.post(
            "/api/upload",
            data={"notebook_id": "del-race"},
            files={"file": ("ghost.pdf", b"%PDF-1.4\nx", "application/pdf")},
        )
        assert resp_up.status_code == 404
        assert not (nm.notebooks_root / "del-race").exists()
    finally:
        jm.shutdown(timeout=1.0)
        nm.close_all()
        monkeypatch.setattr(srv, "job_manager", orig_mgr)
        monkeypatch.setattr(srv, "notebook_manager", orig_nm)


def test_v19_drive_sync_stream_hash_conflicts_and_timer_gen(tmp_path: Path, monkeypatch):
    """Major #9 & #10 + Minor #16, #17, #18, #24: stream-hash accuracy, hash conflict checks, stale timer abort, deleting exclusion."""
    local_dir = tmp_path / "local"
    remote_dir = tmp_path / "drive"
    (local_dir / "raw_pdfs").mkdir(parents=True)
    (local_dir / ".deleting_notebooks").mkdir(parents=True)
    (local_dir / ".deleting_notebooks" / "stale.bin").write_bytes(b"ignore-me")

    sync = DriveSync(
        remote_root=remote_dir,
        targets=[
            SyncTarget("raw_pdfs", local_dir / "raw_pdfs"),
            SyncTarget("root_check", local_dir),
        ],
        debounce_seconds=0.05,
    )
    # Minor #24: .deleting_* dirs are excluded
    root_files = sync._iter_files(local_dir)
    assert not any(".deleting_" in k for k in root_files)

    sync = DriveSync(remote_root=remote_dir, targets=[SyncTarget("raw_pdfs", local_dir / "raw_pdfs")], debounce_seconds=0.05)
    rem_pdfs = remote_dir / "raw_pdfs"
    rem_pdfs.mkdir(parents=True)
    (rem_pdfs / "paper.txt").write_bytes(b"AAAA")
    st_before = (rem_pdfs / "paper.txt").stat()

    # Major #9: simulate concurrent remote modification between initial hash scan and _atomic_copy during pull()
    orig_copy = DriveSync._atomic_copy

    def _racy_copy(src: Path, dst: Path):
        if src.name == "paper.txt" and dst.parent == (local_dir / "raw_pdfs"):
            src.write_bytes(b"BBBB")  # same size, modified content right before copy!
        return orig_copy(src, dst)

    monkeypatch.setattr(DriveSync, "_atomic_copy", staticmethod(_racy_copy))
    rep_pull = sync.pull()
    assert rep_pull.ok
    b_sha = hashlib.sha256(b"BBBB").hexdigest()
    assert (local_dir / "raw_pdfs" / "paper.txt").read_bytes() == b"BBBB"
    assert sync._synced_local_hashes["raw_pdfs"]["paper.txt"] == b_sha
    assert sync._pulled_versions["raw_pdfs"]["paper.txt"][2] == b_sha
    monkeypatch.setattr(DriveSync, "_atomic_copy", staticmethod(orig_copy))

    # Major #10 (push overwrite): same-size & same-mtime remote tamper detected via hash
    obs = sync._pulled_versions["raw_pdfs"]["paper.txt"]
    (rem_pdfs / "paper.txt").write_bytes(b"CCCC")
    import os
    os.utime(rem_pdfs / "paper.txt", ns=(obs[1], obs[1]))
    # Keep local unchanged so conflict triggers despite identical size/mtime
    (local_dir / "raw_pdfs" / "paper.txt").write_bytes(b"BBBB")
    os.utime(local_dir / "raw_pdfs" / "paper.txt", ns=(obs[1] + 5_000_000_000, obs[1] + 5_000_000_000))
    rep_conflict = sync.push()
    assert any("conflict" in e for e in rep_conflict.errors)
    assert (rem_pdfs / "paper.txt").read_bytes() == b"CCCC"

    # Restore baseline for tracked-deletion conflict test
    (local_dir / "raw_pdfs" / "paper.txt").write_bytes(b"CCCC")
    assert sync.pull().ok
    obs2 = sync._pulled_versions["raw_pdfs"]["paper.txt"]
    (rem_pdfs / "paper.txt").write_bytes(b"DDDD")
    os.utime(rem_pdfs / "paper.txt", ns=(obs2[1], obs2[1]))
    (local_dir / "raw_pdfs" / "paper.txt").unlink()
    rep_del_conflict = sync.push()
    assert any("delete raw_pdfs/paper.txt" in e and "conflict" in e for e in rep_del_conflict.errors)
    assert (rem_pdfs / "paper.txt").exists()

    # Minor #16 & #17: stale _timer_fire and close() abort without calling push()
    push_calls = {"n": 0}
    orig_push = sync.push

    def _counting_push(*a, **kw):
        push_calls["n"] += 1
        return orig_push(*a, **kw)

    monkeypatch.setattr(sync, "push", _counting_push)
    sync.schedule_push()
    stale_gen = sync._timer_gen
    sync.flush()
    assert push_calls["n"] == 1
    sync._timer_fire(stale_gen)
    assert push_calls["n"] == 1
    sync.close()
    sync._timer_fire(sync._timer_gen)
    assert push_calls["n"] == 1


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


def test_v19_frontend_chat_markdown_i18n_and_css_fixes():
    """Major #3 & #4 + Minor #21, #26, #27, #28: JS inline citations, finish recovery, autosave retention, notebook delete flush, i18n attrs & default title, offline CSS."""
    comp_css = Path("app/static/css/components.css").read_text(encoding="utf-8")
    assert ":where(.icon-btn, .chip, .btn-outline, .btn-fill)" in comp_css

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable")

    js = r"""
    import assert from 'node:assert/strict';
    import { pathToFileURL } from 'node:url';

    const lsMap = new Map();
    globalThis.window = globalThis;
    globalThis.addEventListener = () => {};
    globalThis.localStorage = {
      getItem: k => lsMap.get(k) ?? null,
      setItem: (k, v) => { if (globalThis._failSave) throw new Error('QuotaExceeded'); lsMap.set(k, v); },
      removeItem: k => lsMap.delete(k)
    };
    globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
    globalThis.MutationObserver = class { observe() {} };
    globalThis.Element = class {};
    globalThis.NodeFilter = { SHOW_TEXT: 4 };
    globalThis.confirm = () => true;
    let lastAlert = null;
    globalThis.alert = msg => { lastAlert = msg; };

    function mkEl(tag, id = '') {
      const el = {
        tagName: tag.toUpperCase(),
        id,
        nodeType: 1,
        value: '',
        textContent: '',
        _innerHTML: '',
        childNodes: [],
        style: {},
        attributes: {},
        dataset: {},
        classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
        addEventListener() {},
        removeEventListener() {},
        setAttribute(k, v) {
          this.attributes[k] = String(v);
          if (k.startsWith('data-')) {
            const dk = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
            this.dataset[dk] = String(v);
          }
        },
        getAttribute(k) { return this.attributes[k] ?? null; },
        appendChild(c) { this.childNodes.push(c); return c; },
        replaceChild(n, o) { const i = this.childNodes.indexOf(o); if (i >= 0) this.childNodes[i] = n; },
        closest() { return null; },
        querySelectorAll() { return []; },
        querySelector() { return null; }
      };
      Object.defineProperty(el, 'innerHTML', {
        get() {
          if (this.childNodes.length) {
            return this.childNodes.map(c => c.nodeType === 3 ? c.nodeValue : (c.outerHTML || c.innerHTML || '')).join('');
          }
          return this._innerHTML;
        },
        set(v) { this._innerHTML = String(v); this.childNodes = []; }
      });
      return el;
    }

    const fakeEls = new Map();
    [
      'md-textarea', 'md-doc-title', 'md-save-indicator', 'md-stat-words', 'md-stat-chars', 'md-stat-lines',
      'notebook-current-label', 'overview-title', 'notebook-menu-list', 'question-input',
      'paper-filter', 'cfg-language', 'lang-btn-vi', 'lang-btn-en', 'llm-status-badge', 'llm-dot'
    ].forEach(id => fakeEls.set(id, mkEl(id.includes('textarea') ? 'textarea' : 'div', id)));
    fakeEls.get('paper-filter').setAttribute('placeholder', 'Lọc nguồn...');
    fakeEls.get('paper-filter').closest = sel => (String(sel || '').includes('input') ? fakeEls.get('paper-filter') : null);
    const nbLabel = fakeEls.get('notebook-current-label');
    nbLabel.dataset.notebookId = 'default';
    nbLabel.dataset.rawTitle = 'Sổ tay nghiên cứu';
    nbLabel.textContent = 'Sổ tay nghiên cứu';
    nbLabel.closest = sel => (String(sel || '').includes('[data-no-i18n]') ? nbLabel : null);

    const bodyEl = Object.assign(mkEl('body'), {
      appendChild() {},
      querySelectorAll: sel => (sel === '*' ? [fakeEls.get('paper-filter'), nbLabel] : [])
    });

    globalThis.document = {
      documentElement: { getAttribute: () => 'dark', setAttribute: () => {}, lang: 'vi' },
      title: 'MiniNotebook',
      addEventListener: () => {},
      querySelectorAll: sel => {
        if (sel.includes('#notebook-current-label')) return [nbLabel];
        if (sel === '*') return [fakeEls.get('paper-filter'), nbLabel];
        return [];
      },
      querySelector: () => null,
      getElementById: id => fakeEls.get(id) || null,
      body: bodyEl,
      createElement: tag => mkEl(tag),
      createTextNode: txt => ({ nodeType: 3, nodeValue: String(txt) }),
      createDocumentFragment: () => ({
        nodeType: 11, childNodes: [],
        appendChild(c) { this.childNodes.push(c); return c; }
      }),
      createTreeWalker: () => ({ nextNode: () => null })
    };

    globalThis.globalState = { currentNotebookId: 'default', papers: [{ paper_id: '2305.14314', title: 'Tree' }], notebooks: [] };

    // Major #3: formatInlineCitations with spans / createRange must NOT throw ReferenceError on _findInlineCitations
    const chatMod = await import(pathToFileURL('app/static/js/chat.js').href);
    const blk = mkEl('p');
    const txtNode = { nodeType: 3, nodeValue: '[2305.14314: Methods, p.4]', parentElement: blk };
    globalThis.document.createTreeWalker = (root) => {
      if (root === blk) {
        let done = false;
        return { nextNode: () => (done ? null : (done = true, txtNode)) };
      }
      return { nextNode: () => null };
    };
    let rangeInserted = false;
    globalThis.document.createRange = () => ({
      setStart() {}, setEnd() {}, deleteContents() {},
      insertNode() { rangeInserted = true; }
    });
    const origCreateEl = globalThis.document.createElement;
    globalThis.document.createElement = tag => {
      const el = origCreateEl(tag);
      el.querySelectorAll = sel => (sel.startsWith('p,') ? [blk] : []);
      return el;
    };
    chatMod.formatInlineCitations('<p>[2305.14314: <strong>Methods</strong>, p.4]</p>');
    assert.equal(rangeInserted, true);

    // Also verify renderAnswerHtml + chat.js try/finally structure around view.finish()
    const chatSrc = await import('node:fs').then(fs => fs.readFileSync('app/static/js/chat.js', 'utf8'));
    assert.ok(!chatSrc.includes('_findInlineCitations('), 'Undefined _findInlineCitations still present');
    assert.ok(chatSrc.includes('try {\n      view.finish();\n    } finally {\n      window.activeController = null;'), 'Missing try/finally around view.finish()');

    // Major #4 & Minor #27: 300ms autosave failure retains pending state, blocking active notebook delete
    const mdMod = await import(pathToFileURL('app/static/js/markdown-editor.js').href);
    const nbMod = await import(pathToFileURL('app/static/js/notebooks.js').href);
    await import(pathToFileURL('app/static/js/i18n.js').href);

    mdMod.initMarkdownEditor();
    let capturedCb = null;
    const origSetTimeout = globalThis.setTimeout;
    const origClearTimeout = globalThis.clearTimeout;
    globalThis.setTimeout = (cb) => { capturedCb = cb; return 99; };
    globalThis.clearTimeout = () => {};

    fakeEls.get('md-textarea').value = 'critical unsaved note';
    globalThis.handleMarkdownInput();
    assert.equal(typeof capturedCb, 'function');
    globalThis._failSave = true;
    capturedCb();
    assert.ok(fakeEls.get('md-save-indicator').innerHTML.includes('Chưa lưu') || fakeEls.get('md-save-indicator').innerHTML.includes('Unsaved'));
    assert.equal(mdMod.flushPendingMarkdownSave(), false);

    // Minor #27: delete active custom notebook is aborted when flush fails
    globalThis.globalState.currentNotebookId = 'proj-x';
    lastAlert = null;
    await nbMod.confirmDeleteNotebook('proj-x');
    assert.ok(lastAlert && lastAlert.length > 0);

    // Recover once storage frees up
    globalThis._failSave = false;
    assert.equal(mdMod.flushPendingMarkdownSave(), true);
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;

    // Minor #26 & #28: EN translation updates input placeholder & unrenamed default title, leaves custom title untouched
    globalThis.globalState.currentNotebookId = 'default';
    globalThis.setLanguage('en');
    assert.equal(fakeEls.get('paper-filter').getAttribute('placeholder'), 'Filter sources...');
    assert.equal(nbLabel.textContent, 'Research notebook');
    assert.equal(nbMod.formatNotebookDisplayTitle('default', 'Nguồn'), 'Nguồn');
    """
    proc = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
