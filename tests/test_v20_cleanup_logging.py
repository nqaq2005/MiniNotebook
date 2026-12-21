import logging
import threading
from pathlib import Path
from typing import List

import httpx
import pytest

from app.jobs import _BackgroundJobManager
from src.agent.nodes import LLMClient
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.pipeline import cleanup_paper_disk_files
from src.models.schemas import PaperMetadata, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync
from src.storage.notebook_manager import NotebookManager


def _make_engine(tmp_path: Path, lr) -> LightRAGEngine:
    return LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(dimension=64),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "graph.json"),
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=lr,
    )


def test_rollback_enqueues_failed_lightrag_deletions_and_retries(tmp_path: Path, caplog):
    deleted: List[str] = []
    fail_mode = {"active": True}

    class _FlakyLR:
        async def adelete_by_doc_id(self, did: str):
            if fail_mode["active"]:
                if did == "doc_exc":
                    raise RuntimeError("boom")
                return {"status": "error"}
            deleted.append(did)
            return {"status": "success"}

    engine = _make_engine(tmp_path, _FlakyLR())
    try:
        prev_snap = engine._sidecar.export_snapshot()
        with caplog.at_level(logging.WARNING):
            engine._rollback_failed_commit("p1", ["doc_exc", "doc_bad"], prev_snap)

        assert any("doc_exc" in r.message and "boom" in r.message for r in caplog.records)
        assert any("doc_bad" in r.message and "non-OK" in r.message for r in caplog.records)
        assert set(engine._sidecar.pending_deletions) == {"doc_exc", "doc_bad"}

        # Reload from disk to confirm pending deletions were persisted atomically
        engine._sidecar.load()
        assert set(engine._sidecar.pending_deletions) == {"doc_exc", "doc_bad"}

        # Recover backend and retry
        fail_mode["active"] = False
        engine._flush_pending_stale_deletions()
        assert set(deleted) == {"doc_exc", "doc_bad"}
        assert engine._sidecar.pending_deletions == []
    finally:
        engine.close()


def test_verify_failure_preserves_pending_deletion_across_rollback(tmp_path: Path, caplog, monkeypatch):
    class _Status:
        async def get_by_ids(self, ids):
            return [{"status": "failed"} for _ in ids]

    class _FailDeleteLR:
        doc_status = _Status()

        async def ainsert(self, texts, ids=None):
            return None

        async def adelete_by_doc_id(self, did: str):
            raise RuntimeError("delete-failed")

    engine = _make_engine(tmp_path, _FailDeleteLR())
    try:
        pdf = tmp_path / "broken.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%fake\n")
        chunk = SectionChunk(
            chunk_id="broken_sec0_0",
            paper_id="broken",
            paper_title="Broken",
            section_title="Intro",
            page_numbers=[1],
            content="sample text",
        )
        monkeypatch.setattr(
            engine.parser, "parse_pdf_to_pages", lambda pdf_path, paper_id: [{"page": 1, "text": "sample text"}]
        )
        monkeypatch.setattr(
            engine.chunker, "chunk_paper_with_parents", lambda paper, pages_data: ([chunk], {})
        )

        with caplog.at_level(logging.WARNING):
            with pytest.raises(RuntimeError, match="failed to index"):
                engine.ingest_local_pdf(pdf, title="Broken")

        assert any("delete-failed" in r.message for r in caplog.records)
        assert "broken_sec0_0" in engine._sidecar.pending_deletions
        assert "broken_sec0_0" not in engine.chunks_by_id
    finally:
        engine.close()


def test_notebook_manager_logs_corrupt_disk_counts(tmp_path: Path, caplog):
    data_dir = tmp_path / "data"
    nm = NotebookManager(data_dir=data_dir)
    created = nm.create_notebook("Corrupt NB", notebook_id="corrupt_nb")
    nb_root = data_dir / "notebooks" / created["notebook_id"]

    cg_path = nb_root / "citation_graph" / "graph.json"
    cg_path.parent.mkdir(parents=True, exist_ok=True)
    cg_path.write_text("{not valid json", encoding="utf-8")

    sc_path = nb_root / "lightrag_storage" / "model_8" / LightRAGEngine.SIDECAR_FILENAME
    sc_path.parent.mkdir(parents=True, exist_ok=True)
    sc_path.write_text("{broken sidecar", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        nbs = nm.list_notebooks()

    assert any(n["notebook_id"] == "corrupt_nb" and n["ingested_papers"] == 0 and n["indexed_chunks"] == 0 for n in nbs)
    assert any(str(cg_path) in r.message for r in caplog.records)
    assert any(str(sc_path) in r.message for r in caplog.records)


def test_cleanup_paper_disk_files_logs_and_returns_failed_paths(tmp_path: Path, caplog, monkeypatch):
    raw_dir = tmp_path / "raw"
    parsed_dir = tmp_path / "parsed"
    raw_dir.mkdir()
    parsed_dir.mkdir()
    pdf_path = raw_dir / "p1.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    def _boom_unlink(self, missing_ok=False):
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(Path, "unlink", _boom_unlink)
    with caplog.at_level(logging.WARNING):
        failed = cleanup_paper_disk_files("p1", raw_pdf_dir=raw_dir, parsed_md_dir=parsed_dir)

    assert failed == [str(pdf_path)]
    assert any(str(pdf_path) in r.message and "read-only" in r.message for r in caplog.records)


def test_citation_graph_openalex_enrichment_logs_warning(tmp_path: Path, caplog, monkeypatch):
    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(
        PaperMetadata(
            paper_id="2401.00001",
            title="Test",
            authors=["A"],
            published_date="2024-01-01",
            abstract="",
            openalex_id="W1",
        )
    )
    cg.graph.add_node("W2", title="", ingested=False)
    cg.graph.add_edge("2401.00001", "W2")

    class _BoomClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, *args, **kwargs):
            raise RuntimeError("network unreachable")

    monkeypatch.setattr(httpx, "Client", _BoomClient)
    with caplog.at_level(logging.WARNING):
        updated = cg.resolve_reference_titles()

    assert updated == 0
    assert any("network unreachable" in r.message for r in caplog.records)


def test_job_manager_logs_cancel_cleanup_failure(caplog):
    jm = _BackgroundJobManager(max_workers=1)
    started = threading.Event()
    release = threading.Event()

    def _blocker():
        started.set()
        release.wait(timeout=5.0)
        return {"ok": True}

    def _bad_cleanup():
        raise RuntimeError("cleanup-kaboom")

    try:
        jm.submit("ingest", "run", _blocker, notebook_id="nb1")
        assert started.wait(timeout=2.0)
        jm.submit("upload", "queued", lambda: {"ok": True}, notebook_id="nb2", on_cancel=_bad_cleanup)
        with caplog.at_level(logging.WARNING):
            token = jm.begin_notebook_delete("nb2", timeout=2.0)
            jm.end_notebook_delete("nb2", token)
        assert any("cleanup-kaboom" in r.message for r in caplog.records)
    finally:
        release.set()
        jm.shutdown(timeout=3.0)


def test_drive_sync_corrupt_manifest_logs_warning(tmp_path: Path, caplog):
    remote = tmp_path / "remote"
    remote.mkdir()
    manifest = remote / DriveSync.MANIFEST_NAME
    manifest.write_text("{corrupt", encoding="utf-8")

    sync = DriveSync(remote_root=remote, targets=[])
    with caplog.at_level(logging.WARNING):
        loaded = sync._load_manifest()

    assert loaded == {}
    assert any(str(manifest) in r.message for r in caplog.records)
