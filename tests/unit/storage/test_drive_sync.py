import hashlib
import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app import server as srv
from src.agent.nodes import (
    LLMClient,
)
from src.config import Settings, settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import _SOURCE_TAG_LINE_RE, LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncReport, SyncTarget


def _make_sync(tmp_path: Path, debounce_seconds: float = 0.05) -> DriveSync:
    drive_parent = tmp_path / "drive"
    drive_parent.mkdir(parents=True, exist_ok=True)
    return DriveSync(
        remote_root=drive_parent / "MiniNotebook",
        targets=[
            SyncTarget("raw_pdfs", tmp_path / "local" / "raw_pdfs"),
            SyncTarget("vector_db", tmp_path / "local" / "vector_db"),
        ],
        debounce_seconds=debounce_seconds,
    )


def test_b10_b11_rerank_clamp_source_tag_nested_and_sync_pull(tmp_path: Path, monkeypatch):
    """B10 & B11b-c: rerank_score <= 1.0, nested SOURCE_TAG stripped cleanly, and sync/pull reloads on copied > 0."""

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


def test_bug21_26_drivesync_nested_path_and_last_file_deletion(tmp_path: Path):
    local_raw = tmp_path / "local" / "raw_pdfs"
    local_raw.mkdir(parents=True, exist_ok=True)
    # Multi-level uncreated remote path (Bug 21)
    nested_remote = tmp_path / "deep" / "nested" / "drive_backup"
    sync = DriveSync(
        remote_root=nested_remote,
        targets=[SyncTarget(name="raw_pdfs", local_path=local_raw)],
    )
    (local_raw / "only_paper.pdf").write_bytes(b"%PDF-1.4 last")
    assert sync.push().ok
    assert (nested_remote / "raw_pdfs" / "only_paper.pdf").exists()

    # After pull(), deleting the last remaining file deletes it on Drive too (Bug 26)
    assert sync.pull().ok
    (local_raw / "only_paper.pdf").unlink()
    rep = sync.push()
    assert rep.ok
    assert rep.deleted == 1
    assert not (nested_remote / "raw_pdfs" / "only_paper.pdf").exists()


def test_audit_sync_pull_reloads_graph_and_lightrag_sidecar(tmp_path, monkeypatch):
    """POST /api/sync/pull must reload citation_graph and lightrag_engine sidecar cleanly."""
    from fastapi.testclient import TestClient

    from src.indexing.citation_graph import CitationGraphStore
    from src.models.schemas import PaperMetadata, SectionChunk
    from src.storage.drive_sync import SyncReport
    from tests.helpers import FakeLightRAG

    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(PaperMetadata(paper_id="2401.00001", title="Old Paper"))
    cg.save()

    engine = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=FakeLightRAG(),
    )
    try:
        engine.chunks_by_id["c1"] = SectionChunk(
            chunk_id="c1", paper_id="2401.00001", paper_title="Old Paper", section_title="Intro", page_numbers=[1], content="hello"
        )
        engine._save_sidecar()

        class _FakeSync:
            def pull(self, hooks=None):
                (tmp_path / "graph.json").unlink(missing_ok=True)
                engine.sidecar_path.unlink(missing_ok=True)
                return SyncReport()

        monkeypatch.setattr(srv, "drive_sync", _FakeSync())
        monkeypatch.setattr(srv, "citation_graph", cg)
        monkeypatch.setattr(srv, "lightrag_engine", engine)

        client = TestClient(srv.app)
        resp = client.post("/api/sync/pull")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True
        assert cg.graph.number_of_nodes() == 0
        assert engine.chunks_by_id == {}
    finally:
        engine.close()


def test_push_copies_writes_manifest_and_excludes_temp_files(tmp_path: Path):
    sync = _make_sync(tmp_path)
    raw_dir = tmp_path / "local" / "raw_pdfs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "2305.14314.pdf").write_bytes(b"%PDF-1.4 content")
    (raw_dir / ".lock").write_text("locked", encoding="utf-8")
    (raw_dir / "x.json.tmp").write_text("temp", encoding="utf-8")
    pycache = raw_dir / "__pycache__"
    pycache.mkdir()
    (pycache / "a.pyc").write_bytes(b"pyc")

    report = sync.push()
    assert report.ok
    assert report.copied == 1

    remote_raw = tmp_path / "drive" / "MiniNotebook" / "raw_pdfs"
    assert (remote_raw / "2305.14314.pdf").read_bytes() == b"%PDF-1.4 content"
    assert not (remote_raw / ".lock").exists()
    assert not (remote_raw / "x.json.tmp").exists()
    assert not (remote_raw / "__pycache__").exists()
    assert not list((tmp_path / "drive" / "MiniNotebook").rglob("*.mnsync-tmp"))

    manifest_path = tmp_path / "drive" / "MiniNotebook" / DriveSync.MANIFEST_NAME
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["targets"]["raw_pdfs"] == ["2305.14314.pdf"]


def test_second_push_skips_unchanged_files(tmp_path: Path):
    sync = _make_sync(tmp_path)
    raw_dir = tmp_path / "local" / "raw_pdfs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "paper.pdf").write_bytes(b"%PDF-1.4 data")

    first = sync.push()
    assert first.copied == 1

    second = sync.push()
    assert second.ok
    assert second.copied == 0
    assert second.skipped >= 1


def test_pull_restores_into_fresh_local_and_preserves_local_only_files(tmp_path: Path):
    sync1 = _make_sync(tmp_path)
    raw_dir1 = tmp_path / "local" / "raw_pdfs"
    raw_dir1.mkdir(parents=True, exist_ok=True)
    (raw_dir1 / "remote_paper.pdf").write_bytes(b"%PDF-1.4 remote")
    assert sync1.push().ok

    fresh_local = tmp_path / "fresh_local"
    (fresh_local / "raw_pdfs").mkdir(parents=True, exist_ok=True)
    (fresh_local / "raw_pdfs" / "local_only.pdf").write_bytes(b"%PDF-1.4 local")

    sync2 = DriveSync(
        remote_root=tmp_path / "drive" / "MiniNotebook",
        targets=[
            SyncTarget("raw_pdfs", fresh_local / "raw_pdfs"),
            SyncTarget("vector_db", fresh_local / "vector_db"),
        ],
    )
    pull_rep = sync2.pull()
    assert pull_rep.ok
    assert pull_rep.copied == 1
    assert (fresh_local / "raw_pdfs" / "remote_paper.pdf").read_bytes() == b"%PDF-1.4 remote"
    assert (fresh_local / "raw_pdfs" / "local_only.pdf").read_bytes() == b"%PDF-1.4 local"


def test_tracked_deletion_removes_only_manifest_files_after_pull(tmp_path: Path):
    sync = _make_sync(tmp_path)
    raw_dir = tmp_path / "local" / "raw_pdfs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "keep.pdf").write_bytes(b"keep")
    (raw_dir / "remove_me.pdf").write_bytes(b"remove")
    assert sync.push().ok

    # Untracked remote file added directly on Drive AFTER pull (must stay absent locally during push)
    remote_raw = tmp_path / "drive" / "MiniNotebook" / "raw_pdfs"
    assert sync.pull().ok
    (remote_raw / "untracked_remote.pdf").write_bytes(b"manual")
    (raw_dir / "remove_me.pdf").unlink()

    rep = sync.push()
    assert rep.ok
    assert rep.deleted == 1
    assert not (remote_raw / "remove_me.pdf").exists()
    assert (remote_raw / "keep.pdf").exists()
    assert (remote_raw / "untracked_remote.pdf").exists()


def test_fresh_vm_safety_blocks_deletion_without_pull_or_nonempty_local(tmp_path: Path):
    sync1 = _make_sync(tmp_path)
    raw_dir = tmp_path / "local" / "raw_pdfs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "important.pdf").write_bytes(b"important")
    assert sync1.push().ok

    # Simulate a fresh VM (no pull called, local raw_pdfs empty)
    (raw_dir / "important.pdf").unlink()
    sync2 = _make_sync(tmp_path)
    rep = sync2.push()

    assert not rep.ok
    assert len(rep.errors) >= 1
    assert (tmp_path / "drive" / "MiniNotebook" / "raw_pdfs" / "important.pdf").exists()


def test_schedule_push_debounce_and_flush(tmp_path: Path, monkeypatch):
    import src.storage.drive_sync as ds_mod

    created_timers = []

    class _FakeTimer:
        def __init__(self, interval, fn, args=(), kwargs=None):
            self.interval = interval
            self.fn = fn
            self.args = args
            self.kwargs = kwargs or {}
            self.daemon = False
            self._alive = False
            self.cancelled = False
            created_timers.append(self)

        def start(self):
            self._alive = True

        def cancel(self):
            self.cancelled = True
            self._alive = False

        def is_alive(self):
            return self._alive and not self.cancelled

    monkeypatch.setattr(ds_mod.threading, "Timer", _FakeTimer)

    sync = _make_sync(tmp_path, debounce_seconds=0.5)
    raw_dir = tmp_path / "local" / "raw_pdfs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "debounced.pdf").write_bytes(b"pdf")

    sync.schedule_push()
    sync.schedule_push()
    assert len(created_timers) == 2
    assert created_timers[0].cancelled is True
    assert sync.status()["pending"] is True

    rep = sync.flush()
    assert rep.ok
    assert sync.status()["pending"] is False
    assert (tmp_path / "drive" / "MiniNotebook" / "raw_pdfs" / "debounced.pdf").exists()


def test_from_settings_disabled_and_enabled(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "drive_sync_dir", "")
    assert DriveSync.from_settings() is None

    remote_dir = tmp_path / "drive_backup"
    monkeypatch.setattr(settings, "drive_sync_dir", str(remote_dir))
    monkeypatch.setattr(settings, "drive_sync_include_models", False)
    sync = DriveSync.from_settings()
    assert sync is not None
    names = [t.name for t in sync.targets]
    assert "raw_pdfs" in names
    assert "lightrag_storage" in names
    assert "models_cache" not in names


def test_push_honors_registered_target_lock(tmp_path: Path):
    sync = _make_sync(tmp_path)
    vdb_dir = tmp_path / "local" / "vector_db"
    vdb_dir.mkdir(parents=True, exist_ok=True)
    (vdb_dir / "meta.json").write_text("{}", encoding="utf-8")

    lock = threading.Lock()
    sync.register_lock("vector_db", lock)

    lock.acquire()
    worker = threading.Thread(target=sync.push)
    worker.start()
    time.sleep(0.2)
    assert worker.is_alive()

    lock.release()
    worker.join(timeout=3.0)
    assert not worker.is_alive()
    assert (tmp_path / "drive" / "MiniNotebook" / "vector_db" / "meta.json").exists()


def test_config_data_dir_derivation_and_explicit_override(tmp_path: Path, monkeypatch):
    for var in (
        "DATA_DIR",
        "RAW_PDF_DIR",
        "PARSED_MD_DIR",
        "VECTOR_DB_DIR",
        "CITATION_GRAPH_PATH",
        "MODELS_CACHE_DIR",
        "LIGHTRAG_WORKING_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = Settings(_env_file=None, data_dir=tmp_path)
    assert cfg.raw_pdf_dir == tmp_path / "raw_pdfs"
    assert cfg.lightrag_working_dir == tmp_path / "lightrag_storage"
    assert cfg.citation_graph_path == tmp_path / "citation_graph" / "graph.json"

    custom_raw = tmp_path / "custom"
    cfg_override = Settings(_env_file=None, data_dir=tmp_path, raw_pdf_dir=custom_raw)
    assert cfg_override.raw_pdf_dir == custom_raw
    assert cfg_override.lightrag_working_dir == tmp_path / "lightrag_storage"


def test_citation_graph_atomic_save(tmp_path: Path):
    graph_path = tmp_path / "g" / "graph.json"
    store = CitationGraphStore(graph_path=graph_path)
    store.add_paper(PaperMetadata(paper_id="2305.14314", title="QLoRA"))
    store.save()

    assert graph_path.exists()
    assert not graph_path.with_suffix(".json.tmp").exists()
    loaded = json.loads(graph_path.read_text(encoding="utf-8"))
    assert any(n.get("id") == "2305.14314" for n in loaded.get("nodes", []))


def test_drivesync_registry_missing_dir_same_size_conflict_and_traversal(tmp_path: Path):
    """DriveSync backs up registry, handles missing vs empty dir, same-size 2s edits, conflicts, and path traversal."""
    local_data = tmp_path / "local"
    remote_dir = tmp_path / "remote"
    nb_dir = local_data / "notebooks"
    nb_dir.mkdir(parents=True)
    reg_file = local_data / "notebooks_registry.json"
    reg_file.write_text('{"notebooks":{"default":{"title":"Sổ tay"}}}', encoding="utf-8")

    (nb_dir / "a.txt").write_text("alpha", encoding="utf-8")
    ds = DriveSync(
        remote_root=remote_dir,
        targets=[
            SyncTarget("notebooks", nb_dir),
            SyncTarget("notebooks_registry", reg_file, is_file=True),
        ],
    )
    rep1 = ds.push()
    assert rep1.ok and rep1.copied == 2
    assert (remote_dir / "notebooks_registry" / "notebooks_registry.json").is_file()

    # Same-size edit within 2s tolerance must still be pushed!
    (nb_dir / "a.txt").write_text("omega", encoding="utf-8")
    rep2 = ds.push()
    assert rep2.ok and rep2.copied == 1
    assert (remote_dir / "notebooks" / "a.txt").read_text(encoding="utf-8") == "omega"

    # Pull on another host, then verify path traversal in manifest is rejected
    ds2 = DriveSync(remote_root=remote_dir, targets=[SyncTarget("notebooks", tmp_path / "local2" / "notebooks")])
    assert ds2.pull().ok
    manifest_p = remote_dir / DriveSync.MANIFEST_NAME
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    m["targets"]["notebooks"].append("../../outside.txt")
    manifest_p.write_text(json.dumps(m), encoding="utf-8")
    outside = remote_dir / "outside.txt"
    outside.write_text("keep me", encoding="utf-8")
    rep3 = ds2.push()
    assert not rep3.ok
    assert outside.exists()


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


def test_drivesync_pull_tracks_remote_mtime_when_utime_fails(tmp_path: Path, monkeypatch):
    """If os.utime fails on local copy during pull, push() must still delete without a false remote-mtime conflict."""
    import os

    local_dir = tmp_path / "local" / "raw_pdfs"
    remote_root = tmp_path / "remote"
    rem_pdfs = remote_root / "raw_pdfs"
    rem_pdfs.mkdir(parents=True)
    rem_file = rem_pdfs / "paper.pdf"
    rem_file.write_bytes(b"%PDF-1.4 remote")
    sync = DriveSync(remote_root=remote_root, targets=[SyncTarget("raw_pdfs", local_dir)])
    # Seed manifest with paper.pdf tracked on remote
    sync._save_manifest({"raw_pdfs": ["paper.pdf"]})
    old_ns = 1_700_000_000_000_000_000
    os.utime(rem_file, ns=(old_ns, old_ns))

    def _fail_utime(*a, **kw):
        raise OSError("utime unsupported on mount")

    monkeypatch.setattr(os, "utime", _fail_utime)
    rep_pull = sync.pull()
    assert rep_pull.ok and rep_pull.copied == 1
    assert sync._pulled_versions["raw_pdfs"]["paper.pdf"][1] == old_ns

    (local_dir / "paper.pdf").unlink()
    rep_push = sync.push()
    assert rep_push.ok and rep_push.deleted == 1
    assert not rem_file.exists()
