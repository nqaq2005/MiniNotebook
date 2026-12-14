import json
import threading
import time
from pathlib import Path

from src.config import Settings, settings
from src.indexing.citation_graph import CitationGraphStore
from src.models.schemas import PaperMetadata
from src.storage.drive_sync import DriveSync, SyncTarget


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
