from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import settings
from src.storage.drive_sync import DriveSync, SyncTarget
from src.storage.notebook_manager import NotebookManager
from tests.helpers import FakeLightRAG


def test_multi_notebook_isolation_and_shared_models(tmp_path: Path):
    """Multi-notebook workspaces isolate papers/graphs/chunks while sharing Embedder & Reranker in RAM."""
    import app.server as srv

    client = TestClient(srv.app)

    # 1. Default notebook exists and cannot be deleted
    nbs = client.get("/api/notebooks").json()["notebooks"]
    assert any(n["notebook_id"] == "default" for n in nbs)
    assert client.delete("/api/notebooks/default").status_code == 400
    assert client.delete("/api/notebooks/..%2Fevil").status_code == 400

    # 2. Create & rename a custom notebook
    created = client.post("/api/notebooks", json={"title": "Robotics Papers", "notebook_id": "robotics"})
    assert created.status_code == 201
    assert created.json()["notebook_id"] == "robotics"

    renamed = client.patch("/api/notebooks/robotics", json={"title": "Robot Learning"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Robot Learning"

    # 3. Index a paper inside 'robotics' and verify complete isolation from 'default'
    ws_def = srv.notebook_manager.get_workspace("default")
    ws_robo = srv.notebook_manager.get_workspace("robotics")
    assert ws_def.engine.embedder is ws_robo.engine.embedder
    assert ws_def.engine.reranker is ws_robo.engine.reranker

    ws_robo.engine._lightrag = FakeLightRAG()
    pdf_path = ws_robo.raw_pdf_dir / "robo_demo.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n")
    ws_robo.engine.parser.parse_pdf_to_pages = lambda pdf_path, paper_id: [  # type: ignore[method-assign]
        {"page": 1, "text": "# 1 Intro\nDiffusion Policy predicts action sequences."}
    ]
    ws_robo.engine.ingest_local_pdf(pdf_path, title="Diffusion Policy")

    stats_def = client.get("/api/stats", headers={"X-Notebook-Id": "default"}).json()
    stats_robo = client.get("/api/stats", headers={"X-Notebook-Id": "robotics"}).json()
    assert stats_def["metrics"]["ingested_papers"] == 0
    assert stats_robo["metrics"]["ingested_papers"] == 1
    assert stats_robo["notebook"]["title"] == "Robot Learning"

    # 4. Delete 'robotics' notebook removes its directory cleanly
    nb_dir = settings.data_dir / "notebooks" / "robotics"
    assert nb_dir.is_dir()
    assert client.delete("/api/notebooks/robotics").status_code == 200
    assert not nb_dir.exists()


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


def test_notebook_manager_explicit_data_dir_and_sync_locks(tmp_path: Path):
    """_dirs_for('default') respects explicit data_dir; notebooks_sync_lock and registry_sync_lock work with DriveSync."""
    custom_dir = tmp_path / "custom_root"
    nm = NotebookManager(data_dir=custom_dir)
    root, raw_dir, md_dir, cg_path, lr_dir = nm._dirs_for("default")
    assert root == custom_dir
    assert raw_dir == custom_dir / "raw_pdfs"
    assert md_dir == custom_dir / "parsed_md"
    assert cg_path == custom_dir / "citation_graph" / "graph.json"
    assert lr_dir == custom_dir / "lightrag_storage"

    nm.create_notebook("Sync NB", notebook_id="sync-nb")
    ws = nm.get_workspace("sync-nb")
    (ws.raw_pdf_dir / "x.pdf").write_bytes(b"%PDF-1.4")

    remote_dir = tmp_path / "drive_remote"
    ds = DriveSync(
        remote_root=remote_dir,
        targets=[
            SyncTarget("notebooks", nm.notebooks_root, lock=nm.notebooks_sync_lock),
            SyncTarget("notebooks_registry", nm.registry_path, is_file=True, lock=nm.registry_sync_lock),
        ],
    )
    assert ds.push().ok
    assert ds.pull().ok
    assert (remote_dir / "notebooks" / "sync-nb" / "raw_pdfs" / "x.pdf").is_file()
    assert (remote_dir / "notebooks_registry" / "notebooks_registry.json").is_file()
    nm.close_all()
