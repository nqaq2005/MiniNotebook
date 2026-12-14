import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient


def test_colab_notebook_is_valid_nbformat_and_valid_python():
    nb_path = Path("notebooks/MiniNotebook_Colab.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells") or []
    assert len(cells) >= 5

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source") or [])
        ast.parse(src, filename=f"cell_{idx}.py")


def test_drive_sync_cli_runs_without_runpy_warning(tmp_path: Path):
    import os
    remote_dir = tmp_path / "drive_remote"
    local_dir = tmp_path / "local_data"
    env = {
        **os.environ,
        "DATA_DIR": str(local_dir),
        "RAW_PDF_DIR": str(local_dir / "raw_pdfs"),
        "PARSED_MD_DIR": str(local_dir / "parsed_md"),
        "CITATION_GRAPH_PATH": str(local_dir / "citation_graph" / "graph.json"),
        "LIGHTRAG_WORKING_DIR": str(local_dir / "lightrag_storage"),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "src.storage.drive_sync", "status", "--remote", str(remote_dir)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "RuntimeWarning" not in proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["remote_root"] == str(remote_dir)
    assert "targets" in payload


def test_server_reports_active_embedding_model(monkeypatch):
    import app.server as server

    fake_embedder = SimpleNamespace(model_name="Qwen/Qwen3-Embedding-0.6B")
    monkeypatch.setattr(server.lightrag_engine, "embedder", fake_embedder)

    assert server._get_active_embedding_model() == "Qwen/Qwen3-Embedding-0.6B"

    client = TestClient(server.app)
    res = client.get("/api/stats")
    assert res.status_code == 200
    assert res.json()["config"]["embedding_model"] == "Qwen/Qwen3-Embedding-0.6B"


def test_storage_package_lazy_exports():
    import src.storage as storage

    assert storage.DriveSync.__name__ == "DriveSync"
    assert storage.SyncReport.__name__ == "SyncReport"
    assert storage.SyncTarget.__name__ == "SyncTarget"

    with pytest.raises(AttributeError):
        _ = storage.nonexistent_symbol_xyz
