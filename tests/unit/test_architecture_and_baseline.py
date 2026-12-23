import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src import __version__
from src.agent.nodes import LLMClient
from src.config import settings
from src.models.schemas import SectionChunk
from src.rag_engines.sidecar_store import ChunkSidecarStore
from src.rag_engines.vlm_client import build_vlm_llm_client, detect_image_mime_and_b64, is_local_ollama
from tests.helpers import REPO_ROOT

ROOT = REPO_ROOT


def test_config_sets_tf_onednn_suppression(tmp_path: Path):
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("TF_ENABLE_ONEDNN_OPTS", None)
    env.pop("TF_CPP_MIN_LOG_LEVEL", None)
    env["DATA_DIR"] = str(tmp_path)
    env["RAW_PDF_DIR"] = str(tmp_path / "raw_pdfs")
    env["PARSED_MD_DIR"] = str(tmp_path / "parsed_md")
    env["MODELS_CACHE_DIR"] = str(tmp_path / "models_cache")
    env["CITATION_GRAPH_PATH"] = str(tmp_path / "citation_graph" / "graph.json")
    env["LIGHTRAG_WORKING_DIR"] = str(tmp_path / "lightrag_storage")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, src.config; print(os.environ.get('TF_ENABLE_ONEDNN_OPTS'), os.environ.get('TF_CPP_MIN_LOG_LEVEL'))",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "0 3"


def test_deep_module_split_sidecar_and_vlm_client(tmp_path: Path, monkeypatch):
    """Deep modules exist independently and every Python module under src/ and app/ stays under 800 lines."""
    for mod in (
        "src/rag_engines/vlm_client.py",
        "src/rag_engines/sidecar_store.py",
        "src/rag_engines/loop_runner.py",
        "src/rag_engines/ingest_mixin.py",
        "src/rag_engines/query_mixin.py",
        "src/agent/llm_client.py",
        "src/agent/citations.py",
        "app/jobs.py",
        "app/uploads.py",
    ):
        assert Path(mod).exists(), f"missing split module: {mod}"

    oversized = [
        (str(p), len(p.read_text(encoding="utf-8").splitlines()))
        for root in (Path("src"), Path("app"))
        for p in sorted(root.rglob("*.py"))
        if len(p.read_text(encoding="utf-8").splitlines()) >= 800
    ]
    assert not oversized, f"modules must stay < 800 lines: {oversized}"

    # ChunkSidecarStore lifecycle
    sidecar = ChunkSidecarStore(tmp_path / "chunks.json")
    c1 = SectionChunk(
        chunk_id="p1_0", paper_id="p1", paper_title="P1", section_title="Intro",
        parent_id="p1_p0", page_numbers=[1], content="child",
    )
    assert sidecar.register_paper_chunks("p1", [c1], ["p1_p0"], parents_by_id={"p1_p0": "parent"}) == 1
    sidecar.load()
    assert "p1_0" in sidecar.chunks_by_id and "p1_p0" in sidecar.parents_by_id
    doc_ids, removed = sidecar.pop_paper("p1")
    assert removed == 1 and "p1_p0" in doc_ids
    assert sidecar.chunks_by_id == {} and sidecar.parents_by_id == {}

    # vlm_client image sandbox allows notebook subdirectories under data_dir while blocking outside paths
    nb_img = settings.data_dir / "notebooks" / "robo" / "parsed_md" / "fig1.png"
    nb_img.parent.mkdir(parents=True, exist_ok=True)
    nb_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    assert detect_image_mime_and_b64(str(nb_img)) is not None

    outside = tmp_path.parent / "outside_secret.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    assert detect_image_mime_and_b64(str(outside)) is None

    ollama_cli = LLMClient(provider="ollama", base_url="http://127.0.0.1:11434/v1")
    assert is_local_ollama(ollama_cli) is True
    assert build_vlm_llm_client(ollama_cli).provider == "ollama"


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


def test_version_single_source_of_truth():
    """pyproject version, package __version__ and FastAPI app version must stay in sync."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    assert m is not None
    assert m.group(1) == __version__

    from app.server import app

    assert app.version == __version__


def test_python_baseline_is_312():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.12,<3.14"' in pyproject
    assert 'pythonVersion = "3.12"' in pyproject
    assert "python:3.12-" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_ci_changes_job_has_pull_requests_read_permission():
    import yaml

    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    changes_perms = ci["jobs"]["changes"].get("permissions") or {}
    assert changes_perms.get("pull-requests") == "read"
    assert changes_perms.get("contents") == "read"
