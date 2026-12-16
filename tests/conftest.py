import os
import socket
import sys

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.retrieval.reranker import CrossEncoderReranker


@pytest.fixture(autouse=True)
def _stub_public_dns(monkeypatch):
    """Stub DNS for synthetic public test hostnames so fail-closed SSRF tests work offline."""
    real_getaddrinfo = socket.getaddrinfo
    synthetic_public = {
        "example.com",
        "external-untrusted-api.com",
        "example.org",
        "api.openai.com",
        "api.deepseek.com",
        "api.groq.com",
        "openrouter.ai",
        "api.together.xyz",
        "api.mistral.ai",
        "generativelanguage.googleapis.com",
    }

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        h = (host or "").lower()
        if h in synthetic_public or h.endswith((".example.com", ".example.org", ".example")):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)


@pytest.fixture(autouse=True)
def _isolate_settings_and_server_storage(tmp_path, monkeypatch):
    """Isolate settings from local .env and keep tests from mutating live data/ files."""
    iso_root = tmp_path / "isolated_data"
    monkeypatch.setattr(settings, "data_dir", iso_root)
    monkeypatch.setattr(settings, "raw_pdf_dir", iso_root / "raw_pdfs")
    monkeypatch.setattr(settings, "parsed_md_dir", iso_root / "parsed_md")
    monkeypatch.setattr(settings, "citation_graph_path", iso_root / "citation_graph" / "graph.json")
    monkeypatch.setattr(settings, "lightrag_working_dir", iso_root / "lightrag_storage")
    settings.ensure_dirs()

    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "llm_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "vlm_model", "")
    monkeypatch.setattr(settings, "vlm_base_url", "")
    monkeypatch.setattr(settings, "llm_reasoning_effort", "off")
    monkeypatch.setattr(settings, "llm_language", "vi")
    monkeypatch.setattr(settings, "api_auth_token", "")
    monkeypatch.setattr(settings, "drive_sync_dir", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(settings, "allow_private_llm_urls", False)

    # If app.server is already imported (or imported during test), isolate its global singletons
    created_engine = None
    created_nm = None
    srv = sys.modules.get("app.server")
    if srv is not None:
        from src.rag_engines.lightrag_engine import LightRAGEngine
        from src.storage.notebook_manager import NotebookManager

        iso_cg = CitationGraphStore(graph_path=iso_root / "citation_graph" / "graph.json")
        iso_reranker = CrossEncoderReranker(use_cross_encoder=False)
        created_engine = LightRAGEngine(
            working_dir=iso_root / "lightrag_storage",
            embedder=HashingEmbedder(dimension=64),
            reranker=iso_reranker,
            citation_graph=iso_cg,
        )
        created_nm = NotebookManager(
            data_dir=iso_root,
            default_engine_getter=lambda: (srv.citation_graph, srv.lightrag_engine),
            shared_embedder=created_engine.embedder,
            shared_reranker=iso_reranker,
        )
        monkeypatch.setattr(srv, "drive_sync", None)
        monkeypatch.setattr(srv, "citation_graph", iso_cg)
        monkeypatch.setattr(srv, "shared_reranker", iso_reranker)
        monkeypatch.setattr(srv, "lightrag_engine", created_engine)
        monkeypatch.setattr(srv, "notebook_manager", created_nm)

    yield

    if created_nm is not None:
        created_nm.close_all()
    if created_engine is not None:
        created_engine.close()
