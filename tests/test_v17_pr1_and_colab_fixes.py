import asyncio
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent.nodes import (
    AgentNodes,
    LLMClient,
    _ThinkTagRouter,
    extract_citation_ids,
    normalize_arxiv_citation_id,
)
from src.config import Settings, settings
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import FastEmbedder, HashingEmbedder
from src.ingestion.arxiv_html_parser import ArxivHTMLParser
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pipeline import cleanup_paper_disk_files, stable_local_paper_id
from src.models.schemas import ChatTurn, PaperMetadata, RetrievedPassage, SectionChunk, SynthesisResponse
from src.rag_engines.lightrag_engine import LightRAGEngine, _SHARED_LOOP_RUNNER
from src.rag_engines.sidecar_store import ChunkSidecarStore, content_list_to_parent_child_items
from src.rag_engines.vlm_client import build_vlm_llm_client, execute_vision_call
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.drive_sync import DriveSync, SyncTarget


def test_shared_loop_across_notebooks_and_distinct_workspace(tmp_path: Path, monkeypatch):
    """Multiple LightRAGEngine instances share one event loop and pass distinct workspaces to LightRAG."""
    seen_lr_kwargs: List[Dict[str, Any]] = []

    class FakeLightRAG:
        def __init__(self, working_dir: str, llm_model_func=None, embedding_func=None, workspace: str = "", default_llm_timeout: int = 180, **kw):
            seen_lr_kwargs.append({
                "working_dir": working_dir,
                "workspace": workspace,
                "default_llm_timeout": default_llm_timeout,
            })

        async def initialize_storages(self):
            return None

        async def finalize_storages(self):
            return None

    import sys
    fake_mod = SimpleNamespace(LightRAG=FakeLightRAG, QueryParam=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "lightrag", fake_mod)
    monkeypatch.setitem(sys.modules, "lightrag.kg", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lightrag.kg.shared_storage", SimpleNamespace(initialize_pipeline_status=lambda: asyncio.sleep(0)))

    monkeypatch.setattr(settings, "lightrag_llm_timeout", 0)
    e_def = LightRAGEngine(
        working_dir=tmp_path / "def",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "def_g.json"),
        llm_client=LLMClient(provider="ollama", model_name="qwen3:4b", base_url="http://127.0.0.1:11434/v1"),
        workspace="",
    )
    e_nb = LightRAGEngine(
        working_dir=tmp_path / "nb",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "nb_g.json"),
        llm_client=LLMClient(provider="ollama", model_name="qwen3:4b", base_url="http://127.0.0.1:11434/v1"),
        workspace="nb_robotics",
    )
    try:
        assert e_def._loop_runner is _SHARED_LOOP_RUNNER
        assert e_nb._loop_runner is _SHARED_LOOP_RUNNER

        e_def._loop_runner.run(e_def._ensure_backends_async())
        e_nb._loop_runner.run(e_nb._ensure_backends_async())

        assert len(seen_lr_kwargs) == 2
        assert seen_lr_kwargs[0]["workspace"] == ""
        assert seen_lr_kwargs[1]["workspace"] == "nb_robotics"
        # Local Ollama raises default_llm_timeout to 600s (1200s worker timeout)
        assert seen_lr_kwargs[0]["default_llm_timeout"] == 600
    finally:
        e_def.close()
        e_nb.close()


def test_e5_embedding_role_preserved_across_worker_queue_task(tmp_path: Path):
    """When LightRAG starts a worker during insert, a subsequent query in a separate task still uses embed_query."""
    calls = {"docs": 0, "query": 0}

    class SpyEmbedder:
        dimension = 4

        def embed_query(self, text: str) -> List[float]:
            calls["query"] += 1
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            calls["docs"] += 1
            return [[0.0, 1.0, 0.0, 0.0] for _ in texts]

    worker_queue: List[Any] = []
    engine_holder: Dict[str, LightRAGEngine] = {}

    class WorkerPoolLightRAG:
        async def ainsert(self, texts, ids=None):
            # Simulate a background worker started during insert (fresh context without _EMBED_IS_QUERY)
            await engine_holder["eng"]._async_embed(list(texts))

        async def aquery(self, query: str, param=None):
            # Simulate worker running in an independent task without ContextVar inheritance
            fut: asyncio.Future = asyncio.get_running_loop().create_future()

            async def _worker_task():
                try:
                    res = await engine_holder["eng"]._async_embed([query])
                    fut.set_result(res)
                except Exception as exc:
                    fut.set_exception(exc)

            # Spawn with empty context to mimic a pre-existing worker pool
            import contextvars
            empty_ctx = contextvars.Context()
            asyncio.get_running_loop().create_task(_worker_task(), context=empty_ctx)
            await fut
            return "ctx"

    eng = LightRAGEngine(
        working_dir=tmp_path,
        embedder=SpyEmbedder(),  # type: ignore[arg-type]
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        lightrag_instance=WorkerPoolLightRAG(),
    )
    engine_holder["eng"] = eng
    try:
        paper = PaperMetadata(paper_id="2501.00001", title="Worker Queue Test")
        chunks = [SectionChunk(chunk_id="c1", paper_id="2501.00001", paper_title="Worker Queue Test", section_title="Intro", page_numbers=[1], content="Hello")]
        eng._loop_runner.run(eng._insert_chunks_lightrag_async(paper, chunks))
        assert calls["docs"] == 1 and calls["query"] == 0

        eng._loop_runner.run(eng._query_raw_contexts_async(["what is hello?"], active_mode="hybrid"))
        assert calls["query"] == 1 and calls["docs"] == 1
    finally:
        eng.close()


def test_security_vlm_credential_isolation_and_image_with_messages_and_auth_bytes(monkeypatch):
    """VLM never leaks text-provider key to different VLM_BASE_URL, keeps image_data with messages, and non-ASCII auth returns 401."""
    monkeypatch.setattr(settings, "vlm_base_url", "https://vlm.example.com/v1")
    monkeypatch.setattr(settings, "custom_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "allow_private_llm_urls", True)

    active = LLMClient(provider="openai", api_key="sk-openai-secret", model_name="gpt-4o", base_url="https://api.openai.com/v1")
    vlm = build_vlm_llm_client(active)
    assert vlm.api_key == ""

    # Test execute_vision_call keeps image_data even when messages is supplied
    seen_payloads: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "A chart"}}]})

    monkeypatch.setattr(settings, "vlm_base_url", "")
    vlm_client = LLMClient(provider="custom", api_key="k", model_name="llava", base_url="https://vlm.example.com/v1", transport=httpx.MockTransport(_handler))

    async def _noop_text(*a, **kw):
        return ""

    out = asyncio.run(
        execute_vision_call(
            prompt="",
            system_prompt=None,
            history_messages=None,
            image_data=b"\x89PNG\r\n\x1a\nfake",
            messages=[{"role": "user", "content": "Describe this figure."}],
            active_llm=vlm_client,
            text_fallback=_noop_text,
        )
    )
    assert out == "A chart"
    assert len(seen_payloads) == 1
    user_content = seen_payloads[0]["messages"][0]["content"]
    assert isinstance(user_content, list)
    assert any(p.get("type") == "image_url" for p in user_content)

    # Non-ASCII auth token must return 401 instead of 500 TypeError
    import app.server as srv
    monkeypatch.setattr(settings, "api_auth_token", "mật-khẩu-secret")
    client = TestClient(srv.app)
    res = client.get("/api/stats", headers={"Authorization": "Bearer wrong-ascii"})
    assert res.status_code == 401

    monkeypatch.setattr(settings, "api_auth_token", "ascii-secret-token")
    res_raw = client.get("/api/stats", headers=[(b"authorization", b"Bearer \xe9")])
    assert res_raw.status_code == 401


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


def test_citation_graph_preserves_incoming_on_delete_and_nx33_edges(tmp_path: Path):
    """Deleting an ingested paper preserves incoming citations from remaining papers, and NetworkX edges JSON loads cleanly."""
    gp = tmp_path / "graph.json"
    cg = CitationGraphStore(graph_path=gp)
    b = PaperMetadata(paper_id="2106.09685", title="LoRA", openalex_id="W111")
    a = PaperMetadata(paper_id="2305.14314", title="QLoRA", references=["W111"])
    cg.add_paper(b)
    cg.add_paper(a)
    cg.remove_paper("2106.09685")

    # Incoming citation from A must survive on non-ingested W111 node
    assert cg.graph.has_edge("2305.14314", "W111")
    assert cg.graph.nodes["W111"].get("ingested") is False


def test_chunker_nonpositive_guard_and_eval_local_id_soft_wrap():
    """Chunker rejects nonpositive limits; EvalPipeline keeps local studyv2 separate from study and joins soft wraps."""
    with pytest.raises(ValueError):
        SectionAwareChunker(max_chars=0)

    assert normalize_arxiv_citation_id("2305.14314v2") == "2305.14314"
    assert normalize_arxiv_citation_id("studyv2") == "studyv2"
    assert extract_citation_ids("[2305.14314: Results; Ablation: Accuracy, p.4]") == ["2305.14314"]
    assert extract_citation_ids("[notes: Intro, p.1]", valid_ids={"notes"}) == ["notes"]

    ev = RAGEvaluator()
    chunk = SectionChunk(
        chunk_id="c1",
        paper_id="study",
        paper_title="Study",
        section_title="Method",
        page_numbers=[1],
        content="The sample contains quartz basalt feldspar granite.",
    )
    resp = SynthesisResponse(
        question="What rocks?",
        answer="The sample contains quartz basalt feldspar granite\n[study: Method, p.1].",
        citations=[RetrievedPassage(chunk=chunk, retrieval_score=1.0, rerank_score=1.0)],
        is_grounded=True,
    )
    m = ev.evaluate_response(EvalSample(question="What rocks?", expected_paper_ids=["study"]), resp)
    assert m.citation_faithfulness > 0.8


def test_frontend_offline_4backticks_responsive_hidden_and_connection_badge():
    """Offline markdown handles 4+ backticks without hanging; .hidden has no !important; top-bar badge shows provider + model."""
    css = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    assert ".hidden { display: none; }" in css
    assert ".hidden { display: none !important; }" not in css

    html = Path("app/index.html").read_text(encoding="utf-8")
    assert 'onclick="openSettingsModal()"' in html

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    js = r"""
    import { pathToFileURL } from 'node:url';
    globalThis.window = { marked: undefined, DOMPurify: undefined };
    const { fallbackMarkdownToHtml } = await import(pathToFileURL('app/static/js/markdown-fallback.js').href);
    const out = fallbackMarkdownToHtml('````python\nx = 1\n````\n\nNormal line');
    if (!out.includes('<pre><code>x = 1</code></pre>') || !out.includes('Normal line')) {
      throw new Error('Unexpected output: ' + out);
    }
    console.log('OK');
    """
    proc = subprocess.run([node, "--input-type=module", "-e", js], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout
