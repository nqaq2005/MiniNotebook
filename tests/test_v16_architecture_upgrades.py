import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent.nodes import AgentNodes, LLMClient
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.models.schemas import ChatTurn, PaperMetadata, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.rag_engines.sidecar_store import ChunkSidecarStore
from src.rag_engines.vlm_client import build_vlm_llm_client, detect_image_mime_and_b64, is_local_ollama
from src.retrieval.reranker import CrossEncoderReranker
from tests.test_lightrag_engine import FakeLightRAG


def test_multiturn_conversational_query_resolution_and_api_history(tmp_path: Path, monkeypatch):
    """Multi-turn RAG resolves pronouns/ordinals from history and strips stale citation tags in prompt."""
    nodes = AgentNodes()
    history = [
        ChatTurn(role="user", content="Compare QLoRA vs LoRA for finetuning"),
        ChatTurn(
            role="assistant",
            content="QLoRA [2305.14314: 3 Method, p.3] uses 4-bit NF4 while LoRA [2106.09685: 2 Intro, p.2] uses low-rank matrices.",
        ),
    ]

    # English ordinal follow-up ("second method" -> LoRA / 2106.09685)
    st_en = nodes.decompose_query({"question": "What datasets did the second method use?", "history": history})
    assert "LoRA" in st_en["contextual_query"]
    assert "2106.09685" in st_en["contextual_query"]
    assert st_en["sub_queries"][0] == st_en["contextual_query"]

    # Vietnamese pronoun follow-up ("nó" -> QLoRA / LoRA)
    st_vi = nodes.decompose_query({"question": "Còn hạn chế của nó là gì?", "history": history})
    assert any(ent in st_vi["contextual_query"] for ent in ("QLoRA", "LoRA"))

    # History block in synthesis prompt strips old [paper_id: ...] tags to avoid stale citation copying
    hist_block = nodes.format_history_block(history)
    assert "2305.14314:" not in hist_block
    assert "Recent Conversation History" in hist_block

    # End-to-end /api/ask with history
    import app.server as srv

    captured = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured["prompt"] = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "LoRA evaluates on GLUE and WikiSQL [2106.09685: 4 Exp, p.5]."}}]},
        )

    cg = CitationGraphStore(graph_path=tmp_path / "g.json")
    cg.add_paper(PaperMetadata(paper_id="2106.09685", title="LoRA"))
    fake_lr = FakeLightRAG()
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=cg,
        llm_client=LLMClient(provider="custom", base_url="http://localhost:11434/v1", model_name="qwen", transport=httpx.MockTransport(_handler)),
        lightrag_instance=fake_lr,
    )
    try:
        c = SectionChunk(
            chunk_id="2106.09685_sec1_0",
            paper_id="2106.09685",
            paper_title="LoRA",
            section_title="4 Exp",
            page_numbers=[5],
            content="LoRA is evaluated on GLUE, WikiSQL, and SAMSum.",
        )
        eng._register_paper_chunks("2106.09685", [c], ["2106.09685_sec1_0"])
        fake_lr.docs["2106.09685_sec1_0"] = eng._format_provenance_chunk(c, "LoRA")

        monkeypatch.setattr(srv, "citation_graph", cg)
        monkeypatch.setattr(srv, "lightrag_engine", eng)

        client = TestClient(srv.app)
        resp = client.post(
            "/api/ask",
            json={
                "question": "What benchmarks did the second method use?",
                "language": "en",
                "history": [h.model_dump() for h in history],
            },
        )
        # Note: MockTransport isn't serialized over HTTP, so extractive fallback or mock works cleanly
        assert resp.status_code == 200
        data = resp.json()
        assert any("LoRA" in sq for sq in data["sub_queries"])
        assert data["citations"] and data["citations"][0]["paper_id"] == "2106.09685"
    finally:
        eng.close()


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


def test_airgapped_offline_css_and_markdown_fallback():
    """Air-gapped offline UI: offline-utilities.css exists and markdown-fallback.js renders GFM & blocks XSS without CDN."""
    html_text = Path("app/index.html").read_text(encoding="utf-8")
    assert "/static/css/offline-utilities.css" in html_text
    assert 'href="/static/img/favicon.svg"' in html_text
    assert 'href="/static/img/site.webmanifest"' in html_text
    assert 'type="module"' in html_text

    import app.server as srv
    client = TestClient(srv.app)
    assert client.get("/static/img/favicon.svg").status_code == 200
    assert client.get("/static/img/site.webmanifest").status_code == 200

    css_text = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    for cls in (".hidden", ".flex", ".grid", ".fixed", ".inset-0"):
        assert cls in css_text

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    script = r"""
    import { pathToFileURL } from 'node:url';
    globalThis.window = { marked: undefined, DOMPurify: undefined };
    const mod = await import(pathToFileURL('app/static/js/markdown-fallback.js').href);
    const md = [
      '# Title',
      '',
      '| Model | Score |',
      '| --- | --- |',
      '| QLoRA | **92.1** |',
      '',
      '```python',
      'x = arr[0: 10]',
      '```',
      '',
      '<script>alert(1)</script>',
      '<img src=x onerror=alert(1)>',
      '[bad](javascript:alert(1)) [ok](https://arxiv.org/abs/2305.14314)'
    ].join('\n');
    const out = mod.renderSafeMarkdown(md);
    console.log(out);
    """
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    rendered = proc.stdout
    assert "<h1>Title</h1>" in rendered
    assert "<table><thead><tr><th>Model</th><th>Score</th></tr></thead>" in rendered
    assert "<strong>92.1</strong>" in rendered
    assert "<pre><code>x = arr[0: 10]</code></pre>" in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert "onerror=alert" not in rendered or "&lt;img" in rendered
    assert "javascript:alert" not in rendered
    assert 'href="https://arxiv.org/abs/2305.14314"' in rendered
