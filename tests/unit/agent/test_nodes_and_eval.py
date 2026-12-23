import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from src.agent.nodes import AgentNodes, LLMClient, _ThinkTagRouter, extract_citation_ids
from src.config import Settings, settings
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.chunker import SectionAwareChunker
from src.models.schemas import ChatTurn, PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from tests.helpers import FakeLightRAG


def build_mock_literature_agent(tmp_path: Path) -> LightRAGEngine:
    citation_graph = CitationGraphStore(graph_path=tmp_path / "graph.json")
    citation_graph.add_paper(
        PaperMetadata(
            paper_id="2106.09685",
            title="LoRA: Low-Rank Adaptation of Large Language Models",
            references=["W_TRANSFORMER"],
        )
    )
    citation_graph.add_paper(
        PaperMetadata(
            paper_id="2305.14314",
            title="QLoRA: Efficient Finetuning of Quantized LLMs",
            references=["2106.09685", "W_TRANSFORMER"],
        )
    )

    fake_lr = FakeLightRAG()
    engine = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(dimension=128),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=citation_graph,
        llm_client=LLMClient(provider="gemini", api_key=""),
        lightrag_instance=fake_lr,
    )
    chunks = [
        SectionChunk(
            chunk_id="2106.09685_sec1_0",
            paper_id="2106.09685",
            paper_title="LoRA: Low-Rank Adaptation of Large Language Models",
            section_title="2 Low-Rank Parametrization",
            page_numbers=[2],
            content="LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture.",
        ),
        SectionChunk(
            chunk_id="2305.14314_sec1_0",
            paper_id="2305.14314",
            paper_title="QLoRA: Efficient Finetuning of Quantized LLMs",
            section_title="3 QLoRA Finetuning",
            page_numbers=[3],
            content="QLoRA backpropagates gradients through a frozen 4-bit quantized pretrained language model into Low Rank Adapters using 4-bit NormalFloat (NF4).",
        ),
    ]
    for c in chunks:
        fake_lr.docs[c.chunk_id] = engine._format_provenance_chunk(c, c.paper_title)
        engine.chunks_by_id[c.chunk_id] = c
        engine.doc_ids_by_paper.setdefault(c.paper_id, []).append(c.chunk_id)
    return engine


def test_agentic_query_decomposition_and_grounded_synthesis(tmp_path: Path):
    agent = build_mock_literature_agent(tmp_path)
    try:
        question = "Compare LoRA vs QLoRA for finetuning large language models"

        response = agent.run(question)

        assert len(response.sub_queries) >= 2
        assert len(response.citations) == 2
        assert response.is_grounded is True
        assert "2106.09685" in response.answer
        assert "2305.14314" in response.answer
    finally:
        agent.close()


def test_rag_evaluation_pipeline(tmp_path: Path):
    agent = build_mock_literature_agent(tmp_path)
    try:
        evaluator = RAGEvaluator()

        samples = [
            EvalSample(
                question="Compare LoRA vs QLoRA quantization and rank decomposition",
                expected_paper_ids=["2106.09685", "2305.14314"],
                expected_keywords=["4-bit", "NormalFloat", "rank"],
            )
        ]

        summary = evaluator.run_benchmark(agent=agent, samples=samples)
        assert summary["num_samples"] == 1
        assert summary["mean_context_precision"] == 1.0
        assert summary["mean_context_recall"] == 1.0
        assert summary["mean_citation_faithfulness"] >= 0.85
        assert summary["mean_answer_relevance"] > 0.5
    finally:
        agent.close()


def test_llm_client_custom_url_and_gemini_resolution():
    # 1. Official Gemini endpoint (SEC-02: key must not leak into query string)
    gemini_client = LLMClient(
        api_key="test-key-123",
        model_name="gemini-2.5-flash",
        provider="gemini",
        base_url="",
    )
    assert not gemini_client.is_openai_compatible
    assert (
        gemini_client.resolve_endpoint_url()
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert "test-key-123" not in gemini_client.resolve_endpoint_url()

    # 2. Custom Gemini proxy URL
    gemini_proxy = LLMClient(
        api_key="proxy-key",
        model_name="gemini-2.5-flash",
        provider="gemini",
        base_url="https://my-gemini-proxy.example.com",
    )
    assert not gemini_proxy.is_openai_compatible
    assert (
        gemini_proxy.resolve_endpoint_url()
        == "https://my-gemini-proxy.example.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert "proxy-key" not in gemini_proxy.resolve_endpoint_url()

    # 3. Custom OpenAI-compatible URL (e.g. Ollama / vLLM / LiteLLM)
    custom_client = LLMClient(
        api_key="custom-token",
        model_name="qwen2.5:7b",
        provider="custom",
        base_url="http://localhost:11434/v1",
    )
    assert custom_client.is_openai_compatible
    assert custom_client.resolve_endpoint_url() == "http://localhost:11434/v1/chat/completions"


def test_llm_client_reasoning_effort_propagation(monkeypatch):

    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    assert Settings(_env_file=None).llm_reasoning_effort == "off"

    # 1. Default should be 'off' (safe for OpenAI-compatible servers that reject reasoning_effort)
    client_default = LLMClient(provider="custom", base_url="http://localhost:11434/v1")
    assert client_default.reasoning_effort == "off"

    # 2. Explicit custom effort
    client_low = LLMClient(
        provider="custom",
        base_url="http://localhost:11434/v1",
        reasoning_effort="low",
    )
    assert client_low.reasoning_effort == "low"

    # 3. Disabling reasoning
    client_off = LLMClient(
        provider="custom",
        base_url="http://localhost:11434/v1",
        reasoning_effort="off",
    )
    assert client_off.reasoning_effort == "off"


def test_language_system_prompt_and_popular_providers():
    from src.agent.nodes import get_synthesis_system_prompt

    # 1. Vietnamese & English System Prompts
    vi_prompt = get_synthesis_system_prompt("vi")
    assert "VIETNAMESE (Tiếng Việt)" in vi_prompt

    en_prompt = get_synthesis_system_prompt("en")
    assert "ENGLISH" in en_prompt

    # 2. Popular providers auto-endpoint resolution
    deepseek_client = LLMClient(provider="deepseek", api_key="sk-test")
    assert deepseek_client.is_openai_compatible
    assert deepseek_client.resolve_endpoint_url() == "https://api.deepseek.com/v1/chat/completions"

    groq_client = LLMClient(provider="groq", api_key="gsk-test")
    assert groq_client.is_openai_compatible
    assert groq_client.resolve_endpoint_url() == "https://api.groq.com/openai/v1/chat/completions"

    ollama_client = LLMClient(provider="ollama")
    assert ollama_client.is_openai_compatible
    assert ollama_client.is_configured  # Localhost does not require an API key
    assert ollama_client.resolve_endpoint_url() == "http://localhost:11434/v1/chat/completions"


def test_llm_client_security_and_provider_isolation():
    # SEC-01: Custom external endpoint without user API key must NOT receive server keys
    client_custom = LLMClient(
        provider="custom",
        base_url="https://external-untrusted-api.com/v1",
    )
    assert client_custom.api_key == ""

    # SEC-03: Provider 'deepseek' without custom_api_key does not leak Gemini key
    client_deepseek = LLMClient(provider="deepseek")
    assert client_deepseek.api_key != "your_gemini_api_key_here"

    # COR-12: Anthropic is not in OpenAI-compatible providers
    assert "anthropic" not in LLMClient.OPENAI_COMPATIBLE_PROVIDERS


def test_arxiv_id_normalization_old_and_new():

    # New style
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/abs/2305.14314v2") == "2305.14314"
    assert ArxivFetcher.normalize_arxiv_id("2305.14314v1.pdf") == "2305.14314"
    assert ArxivFetcher.normalize_arxiv_id("2305.14314") == "2305.14314"

    # Old style (pre-2007)
    assert ArxivFetcher.normalize_arxiv_id("https://arxiv.org/abs/hep-th/9901001") == "hep-th/9901001"
    assert ArxivFetcher.normalize_arxiv_id("hep-th/9901001v2.pdf") == "hep-th/9901001"
    assert ArxivFetcher.normalize_arxiv_id("hep-th/9901001") == "hep-th/9901001"


def test_query_decomposition_lowercase_and_vietnamese():
    from unittest.mock import MagicMock

    from src.agent.nodes import AgentNodes

    nodes = AgentNodes(retriever=MagicMock())

    # Vietnamese lowercase comparison (COR-13)
    state_vi = {"question": "so sánh mô hình bert và roberta"}
    res_vi = nodes.decompose_query(state_vi)
    assert len(res_vi["sub_queries"]) >= 2

    # English lowercase comparison
    state_en = {"question": "compare bert vs roberta"}
    res_en = nodes.decompose_query(state_en)
    assert len(res_en["sub_queries"]) >= 2


def test_chunker_caption_and_references_skipping():
    from src.models.schemas import PaperMetadata

    chunker = SectionAwareChunker()
    paper = PaperMetadata(paper_id="test_001", title="Test Paper")
    pages = [
        {
            "page": 1,
            "text": (
                "# 1 Introduction\nThis is introductory content.\n\n"
                "**Figure 1: Overview of our system architecture**\nSome caption description.\n\n"
                "## 2 Methodology\nWe describe our approach here.\n\n"
                "## References:\n[1] Author, A. Paper Title. 2024.\n"
            ),
        }
    ]
    chunks = chunker.chunk_paper(paper=paper, pages_data=pages)
    section_titles = [c.section_title for c in chunks]

    # Figure 1 caption should NOT be created as a section header (COR-14)
    assert not any("Figure 1" in t for t in section_titles)
    # References section should be skipped
    assert not any("References" in t for t in section_titles)
    assert any("Introduction" in t for t in section_titles)
    assert any("Methodology" in t for t in section_titles)


def test_cross_lingual_vietnamese_grounding_and_ssrf_guard():
    from unittest.mock import MagicMock

    import pytest

    from src.agent.nodes import AgentNodes, LLMClient
    from src.models.schemas import RetrievedPassage, SectionChunk

    nodes = AgentNodes(retriever=MagicMock())
    passage = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="2305.14314_sec1_0",
            paper_id="2305.14314",
            paper_title="QLoRA: Efficient Finetuning of Quantized LLMs",
            section_title="3 Methodology",
            page_numbers=[3],
            content="QLoRA introduces 4-bit NormalFloat (NF4) quantization and Double Quantization with Paged Optimizers.",
        ),
        rerank_score=0.9,
    )

    # Vietnamese synthesized answer referencing technical terms from an English paper
    vi_state = {
        "question": "QLoRA giảm bộ nhớ như thế nào?",
        "language": "vi",
        "retrieved_passages": [passage],
        "draft_answer": (
            "Phương pháp QLoRA giúp giảm đáng kể dung lượng bộ nhớ khi tinh chỉnh mô hình ngôn ngữ lớn "
            "nhờ kỹ thuật lượng tử hóa 4-bit NormalFloat (NF4) kết hợp với Double Quantization và "
            "Paged Optimizers [2305.14314: 3 Methodology, p.3]."
        ),
    }
    verified = nodes.verify_grounding(vi_state)
    assert verified["is_grounded"] is True
    assert verified["grounding_score"] >= 0.8

    # SSRF / unsafe base_url guard
    with pytest.raises(ValueError):
        LLMClient(provider="custom", base_url="http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        LLMClient(provider="custom", base_url="file:///etc/passwd")


def test_b05_llm_client_isolation_and_ingest_overrides(tmp_path: Path, monkeypatch):
    """B05: Switching provider does not inherit stale .env LLM_BASE_URL or leak custom_api_key; /api/ingest accepts LLM overrides."""
    import app.server as srv

    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_base_url", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(settings, "custom_api_key", "sk-custom-only")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-gemini")

    c_gem = LLMClient(provider="gemini", model_name="gemini-2.5-flash")
    assert c_gem.base_url == ""
    assert c_gem.is_openai_compatible is False
    assert c_gem.api_key == "AIza-gemini"

    c_groq = LLMClient(provider="groq", model_name="llama-3.3-70b-versatile")
    assert c_groq.base_url == ""
    assert c_groq.api_key == ""
    assert c_groq.is_configured is False

    seen = {}

    def _fake_ingest_topic(query, max_papers=2, llm_client=None):
        seen["query"] = query
        seen["llm_provider"] = llm_client.provider if llm_client else None
        seen["llm_model"] = llm_client.model_name if llm_client else None
        return {"papers_ingested": 1, "chunks_indexed": 5, "failed": []}

    monkeypatch.setattr(srv.lightrag_engine, "ingest_topic", _fake_ingest_topic)
    client = TestClient(srv.app)
    res = client.post(
        "/api/ingest",
        json={
            "query": "2305.14314",
            "max_papers": 1,
            "llm_provider": "gemini",
            "llm_model": "gemini-2.5-flash",
            "llm_base_url": "",
        },
    )
    assert res.status_code == 200
    assert seen == {"query": "2305.14314", "llm_provider": "gemini", "llm_model": "gemini-2.5-flash"}

    bad = client.post(
        "/api/ingest",
        json={"query": "2305.14314", "llm_provider": "custom", "llm_base_url": "http://169.254.169.254/v1"},
    )
    assert bad.status_code == 400


def test_b12_grounding_and_eval_with_nested_brackets_and_tables():
    """B12: verify_grounding and RAGEvaluator handle nested brackets like [CLS] and Markdown table rows."""
    nodes = AgentNodes(retriever=SimpleNamespace())
    p1 = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="2305.14314_sec1_0",
            paper_id="2305.14314",
            paper_title="QLoRA",
            section_title="3.2 [CLS] Pooling",
            page_numbers=[4],
            content="QLoRA uses 4-bit NormalFloat NF4 quantization with [CLS] pooling.",
        ),
        rerank_score=0.9,
    )
    ans = (
        "| Method | Detail |\n"
        "| --- | --- |\n"
        "| QLoRA | Uses 4-bit NormalFloat NF4 quantization [2305.14314: 3.2 [CLS] Pooling, p.4] |\n"
    )
    ver = nodes.verify_grounding(
        {"question": "How does QLoRA work?", "language": "en", "retrieved_passages": [p1], "draft_answer": ans}
    )
    assert ver["is_grounded"] is True
    assert "1/1" in ver["verification_notes"]

    from src.models.schemas import SynthesisResponse

    ev = RAGEvaluator.evaluate_response(
        EvalSample(question="How does QLoRA work?", expected_paper_ids=["2305.14314"], expected_keywords=["NF4"]),
        SynthesisResponse(question="How does QLoRA work?", answer=ans, citations=[p1], is_grounded=True),
    )
    assert ev.citation_faithfulness > 0.7


def test_bug5_openai_retries_without_reasoning_effort_on_400():
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": "unknown field reasoning_effort"})
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "OK without reasoning_effort"}}]},
        )

    client = LLMClient(
        provider="custom",
        base_url="http://localhost:11434/v1",
        model_name="qwen2.5:7b",
        reasoning_effort="medium",
        transport=httpx.MockTransport(handler),
    )
    out = "".join(t for k, t in client.stream("hello") if k == "token")
    assert out == "OK without reasoning_effort"
    assert len(seen_payloads) == 2
    assert "reasoning_effort" in seen_payloads[0]
    assert "reasoning_effort" not in seen_payloads[1]


def test_bug6_custom_provider_without_base_url_never_leaks_key(monkeypatch):
    monkeypatch.setattr(settings, "custom_api_key", "sk-secret-custom-key")
    client = LLMClient(provider="custom", base_url="")
    assert client.api_key == ""
    assert client.is_configured is False
    with pytest.raises(ValueError, match="base_url"):
        client.resolve_endpoint_url()


def test_bug7_placeholder_key_skipped_and_vlm_gemini_inferred(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(settings, "openai_api_key", "your_openai_api_key_here")
    monkeypatch.setattr(settings, "custom_api_key", "sk-real-fallback")
    client = LLMClient(provider="openai")
    assert client.api_key == "sk-real-fallback"

    monkeypatch.setattr(settings, "vlm_base_url", "https://generativelanguage.googleapis.com/v1beta/models")
    monkeypatch.setattr(settings, "vlm_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "AIza-real-gemini-key")
    engine = LightRAGEngine(
        working_dir=tmp_path,
        embedder=HashingEmbedder(dimension=32),
        reranker=CrossEncoderReranker(use_cross_encoder=False),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        llm_client=LLMClient(provider="ollama", base_url="http://127.0.0.1:11434/v1"),
    )
    try:
        vlm = engine._build_vlm_llm_client(engine.llm_client)
        assert vlm.provider == "gemini"
        assert vlm.is_openai_compatible is False
        assert vlm.api_key == "AIza-real-gemini-key"
    finally:
        engine.close()


def test_bug29_gemini_off_sends_thinking_budget_zero():
    captured: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        sse = 'data: {"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    client = LLMClient(
        provider="gemini",
        api_key="AIza-test",
        model_name="gemini-2.5-flash",
        reasoning_effort="off",
        transport=httpx.MockTransport(handler),
    )
    out = "".join(t for k, t in client.stream("hello") if k == "token")
    assert out == "Hi"
    assert captured["payload"]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_poc_ssrf_blocks_decimal_hex_and_private_ips_while_allowing_ollama(monkeypatch):
    """_validate_base_url blocks 2852039166, 0xa9fea9fe, 127.0.0.1:6333, and 10.x, while allowing Ollama :11434."""
    from src.config import settings

    monkeypatch.setattr(settings, "allow_private_llm_urls", False)
    monkeypatch.setattr(settings, "llm_base_url", "")

    for evil in (
        "http://2852039166/",
        "http://0xa9fea9fe/",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:6333",
        "http://10.0.0.5:8080/v1",
        "http://metadata.google.internal/computeMetadata/v1/",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            LLMClient(provider="custom", base_url=evil)

    # Ollama localhost:11434 remains allowed
    ok_ollama = LLMClient(provider="ollama", base_url="http://localhost:11434/v1")
    assert ok_ollama.is_configured is True


def test_poc_env_api_key_preserved_when_ui_echoes_server_base_url(monkeypatch):
    """When UI echoes settings.llm_base_url, server .env custom_api_key must be preserved (not zeroed)."""
    from src.config import settings

    monkeypatch.setattr(settings, "llm_base_url", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(settings, "custom_api_key", "sk-or-secret-test-key")

    # Same URL as server .env -> keep server key
    c_same = LLMClient(provider="custom", base_url="https://openrouter.ai/api/v1")
    assert c_same.api_key == "sk-or-secret-test-key"

    # Arbitrary external URL -> still zero out server key (SEC-01)
    c_evil = LLMClient(provider="custom", base_url="https://evil-attacker.example.com/v1")
    assert c_evil.api_key == ""


def test_poc_decompose_query_grounding_think_router_and_gemini_retry():
    """Verify decompose_query stopwords/T5, verify_grounding [Note:]/v2/multi-cite, _ThinkTagRouter, Gemini retry."""
    from src.agent.nodes import _ThinkTagRouter

    nodes = AgentNodes(retriever=SimpleNamespace())

    # 1. decompose_query must not emit 'Compare' or 'What' and must include 'T5'
    s1 = nodes.decompose_query({"question": "Compare BERT and GPT-3 and T5"})
    joined1 = " | ".join(s1["sub_queries"])
    assert "Compare methodology" not in joined1
    assert "BERT methodology" in joined1
    assert "GPT-3 methodology" in joined1
    assert "T5 methodology" in joined1

    s2 = nodes.decompose_query({"question": "What is the difference between BERT, GPT and T5?"})
    joined2 = " | ".join(s2["sub_queries"])
    assert "What methodology" not in joined2
    assert "T5 methodology" in joined2

    # 2. verify_grounding handles [Note: ...], version suffix v2, and semicolon multi-citations
    p1 = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="a_0", paper_id="2305.14314", paper_title="QLoRA",
            section_title="3 Method", page_numbers=[4],
            content="QLoRA uses 4-bit NormalFloat quantization and paged optimizers.",
        ),
        rerank_score=0.9,
    )
    p2 = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="b_0", paper_id="1706.03762", paper_title="Attention Is All You Need",
            section_title="3 Architecture", page_numbers=[3],
            content="Transformer uses multi-head self-attention without recurrence.",
        ),
        rerank_score=0.85,
    )
    ver = nodes.verify_grounding({
        "question": "Compare QLoRA and Transformer",
        "language": "en",
        "retrieved_passages": [p1, p2],
        "draft_answer": (
            "[Note: summary table] QLoRA uses 4-bit NormalFloat quantization [2305.14314v2: 3 Method, p.4] "
            "while Transformer uses multi-head self-attention [2305.14314: 3 Method, p.4; 1706.03762: 3 Architecture, p.3]."
        ),
    })
    assert ver["is_grounded"] is True
    assert "3/3" in ver["verification_notes"]

    # 3. _ThinkTagRouter handles stray </think> (Qwen3 template without opening <think>)
    router = _ThinkTagRouter()
    events = router.feed("internal reasoning</think>Final answer.") + router.flush()
    assert ("thinking", "internal reasoning") in events
    assert ("token", "Final answer.") in events
    assert all("</think>" not in txt for _, txt in events)

    # 4. Gemini retries without thinkingConfig on HTTP 400
    seen_cfgs: List[Dict[str, Any]] = []

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_cfgs.append(body.get("generationConfig", {}))
        if "thinkingConfig" in body.get("generationConfig", {}):
            return httpx.Response(400, json={"error": {"message": "thinkingBudget=0 unsupported"}})
        sse = 'data: {"candidates":[{"content":{"parts":[{"text":"Retried OK"}]}}]}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    gcli = LLMClient(
        provider="gemini",
        api_key="AIza-test",
        model_name="gemini-2.5-pro",
        reasoning_effort="off",
        transport=httpx.MockTransport(gemini_handler),
    )
    out = "".join(t for k, t in gcli.stream("hi") if k == "token")
    assert out == "Retried OK"
    assert len(seen_cfgs) == 2
    assert "thinkingConfig" in seen_cfgs[0]
    assert "thinkingConfig" not in seen_cfgs[1]


def test_poc_v5_ssrf_cgnat_ipv4_mapped_dns_fail_closed(monkeypatch):
    """SSRF validator blocks IPv4-mapped IPv6, CGNAT 100.64.0.0/10, and fails closed on DNS errors."""
    from src.config import settings

    monkeypatch.setattr(settings, "allow_private_llm_urls", False)
    monkeypatch.setattr(settings, "llm_base_url", "")
    monkeypatch.setattr(settings, "vlm_base_url", "")

    for bad_url in (
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[::ffff:127.0.0.1]:6333/collections",
        "http://100.64.0.1:8080/v1",
        "http://nonexistent-host-xyz.invalid/v1",
    ):
        with pytest.raises(ValueError):
            LLMClient(provider="custom", base_url=bad_url)


def test_ollama_qwen3_reasoning_off_sends_think_false_and_no_think_with_400_retry():
    import json

    import httpx

    from src.agent.nodes import LLMClient

    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(400, json={"error": "unknown field: think"})
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    client = LLMClient(
        provider="ollama",
        model_name="hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M",
        base_url="http://127.0.0.1:11434/v1",
        reasoning_effort="off",
        transport=httpx.MockTransport(handler),
    )
    out = "".join(t for k, t in client.stream("Extract entities", system="You are helpful."))
    assert out == "ok"
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("think") is False
    assert "/no_think" in seen_payloads[0]["messages"][0]["content"]
    assert "think" not in seen_payloads[1]
    assert "/no_think" in seen_payloads[1]["messages"][0]["content"]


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


def test_ollama_separate_reasoning_and_stray_close_framing():
    """Ollama separate reasoning keeps untagged content on token channel; stray </think> buffers reasoning across chunks."""
    # 1. Separate `reasoning` SSE field disables stray-</think> deferral immediately
    def separate_reasoning_handler(request: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"choices":[{"delta":{"reasoning":"Step 1 think"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"Final plain answer."}}]}\n\n'
            'data: [DONE]\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    cli = LLMClient(
        provider="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model_name="qwen3:4b",
        reasoning_effort="medium",
        transport=httpx.MockTransport(separate_reasoning_handler),
    )
    events = list(cli.stream("Explain QLoRA"))
    assert ("thinking", "Step 1 think") in events
    assert ("token", "Final plain answer.") in events

    # 2. Multi-chunk stray </think> never leaks reasoning into token channel
    router = _ThinkTagRouter(start_in_thinking=False, defer_stray_close=True)
    e1 = router.feed("Internal trace part 1 ")
    e2 = router.feed("part 2</think>Visible answer")
    e3 = router.flush()
    all_ev = e1 + e2 + e3
    tokens = "".join(t for k, t in all_ev if k == "token")
    thinking = "".join(t for k, t in all_ev if k == "thinking")
    assert tokens == "Visible answer"
    assert thinking == "Internal trace part 1 part 2"

    # 3. Untagged Qwen3 output without </think> flushes to token, not thinking
    r2 = _ThinkTagRouter(start_in_thinking=False, defer_stray_close=True)
    evs2 = r2.feed("Plain text ") + r2.feed("without tags") + r2.flush()
    assert "".join(t for k, t in evs2 if k == "token") == "Plain text without tags"
    assert not any(k == "thinking" for k, _ in evs2)


def test_soft_wrap_citation_and_question_starter_entity_resolution():
    """Soft-wrapped [id: sec,\np.1] citations parse cleanly and comparison starters don't shift ordinal entities."""
    assert extract_citation_ids("Claim here [study: Method,\np.1].", valid_ids={"study"}) == ["study"]

    nodes = AgentNodes()
    hist = [
        ChatTurn(role="user", content="Can you compare BERT and RoBERTa on GLUE?"),
        ChatTurn(role="assistant", content="BERT [1810.04805: 2 Method, p.2] vs RoBERTa [1907.11692: 3 Exp, p.4]."),
    ]
    resolved = nodes.resolve_conversational_query("What pretraining data did the second model use?", hist)
    assert "RoBERTa" in resolved and "1907.11692" in resolved


def test_agent_nodes_synthesize_includes_history_without_prompt_override():
    """synthesize_answer and synthesize_answer_stream pass state['history'] when prompt_override is None."""
    seen_prompts: List[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][-1]["content"])
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "Answer [p1: Method, p.1]."}}]},
        )

    llm = LLMClient(
        provider="custom",
        base_url="http://localhost:11434/v1",
        model_name="qwen",
        transport=httpx.MockTransport(_handler),
    )
    nodes = AgentNodes(llm_client=llm)
    p = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="c1",
            paper_id="p1",
            paper_title="Paper 1",
            section_title="Method",
            page_numbers=[1],
            content="QLoRA uses 4-bit NormalFloat quantization.",
        ),
        rerank_score=0.9,
    )
    history = [ChatTurn(role="user", content="Tell me about QLoRA memory savings")]
    state = {"question": "What about its precision?", "language": "en", "retrieved_passages": [p], "history": history}

    nodes.synthesize_answer(dict(state))
    list(nodes.synthesize_answer_stream(dict(state)))

    assert len(seen_prompts) == 2
    assert all("Recent Conversation History" in pr and "QLoRA memory savings" in pr for pr in seen_prompts)
