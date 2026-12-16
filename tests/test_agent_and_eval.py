from pathlib import Path

from src.agent.nodes import LLMClient
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.models.schemas import PaperMetadata, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from tests.test_lightrag_engine import FakeLightRAG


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
    from src.config import Settings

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
    from src.ingestion.arxiv_fetcher import ArxivFetcher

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
    from src.ingestion.chunker import SectionAwareChunker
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
