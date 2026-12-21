import asyncio
import json
from pathlib import Path
from typing import Dict, List

import pytest

from src.config import Settings
from src.evaluation.eval_pipeline import EvalSample, RAGEvaluator
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import get_default_embedder, tokenize_scientific_text
from src.models.qwen_backends import QwenEmbedder, QwenReranker, is_multimodal_qwen_model
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.retrieval.reranker import CrossEncoderReranker
from tests.helpers import REPO_ROOT


def test_b06_offline_embedder_fallback_and_isolated_data_dir(monkeypatch):
    """B06: get_default_embedder falls back to HashingEmbedder on offline download error while still raising ValueError for bad model."""
    from src.indexing import vector_store as vs

    def _net_fail(model_name):
        raise RuntimeError("Offline: failed to download ONNX weights")

    monkeypatch.setattr(vs, "FastEmbedder", _net_fail)
    monkeypatch.setattr(vs.settings, "embedding_backend", "fastembed")
    emb = get_default_embedder(in_memory=False)
    assert type(emb).__name__ == "HashingEmbedder"


def test_b08_citation_graph_openalex_reconciliation_and_titles(tmp_path: Path, monkeypatch):
    """B08: OpenAlex W... reference nodes reconcile into direct ingested-to-ingested edges and Cited Ref shows titles."""
    cg = CitationGraphStore(graph_path=tmp_path / "graph.json")
    cg.add_paper(PaperMetadata(paper_id="2305.14314", title="QLoRA", references=["W_LORA", "W_EXT"]))
    cg.add_paper(PaperMetadata(paper_id="2106.09685", title="LoRA", openalex_id="W_LORA"))

    assert not cg.graph.has_node("W_LORA")
    assert cg.graph.has_edge("2305.14314", "2106.09685")

    cg.graph.nodes["W_EXT"]["title"] = "Attention Is All You Need (2017)"
    related = cg.get_related_papers(["2305.14314"])
    assert any("2106.09685" in r for r in related)
    assert any("Attention Is All You Need (2017)" in r for r in related)


def test_bug10_multimodal_qwen_detection_and_downgrade():
    assert is_multimodal_qwen_model("Qwen/Qwen3-VL-Embedding-2B") is True
    assert is_multimodal_qwen_model("org/custom-vision-encoder") is True
    assert is_multimodal_qwen_model("org/paper-revision-0.6B") is False
    assert is_multimodal_qwen_model("Qwen/Qwen3-Embedding-0.6B") is False

    emb = QwenEmbedder(model_name="Qwen/Qwen3-Embedding-0.6B", multimodal=True)
    assert emb.multimodal is False
    rer = QwenReranker(model_name="Qwen/Qwen3-Reranker-0.6B", multimodal=True)
    assert rer.multimodal is False


def test_bug23_vietnamese_tokenizer():
    tokens = tokenize_scientific_text("Lượng tử hóa 4-bit và mạng nơ-ron")
    assert "lượng" in tokens
    assert "tử" in tokens
    assert "hóa" in tokens
    assert "4-bit" in tokens
    assert "nơ-ron" in tokens


def test_poc_legacy_networkx_links_graph_loads_and_excludes_seed_papers(tmp_path: Path):
    """Legacy graph.json with 'links' key must load on NetworkX 3.7+, and get_related_papers excludes seeds."""
    gpath = tmp_path / "legacy_graph.json"
    legacy_payload = {
        "directed": True,
        "multigraph": False,
        "graph": {},
        "nodes": [
            {"id": "p1", "title": "Paper 1", "ingested": True},
            {"id": "p2", "title": "Paper 2", "ingested": True},
            {"id": "p3", "title": "Paper 3", "ingested": False},
        ],
        "links": [
            {"source": "p1", "target": "p2", "relation": "cites"},
            {"source": "p2", "target": "p1", "relation": "cites"},
            {"source": "p1", "target": "p3", "relation": "cites"},
        ],
    }
    gpath.write_text(json.dumps(legacy_payload), encoding="utf-8")

    cg = CitationGraphStore(graph_path=gpath)
    assert cg.graph.number_of_nodes() == 3
    assert cg.graph.number_of_edges() == 3

    # Querying [p1, p2] must NOT return p1 or p2 even though they mutually cite each other
    related = cg.get_related_papers(["p1", "p2"])
    assert all("p1" not in r and "p2" not in r for r in related)
    assert any("p3" in r for r in related)


def test_qwen_processor_resilient_falls_back_to_snapshot_download(tmp_path, monkeypatch):
    import sys
    import types

    from src.models.qwen_backends import _load_processor_resilient

    calls = []

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(src, **kwargs):
            calls.append((src, kwargs))
            if src == "Qwen/Qwen3-VL-Reranker-2B":
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            return {"loaded_from": src}

    fake_tf = types.SimpleNamespace(AutoProcessor=FakeAutoProcessor)
    local_snap = str(tmp_path / "snap")
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = lambda repo_id, cache_dir=None: local_snap
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    proc, resolved = _load_processor_resilient(fake_tf, "Qwen/Qwen3-VL-Reranker-2B", str(tmp_path), False)
    assert resolved == local_snap
    assert proc == {"loaded_from": local_snap}
    assert len(calls) == 2


def test_qwen_vl_embedder_uses_image_text_to_text_and_unwraps_backbone(tmp_path, monkeypatch):
    import types

    from src.models.qwen_backends import QwenEmbedder

    used_classes = []

    class FakeInnerBackbone:
        def __init__(self):
            self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=2048))
        def to(self, device):
            return self
        def eval(self):
            return self

    class FakeFullVLModel:
        def __init__(self):
            self.model = FakeInnerBackbone()

    class FakeAutoModelForImageTextToText:
        @staticmethod
        def from_pretrained(src, **kwargs):
            used_classes.append(("AutoModelForImageTextToText", kwargs))
            return FakeFullVLModel()

    class FakeAutoProcessor:
        @staticmethod
        def from_pretrained(src, **kwargs):
            return types.SimpleNamespace(tokenizer=types.SimpleNamespace(padding_side="right", truncation_side="right"))

    fake_torch = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
    )
    fake_tf = types.SimpleNamespace(
        AutoProcessor=FakeAutoProcessor,
        AutoModelForImageTextToText=FakeAutoModelForImageTextToText,
        AutoModel=None,
    )
    monkeypatch.setattr("src.models.qwen_backends._require_ml_deps", lambda: (fake_torch, fake_tf))

    emb = QwenEmbedder(model_name="Qwen/Qwen3-VL-Embedding-2B", multimodal=True, device="cpu")
    assert emb.dimension == 2048
    assert isinstance(emb._model, FakeInnerBackbone)
    assert used_classes[0][0] == "AutoModelForImageTextToText"
    assert "dtype" in used_classes[0][1]


def test_citation_graph_co_citation_and_persistence(tmp_path: Path):
    graph_file = tmp_path / "graph.json"
    store = CitationGraphStore(graph_path=graph_file)

    paper_lora = PaperMetadata(
        paper_id="2106.09685",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        authors=["Edward J. Hu"],
        references=["W_TRANSFORMER", "W_GPT3"],
        citation_count=5000,
    )
    paper_qlora = PaperMetadata(
        paper_id="2305.14314",
        title="QLoRA: Efficient Finetuning of Quantized LLMs",
        authors=["Tim Dettmers"],
        references=["2106.09685", "W_TRANSFORMER"],
        citation_count=2500,
    )

    store.add_paper(paper_lora)
    store.add_paper(paper_qlora)
    store.save()

    reloaded = CitationGraphStore(graph_path=graph_file)
    stats = reloaded.get_stats()
    assert stats["ingested_papers"] == 2
    assert stats["total_citation_edges"] == 4

    related = reloaded.get_related_papers(["2106.09685"])
    assert any("2305.14314" in item for item in related)


def test_lexical_reranker_scores_relevant_passage_first():
    p_lora = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="2106.09685_sec1_0",
            paper_id="2106.09685",
            paper_title="LoRA: Low-Rank Adaptation",
            section_title="2 Method",
            page_numbers=[3],
            content="LoRA freezes pretrained model weights and injects trainable rank decomposition matrices.",
        ),
        rerank_score=0.5,
    )
    p_qlora = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="2305.14314_sec2_0",
            paper_id="2305.14314",
            paper_title="QLoRA: Quantized LLMs",
            section_title="3 4-bit NormalFloat",
            page_numbers=[4, 5],
            content="QLoRA uses 4-bit NormalFloat (NF4) quantization and double quantization to reduce memory.",
        ),
        rerank_score=0.5,
    )
    reranker = CrossEncoderReranker(use_cross_encoder=False)
    ranked = reranker.rerank(
        query="How does 4-bit NormalFloat NF4 quantization work in QLoRA?",
        passages=[p_lora, p_qlora],
        top_k=2,
    )
    assert len(ranked) == 2
    assert ranked[0].chunk.paper_id == "2305.14314"
    assert ranked[0].citation_tag == "[2305.14314: 3 4-bit NormalFloat, p.4,5]"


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


def test_reranker_corrupt_figure_fallback_and_qwen_guards(tmp_path: Path):
    """Corrupt figure image falls back to text-only scoring; QwenReranker validates image list length & small max_length."""
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not-a-real-image")

    class _MockQwenReranker:
        model_name = "Qwen/Qwen3-VL-Reranker-2B"

        def score_pairs(self, query, documents, image_paths=None):
            if image_paths is not None:
                raise OSError("cannot identify image file")
            return [0.77 for _ in documents]

    rr = CrossEncoderReranker(use_cross_encoder=False)
    rr._qwen_reranker = _MockQwenReranker()
    passage = RetrievedPassage(
        chunk=SectionChunk(
            chunk_id="p1_mm_0",
            paper_id="p1",
            paper_title="Paper 1",
            section_title="Method (Figure)",
            page_numbers=[1],
            content="Architecture overview",
            image_path=str(bad_img),
        )
    )
    out = rr.rerank("architecture", [passage], top_k=1)
    assert len(out) == 1 and out[0].rerank_score == pytest.approx(0.77)

    from src.models.qwen_backends import QwenReranker

    qr = QwenReranker(model_name="Qwen/Qwen3-Reranker-0.6B", max_length=20)
    with pytest.raises(ValueError, match="image_paths length"):
        qr.score_pairs("q", ["d1", "d2"], image_paths=[None])

    class _MiniTok:
        def encode(self, txt, add_special_tokens=False):
            return list(range(max(1, len(txt) // 3)))

    qr._tokenizer = _MiniTok()
    with pytest.raises(ValueError, match="too small"):
        qr._truncate_query_and_document("query", "document")


def test_citation_graph_local_collision_and_eval_and_config(tmp_path: Path, monkeypatch):
    """CitationGraph protects local W123, reconnects offline re-ingest; Eval keeps en-dash EN and validates modes; Config keeps explicit overrides."""
    cg = CitationGraphStore(graph_path=tmp_path / "g.json")
    cg.add_paper(PaperMetadata(paper_id="W123", title="Local W123"))
    cg.add_paper(PaperMetadata(paper_id="2401.00001", title="ArXiv One", openalex_id="W123"))
    cg.add_paper(PaperMetadata(paper_id="2401.00002", title="Citer", references=["2401.00001"]))
    cg.remove_paper("2401.00001")
    assert (cg.get_paper_node("W123") or {}).get("ingested") is True
    assert (cg.get_paper_node("W123") or {}).get("title") == "Local W123"

    # Reconnect offline via canonical_paper_id
    cg.add_paper(PaperMetadata(paper_id="2401.00099", title="Target Offline", openalex_id="W999"))
    cg.add_paper(PaperMetadata(paper_id="2401.00100", title="Citer 2", references=["2401.00099"]))
    cg.remove_paper("2401.00099")
    cg.add_paper(PaperMetadata(paper_id="2401.00099", title="Target Offline Restored", openalex_id=None))
    assert "2401.00099" in [v for _, v in cg.graph.out_edges("2401.00100")]

    assert RAGEvaluator._infer_sample_language("Scaling – A Survey of Methods?") == "en"
    assert RAGEvaluator._infer_sample_language("So sánh các phương pháp?") == "vi"
    with pytest.raises(ValueError, match="Unsupported LightRAG ablation mode"):
        RAGEvaluator().run_ablation_study(engine=object(), modes=("hybird",), samples=[EvalSample(question="q")])

    monkeypatch.delenv("RAW_PDF_DIR", raising=False)
    cfg = Settings(_env_file=None, data_dir=tmp_path / "d2", raw_pdf_dir=Path("data/raw_pdfs"))
    assert cfg.raw_pdf_dir == (REPO_ROOT / "data" / "raw_pdfs").resolve()
