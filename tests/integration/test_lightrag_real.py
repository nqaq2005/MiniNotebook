"""Integration tests that drive the *real* LightRAG (lightrag-hku) with a deterministic fake LLM.

They are skipped automatically when ``lightrag-hku`` is not installed and are selected with
``pytest -m integration``. No network access or API keys are required: embeddings use
``HashingEmbedder`` and the LLM callback returns well-formed LightRAG extraction records.
"""

from __future__ import annotations

import asyncio
import re
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lightrag", reason="real lightrag-hku is required for integration tests")
pymupdf = pytest.importorskip("pymupdf")

from src.agent.nodes import LLMClient  # noqa: E402
from src.indexing.citation_graph import CitationGraphStore  # noqa: E402
from src.indexing.vector_store import HashingEmbedder  # noqa: E402
from src.ingestion.pdf_parser import AcademicPDFParser  # noqa: E402
from src.rag_engines.lightrag_engine import LightRAGEngine  # noqa: E402
from src.retrieval.reranker import CrossEncoderReranker  # noqa: E402

pytestmark = pytest.mark.integration

_TUPLE = "<|#|>"
_DONE = "<|COMPLETE|>"


def _make_pdf(path: Path, title: str, body: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), title, fontsize=18)
    # insert_textbox wraps text inside the page; insert_text would clip long lines outside the page.
    rc = page.insert_textbox(pymupdf.Rect(72, 110, 520, 760), body, fontsize=11)
    assert rc >= 0, "test PDF body overflowed the page"
    doc.save(str(path))
    doc.close()
    return path


class _FakeLLM:
    """Deterministic LLM callback: emits one entity pair per chunk and an answer for queries."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0

    async def __call__(
        self, prompt: str, system_prompt: str | None = None, history_messages: Any = None, **kwargs: Any
    ) -> str:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if kwargs.get("keyword_extraction"):
            return '{"high_level_keywords": ["transformer"], "low_level_keywords": ["attention"]}'
        if _TUPLE in (system_prompt or "") or _TUPLE in prompt:
            return (
                f"entity{_TUPLE}Attention{_TUPLE}concept{_TUPLE}Attention mechanism described in the paper.\n"
                f"entity{_TUPLE}Transformer{_TUPLE}method{_TUPLE}Transformer architecture.\n"
                f"relation{_TUPLE}Transformer{_TUPLE}Attention{_TUPLE}uses{_TUPLE}Transformer uses attention.\n"
                f"{_DONE}"
            )
        return "A grounded answer."


class _CharTokenizer:
    """Offline tokenizer: LightRAG's default tiktoken encoding is downloaded from the network on first use."""

    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


@pytest.fixture(autouse=True)
def _offline_lightrag_tokenizer(monkeypatch):
    import lightrag.lightrag as lr_mod
    from lightrag.utils import Tokenizer

    monkeypatch.setattr(lr_mod, "TiktokenTokenizer", lambda model_name="offline": Tokenizer(model_name, _CharTokenizer()))


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    # Force the plain-text LightRAG path (no RAG-Anything/mineru parsing in tests).
    monkeypatch.setitem(sys.modules, "raganything", None)
    engines: list[LightRAGEngine] = []

    def _factory(name: str = "nb", llm: _FakeLLM | None = None) -> tuple[LightRAGEngine, _FakeLLM]:
        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)
        fake = llm or _FakeLLM()
        eng = LightRAGEngine(
            working_dir=root / "lightrag",
            embedder=HashingEmbedder(dimension=64),
            reranker=CrossEncoderReranker(use_cross_encoder=False),
            citation_graph=CitationGraphStore(graph_path=root / "graph.json"),
            llm_client=LLMClient(provider="gemini", api_key="test-key"),
            parser=AcademicPDFParser(output_dir=root / "parsed"),
            workspace=name,
        )
        eng._llm_model_func = fake  # type: ignore[method-assign]
        engines.append(eng)
        return eng, fake

    yield _factory
    for eng in engines:
        try:
            eng.close()
        except Exception:
            pass


def _doc_status_ids(eng: LightRAGEngine) -> set[str]:
    lr = eng._lightrag
    assert lr is not None
    data = getattr(lr.doc_status, "_data", None) or {}
    return set(data.keys())


def test_ingest_local_pdf_indexes_real_lightrag(make_engine, tmp_path):
    eng, fake = make_engine("alpha")
    pdf = _make_pdf(
        tmp_path / "attention.pdf",
        "Attention Is All You Need",
        "The Transformer relies on self attention. " * 12,
    )
    info = eng.ingest_local_pdf(pdf, title="Attention Is All You Need")
    assert info["chunks_indexed"] > 0
    assert fake.calls > 0
    assert eng.citation_graph.has_ingested_paper(info["paper_id"])
    assert any(c.paper_id == info["paper_id"] for c in eng.chunks_by_id.values())
    assert eng.sidecar_path.is_file()
    # Every backend doc the sidecar knows about must be PROCESSED in the real doc_status store.
    backend_ids = set(eng.doc_ids_by_paper[info["paper_id"]])
    assert backend_ids and backend_ids <= _doc_status_ids(eng)


def test_delete_paper_cleans_real_lightrag_state(make_engine, tmp_path):
    eng, _ = make_engine("beta")
    pdf = _make_pdf(tmp_path / "gnn.pdf", "Graph Networks", "Message passing over graphs. " * 12)
    info = eng.ingest_local_pdf(pdf, title="Graph Networks")
    pid = info["paper_id"]
    backend_ids = set(eng.doc_ids_by_paper[pid])
    assert backend_ids

    removed = eng.delete_paper(pid)
    assert removed > 0
    assert not any(c.paper_id == pid for c in eng.chunks_by_id.values())
    assert pid not in eng.doc_ids_by_paper
    assert backend_ids.isdisjoint(_doc_status_ids(eng))


def test_reindex_replaces_old_backend_docs(make_engine, tmp_path):
    eng, _ = make_engine("gamma")
    pdf = _make_pdf(tmp_path / "rl.pdf", "Reinforcement", "Policy gradient methods. " * 12)
    first = eng.ingest_local_pdf(pdf, title="Reinforcement")
    pid = first["paper_id"]
    old_ids = set(eng.doc_ids_by_paper[pid])

    _make_pdf(pdf, "Reinforcement v2", "Actor critic methods with new content. " * 12)
    second = eng.ingest_local_pdf(pdf, title="Reinforcement v2", force=True)
    assert second["chunks_indexed"] > 0
    new_ids = set(eng.doc_ids_by_paper[pid])
    assert new_ids and new_ids.isdisjoint(old_ids)
    live = _doc_status_ids(eng)
    assert new_ids <= live
    assert old_ids.isdisjoint(live), "stale backend docs must be removed from LightRAG after re-index"


def test_concurrent_notebooks_share_loop_without_cross_loop_errors(make_engine, tmp_path):
    """Regression for 'asyncio.Lock is bound to a different event loop' (Colab, v17)."""
    engines = [make_engine(f"nb{i}")[0] for i in range(3)]
    pdfs = [
        _make_pdf(tmp_path / f"p{i}.pdf", f"Paper {i}", f"Distinct content number {i}. " * 15) for i in range(3)
    ]
    errors: list[BaseException] = []
    results: list[dict[str, Any]] = []

    def _worker(eng: LightRAGEngine, pdf: Path, idx: int) -> None:
        try:
            results.append(eng.ingest_local_pdf(pdf, title=f"Paper {idx}"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(e, p, i)) for i, (e, p) in enumerate(zip(engines, pdfs, strict=True))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, [repr(e) for e in errors]
    assert len(results) == 3
    assert not any(re.search("different event loop", repr(e)) for e in errors)
    assert all(r["chunks_indexed"] > 0 for r in results)


def test_query_context_reaches_indexed_paper(make_engine, tmp_path):
    eng, _ = make_engine("delta")
    pdf = _make_pdf(
        tmp_path / "attn.pdf", "Self attention study", "Self attention lets each token attend to every other token. " * 10
    )
    info = eng.ingest_local_pdf(pdf, title="Self attention study")

    question = "How does self attention let each token attend to other tokens?"
    raw = eng._loop_runner.run(eng._query_raw_contexts_async([question], "mix"))
    assert raw, "real LightRAG returned no context for an indexed paper"
    passages, _related, _kg = eng._reconstruct_passages_and_kg(
        question=question, sub_queries=[question], raw_contexts=raw, paper_id_filter=None, rerank_query=question
    )
    assert passages, "context could not be mapped back to sidecar chunks"
    assert {p.chunk.paper_id for p in passages} == {info["paper_id"]}


def test_llm_timeout_fails_cleanly_without_stuck_docs(make_engine, tmp_path, monkeypatch):
    """A hung LLM must fail the ingest and leave no PENDING/PROCESSING/FAILED doc or sidecar chunk behind."""
    from src.config import settings

    monkeypatch.setattr(settings, "lightrag_llm_timeout", 1)
    eng, _ = make_engine("epsilon", llm=_FakeLLM(delay=30.0))
    pdf = _make_pdf(tmp_path / "slow.pdf", "Slow paper", "Content that never finishes extracting. " * 12)

    with pytest.raises(Exception):  # noqa: B017 - any failure type is acceptable; the cleanup is what matters
        eng.ingest_local_pdf(pdf, title="Slow paper")

    pid = "slow"
    assert not eng.citation_graph.has_ingested_paper(pid)
    assert not any(c.paper_id == pid for c in eng.chunks_by_id.values())
    assert pid not in eng.doc_ids_by_paper
    assert _doc_status_ids(eng) == set(), "failed ingest left orphan docs in LightRAG doc_status"
