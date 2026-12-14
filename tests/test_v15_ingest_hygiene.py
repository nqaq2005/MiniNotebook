from pathlib import Path
import pytest

from src.config import Settings, settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HashingEmbedder
from src.models.schemas import PaperMetadata
from src.rag_engines.lightrag_engine import LightRAGEngine, _LightRAGIndexingError


class _FakeKVStore:
    def __init__(self, initial=None):
        self._data = dict(initial or {})
        self.persisted = 0
        self.deleted_batches = []

    async def get_docs_by_status(self, status):
        st_str = str(status).strip().lower().split(".")[-1]
        return {
            k: v
            for k, v in self._data.items()
            if str(v.get("status", "")).strip().lower() == st_str
        }

    async def delete(self, ids):
        self.deleted_batches.append(list(ids))
        for i in ids:
            self._data.pop(i, None)

    async def index_done_callback(self):
        self.persisted += 1


def test_default_equation_processing_disabled(monkeypatch):
    monkeypatch.delenv("RAG_ANYTHING_ENABLE_EQUATION", raising=False)
    fresh = Settings(_env_file=None)
    assert fresh.rag_anything_enable_equation is False


def test_prune_stuck_doc_status_removes_only_non_processed_before_insert(tmp_path):
    doc_status = _FakeKVStore(
        {
            "old_done": {"status": "processed"},
            "zombie_pending": {"status": "pending"},
            "zombie_proc": {"status": "processing"},
            "zombie_fail": {"status": "failed"},
        }
    )
    full_docs = _FakeKVStore(
        {
            "old_done": {"content": "keep"},
            "zombie_pending": {"content": "drop1"},
            "zombie_proc": {"content": "drop2"},
            "zombie_fail": {"content": "drop3"},
        }
    )

    class _FakeLightRAG:
        def __init__(self):
            self.doc_status = doc_status
            self.full_docs = full_docs
            self.inserted_snapshot = None

        async def ainsert(self, texts, ids=None):
            # Capture doc_status keys at the moment ainsert runs
            self.inserted_snapshot = dict(self.doc_status._data)

    class _FakeParser:
        def parse_pdf_to_pages(self, pdf_path, paper_id):
            return [{"page": 1, "text": "# Intro\nClean paper body text for testing."}]

    lr = _FakeLightRAG()
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        parser=_FakeParser(),
        lightrag_instance=lr,
    )
    pdf = tmp_path / "clean_paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    res = eng.ingest_local_pdf(pdf, title="Clean Paper")
    assert res["chunks_indexed"] >= 1
    # All zombie entries must have been pruned BEFORE ainsert ran
    assert lr.inserted_snapshot == {"old_done": {"status": "processed"}}
    assert set(doc_status._data.keys()) == {"old_done"}
    assert set(full_docs._data.keys()) == {"old_done"}
    assert doc_status.persisted >= 1
    assert full_docs.persisted >= 1
    eng.close()


def test_html_indexing_failure_does_not_cascade_to_pdf_download(tmp_path, monkeypatch):
    class _FailingLightRAG:
        async def ainsert(self, texts, ids=None):
            raise RuntimeError("Ollama timed out during entity extraction")

    class _CountingFetcher:
        def __init__(self):
            self.pdf_downloads = 0

        def enrich_citations_openalex(self, paper):
            return paper

        def download_pdf(self, paper):
            self.pdf_downloads += 1
            raise AssertionError("Should not fall back to PDF download on LLM/indexing error")

    class _StubHTMLParser:
        @staticmethod
        def build_html_url(pid):
            return f"https://arxiv.org/html/{pid}"

        def fetch_and_parse(self, paper_id, output_dir=None, download_images=True):
            return [
                {"type": "text", "text": "1 Introduction", "text_level": 2, "page_idx": 0},
                {"type": "text", "text": "Substantial HTML body paragraph.", "page_idx": 0},
            ]

    monkeypatch.setattr(settings, "arxiv_prefer_html", True)
    monkeypatch.setattr(settings, "parsed_md_dir", tmp_path / "parsed_md")

    fetcher = _CountingFetcher()
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        fetcher=fetcher,
        html_parser=_StubHTMLParser(),
        lightrag_instance=_FailingLightRAG(),
    )
    paper = PaperMetadata(paper_id="2401.08740", title="SiT", abstract="Abstract text.")

    with pytest.raises(_LightRAGIndexingError):
        eng.ingest_single_paper(paper)
    assert fetcher.pdf_downloads == 0
    eng.close()


def test_multimodal_indexing_failure_does_not_fallback_to_pymupdf_but_parse_failure_does(tmp_path):
    class _FakeLightRAG:
        def __init__(self):
            self.deleted_ids = []
            self.ainsert_calls = 0

        async def adelete_by_doc_id(self, doc_id):
            self.deleted_ids.append(doc_id)

        async def ainsert(self, texts, ids=None):
            self.ainsert_calls += 1

    class _CountingParser:
        def __init__(self):
            self.calls = 0

        def parse_pdf_to_pages(self, pdf_path, paper_id):
            self.calls += 1
            return [{"page": 1, "text": "# Intro\nFallback PyMuPDF text."}]

    # Case A: parse succeeds, insert_content_list fails => must abort without fallback & clean up doc_id
    class _RAIndexFail:
        def __init__(self, lightrag):
            self.lightrag = lightrag

        async def parse_document(self, file_path, output_dir):
            return [{"type": "text", "text": "Parsed multimodal paragraph.", "page_idx": 0}]

        async def insert_content_list(self, content_list, file_path, doc_id):
            raise RuntimeError("LLM connection reset during multimodal insert")

    lr_a = _FakeLightRAG()
    parser_a = _CountingParser()
    eng_a = LightRAGEngine(
        working_dir=tmp_path / "lr_a",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "ga.json"),
        parser=parser_a,
        lightrag_instance=lr_a,
        rag_anything_instance=_RAIndexFail(lr_a),
    )
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    with pytest.raises(_LightRAGIndexingError):
        eng_a.ingest_local_pdf(pdf, title="Paper A")
    assert parser_a.calls == 0
    assert lr_a.ainsert_calls == 0
    assert len(lr_a.deleted_ids) == 1
    eng_a.close()

    # Case B: parse_document fails => SHOULD fall back cleanly to PyMuPDF parser
    class _RAParseFail:
        def __init__(self, lightrag):
            self.lightrag = lightrag

        async def parse_document(self, file_path, output_dir):
            raise RuntimeError("MinerU binary missing")

        async def insert_content_list(self, content_list, file_path, doc_id):
            raise AssertionError("Should not be called when parse_document fails")

    lr_b = _FakeLightRAG()
    parser_b = _CountingParser()
    eng_b = LightRAGEngine(
        working_dir=tmp_path / "lr_b",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "gb.json"),
        parser=parser_b,
        lightrag_instance=lr_b,
        rag_anything_instance=_RAParseFail(lr_b),
    )
    res_b = eng_b.ingest_local_pdf(pdf, title="Paper B")
    assert res_b["chunks_indexed"] >= 1
    assert parser_b.calls == 1
    assert lr_b.ainsert_calls == 1
    eng_b.close()


def test_ingest_local_pdf_skips_if_already_indexed_unless_forced(tmp_path):
    class _FakeLightRAG:
        def __init__(self):
            self.ainsert_calls = 0

        async def ainsert(self, texts, ids=None):
            self.ainsert_calls += 1

    class _FakeParser:
        def __init__(self):
            self.calls = 0

        def parse_pdf_to_pages(self, pdf_path, paper_id):
            self.calls += 1
            return [{"page": 1, "text": "# Section 1\nLocal PDF content for skip test."}]

    lr = _FakeLightRAG()
    parser = _FakeParser()
    eng = LightRAGEngine(
        working_dir=tmp_path / "lr",
        embedder=HashingEmbedder(),
        citation_graph=CitationGraphStore(graph_path=tmp_path / "g.json"),
        parser=parser,
        lightrag_instance=lr,
    )
    pdf = tmp_path / "my_notes.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    first = eng.ingest_local_pdf(pdf, title="My Notes")
    assert first["chunks_indexed"] >= 1
    assert lr.ainsert_calls == 1
    assert parser.calls == 1

    # Second call without force => skipped immediately
    second = eng.ingest_local_pdf(pdf, title="My Notes")
    assert second["chunks_indexed"] == 0
    assert second.get("skipped") is True
    assert lr.ainsert_calls == 1
    assert parser.calls == 1

    # Third call with force=True => re-indexes
    third = eng.ingest_local_pdf(pdf, title="My Notes", force=True)
    assert third["chunks_indexed"] >= 1
    assert lr.ainsert_calls == 2
    assert parser.calls == 2
    eng.close()
