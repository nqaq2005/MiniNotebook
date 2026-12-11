import glob
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import HybridVectorStore
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.models.schemas import PaperMetadata


def sanitize_local_paper_id(stem: str) -> str:
    """Normalize local PDF stems into safe paper IDs (no spaces, brackets, slashes, or glob wildcards)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (stem or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or "local_paper"


def infer_pdf_title(
    pdf_path: Path,
    pages_data: Optional[List[Dict]],
    explicit_title: Optional[str] = None,
) -> str:
    """Infer a paper title from explicit input, first parsed Markdown line, or PDF filename."""
    if explicit_title:
        return explicit_title
    inferred = pdf_path.stem.replace("_", " ").replace("-", " ")
    if pages_data:
        for line in pages_data[0].get("text", "").splitlines():
            cleaned = line.lstrip("#* ").strip()
            if cleaned and not cleaned.startswith("<!--"):
                return cleaned[:140]
    return inferred


def cleanup_paper_disk_files(paper_id: str) -> None:
    """Delete cached raw PDF, parsed Markdown, and multimodal output directory for a paper."""
    safe_id = paper_id.replace("/", "_")
    escaped_id = glob.escape(safe_id)
    for pattern, directory in ((f"{escaped_id}.pdf", settings.raw_pdf_dir), (f"{escaped_id}*.md", settings.parsed_md_dir)):
        for fpath in directory.glob(pattern):
            try:
                fpath.unlink(missing_ok=True)
            except Exception:
                pass
    parsed_subdir = settings.parsed_md_dir / safe_id
    if parsed_subdir.is_dir():
        shutil.rmtree(parsed_subdir, ignore_errors=True)


class IngestionPipeline:
    """End-to-end Ingestion & Indexing Pipeline for HybridVectorStore + CitationGraphStore."""

    def __init__(
        self,
        vector_store: HybridVectorStore,
        citation_graph: CitationGraphStore,
        fetcher: Optional[ArxivFetcher] = None,
        parser: Optional[AcademicPDFParser] = None,
        chunker: Optional[SectionAwareChunker] = None,
    ):
        self.vector_store = vector_store
        self.citation_graph = citation_graph
        self.fetcher = fetcher or ArxivFetcher()
        self.parser = parser or AcademicPDFParser()
        self.chunker = chunker or SectionAwareChunker()

    def ingest_topic(self, query: str, max_papers: int = 3) -> Dict[str, object]:
        papers = self.fetcher.search_papers(query=query, max_results=max_papers)
        total_chunks, success_count, failed = 0, 0, []
        for paper in papers:
            try:
                total_chunks += self.ingest_single_paper(paper)
                success_count += 1
            except Exception as exc:
                failed.append({"paper_id": paper.paper_id, "error": str(exc)})
        if success_count > 0:
            self.citation_graph.resolve_reference_titles(max_nodes=40)
            self.citation_graph.save()
        return {"papers_ingested": success_count, "chunks_indexed": total_chunks, "failed": failed}

    def ingest_single_paper(self, paper: PaperMetadata, force: bool = False) -> int:
        if not force and self.citation_graph.graph.has_node(paper.paper_id):
            if self.citation_graph.graph.nodes[paper.paper_id].get("ingested", False):
                if any(c.paper_id == paper.paper_id for c in self.vector_store.chunks_by_id.values()):
                    return 0

        paper = self.fetcher.enrich_citations_openalex(paper)
        pdf_path = self.fetcher.download_pdf(paper)
        pages_data = self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper.paper_id)
        chunks = self.chunker.chunk_paper(paper=paper, pages_data=pages_data)

        old_cids = [cid for cid, c in self.vector_store.chunks_by_id.items() if c.paper_id == paper.paper_id]
        indexed_count = self.vector_store.index_chunks(chunks)
        new_cid_set = {c.chunk_id for c in chunks}
        stale_cids = [cid for cid in old_cids if cid not in new_cid_set]
        if stale_cids:
            self.vector_store.delete_chunk_ids(stale_cids)
        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return indexed_count

    def ingest_local_pdf(self, pdf_path: Path, title: Optional[str] = None) -> Dict[str, object]:
        paper_id = sanitize_local_paper_id(pdf_path.stem)
        pages_data = self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper_id)
        inferred_title = infer_pdf_title(pdf_path, pages_data, explicit_title=title)

        paper = PaperMetadata(
            paper_id=paper_id,
            title=inferred_title,
            authors=["Local Upload"],
            local_pdf_path=str(pdf_path),
            categories=["local-pdf"],
        )
        chunks = self.chunker.chunk_paper(paper=paper, pages_data=pages_data)
        old_cids = [cid for cid, c in self.vector_store.chunks_by_id.items() if c.paper_id == paper_id]
        indexed_count = self.vector_store.index_chunks(chunks)
        new_cid_set = {c.chunk_id for c in chunks}
        stale_cids = [cid for cid in old_cids if cid not in new_cid_set]
        if stale_cids:
            self.vector_store.delete_chunk_ids(stale_cids)
        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return {"paper_id": paper_id, "title": inferred_title, "chunks_indexed": indexed_count}

    def delete_paper(self, paper_id: str) -> int:
        removed_chunks = self.vector_store.delete_paper_chunks(paper_id)
        self.citation_graph.remove_paper(paper_id)
        cleanup_paper_disk_files(paper_id)
        return removed_chunks
