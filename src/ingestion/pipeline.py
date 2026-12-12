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


_ARXIV_LIKE_ID = re.compile(r"^(?:\d{4}\.\d{4,5}|[A-Za-z\-]+(?:\.[A-Za-z]{2})?_\d{7})(?:v\d+)?$")


def sanitize_local_paper_id(stem: str) -> str:
    """Normalize local PDF stems into safe paper IDs (no spaces, brackets, slashes, or arXiv ID collision)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (stem or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        return "local_paper"
    if _ARXIV_LIKE_ID.match(cleaned):
        cleaned = f"local_{cleaned}"
    return cleaned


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


def validate_paper_id(paper_id: str) -> str:
    """Validate paper_id against path traversal or empty/dot segments."""
    pid = (paper_id or "").strip()
    if not pid or pid in (".", "..") or "\\" in pid or "\x00" in pid:
        raise ValueError(f"Invalid paper_id: '{paper_id}'")
    parts = pid.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid paper_id: '{paper_id}'")
    return pid


def _is_within_dir(target: Path, base_dir: Path) -> bool:
    try:
        target.resolve().relative_to(base_dir.resolve())
        return target.resolve() != base_dir.resolve()
    except ValueError:
        return False


def cleanup_paper_disk_files(paper_id: str) -> None:
    """Delete cached raw PDF, parsed Markdown, and multimodal output directory safely within data dirs."""
    pid = validate_paper_id(paper_id)
    safe_id = pid.replace("/", "_")
    if safe_id in ("", ".", ".."):
        return
    pdf_file = settings.raw_pdf_dir / f"{safe_id}.pdf"
    if pdf_file.exists() and _is_within_dir(pdf_file, settings.raw_pdf_dir):
        try:
            pdf_file.unlink(missing_ok=True)
        except Exception:
            pass
    md_re = re.compile(rf"^{re.escape(safe_id)}(?:_page\d+)?\.md$")
    if settings.parsed_md_dir.is_dir():
        for fpath in settings.parsed_md_dir.iterdir():
            if fpath.is_file() and md_re.match(fpath.name) and _is_within_dir(fpath, settings.parsed_md_dir):
                try:
                    fpath.unlink(missing_ok=True)
                except Exception:
                    pass
    parsed_subdir = settings.parsed_md_dir / safe_id
    if parsed_subdir.is_dir() and _is_within_dir(parsed_subdir, settings.parsed_md_dir):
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

    def _replace_paper_chunks(self, paper_id: str, chunks: List) -> int:
        if not chunks:
            raise ValueError(f"No extractable text chunks found for '{paper_id}' (PDF may be empty or scanned without OCR).")
        old_cids = self.vector_store.chunk_ids_for_paper(paper_id)
        indexed_count = self.vector_store.index_chunks(chunks)
        new_cid_set = {c.chunk_id for c in chunks}
        stale_cids = [cid for cid in old_cids if cid not in new_cid_set]
        if stale_cids:
            self.vector_store.delete_chunk_ids(stale_cids)
        return indexed_count

    def ingest_single_paper(self, paper: PaperMetadata, force: bool = False) -> int:
        if not force and self.citation_graph.graph.has_node(paper.paper_id):
            if self.citation_graph.graph.nodes[paper.paper_id].get("ingested", False):
                if self.vector_store.has_paper(paper.paper_id):
                    return 0

        paper = self.fetcher.enrich_citations_openalex(paper)
        pdf_path = self.fetcher.download_pdf(paper)
        pages_data = self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper.paper_id)
        chunks = self.chunker.chunk_paper(paper=paper, pages_data=pages_data)

        indexed_count = self._replace_paper_chunks(paper.paper_id, chunks)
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
        indexed_count = self._replace_paper_chunks(paper_id, chunks)
        self.citation_graph.add_paper(paper)
        self.citation_graph.save()
        return {"paper_id": paper_id, "title": inferred_title, "chunks_indexed": indexed_count}

    def delete_paper(self, paper_id: str) -> int:
        removed_chunks = self.vector_store.delete_paper_chunks(paper_id)
        self.citation_graph.remove_paper(paper_id)
        cleanup_paper_disk_files(paper_id)
        return removed_chunks
