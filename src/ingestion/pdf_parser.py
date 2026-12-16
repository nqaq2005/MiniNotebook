from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import settings


class AcademicPDFParser:
    """Parses multi-column scientific PDFs into structured Markdown preserving headings and tables."""

    def __init__(self, output_dir: Optional[Path] = None):
        self._explicit_output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def output_dir(self) -> Path:
        p = self._explicit_output_dir or settings.parsed_md_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def parse_pdf_to_pages(self, pdf_path: Path, paper_id: str) -> List[Dict]:
        """
        Convert a PDF into page-by-page structured Markdown chunks using PyMuPDF4LLM.
        Returns a list of dicts: [{'page': int, 'text': str}, ...]
        """
        import importlib.util
        import inspect
        import logging
        import sys

        import pymupdf4llm

        log = logging.getLogger(__name__)
        ocr_available = importlib.util.find_spec("rapidocr_onnxruntime") is not None
        kwargs: Dict[str, Any] = {"page_chunks": True}
        # Avoid noisy RapidOCR warnings on Python 3.13+ when rapidocr-onnxruntime is not installed
        if not ocr_available:
            sig = inspect.signature(pymupdf4llm.to_markdown)
            if "use_ocr" in sig.parameters:
                kwargs["use_ocr"] = False

        pages_data: List[Dict[str, Any]] = []
        full_md_parts: List[str] = []
        try:
            page_chunks = pymupdf4llm.to_markdown(str(pdf_path), **kwargs)
            if isinstance(page_chunks, str):
                import pymupdf

                with pymupdf.open(str(pdf_path)) as doc:
                    n_pages = len(doc)
                    if n_pages <= 1:
                        text = page_chunks.strip()
                        pages_data.append({"page": 1, "text": text})
                        full_md_parts.append(f"<!-- PAGE 1 -->\n{text}")
                    else:
                        for idx in range(n_pages):
                            page_num = idx + 1
                            text = ""
                            if "pages" in inspect.signature(pymupdf4llm.to_markdown).parameters:
                                res_p = pymupdf4llm.to_markdown(str(pdf_path), pages=[idx], **{k: v for k, v in kwargs.items() if k != "page_chunks"})
                                if isinstance(res_p, str):
                                    text = res_p.strip()
                            if not text:
                                text = str(doc[idx].get_text("text") or "").strip()
                            pages_data.append({"page": page_num, "text": text})
                            full_md_parts.append(f"<!-- PAGE {page_num} -->\n{text}")
            else:
                for idx, page in enumerate(page_chunks):
                    if isinstance(page, dict):
                        meta = page.get("metadata") or {}
                        page_num = int(meta.get("page", idx + 1)) if isinstance(meta, dict) else idx + 1
                        text = str(page.get("text") or "").strip()
                    else:
                        page_num = idx + 1
                        text = str(page or "").strip()
                    pages_data.append({"page": page_num, "text": text})
                    full_md_parts.append(f"<!-- PAGE {page_num} -->\n{text}")
        except Exception as exc:
            pages_data.clear()
            full_md_parts.clear()
            logging.getLogger(__name__).warning(
                "pymupdf4llm failed for '%s' (%s); falling back to plain PyMuPDF text extraction.",
                pdf_path.name,
                exc,
            )
            import pymupdf

            with pymupdf.open(str(pdf_path)) as doc:
                for idx in range(len(doc)):
                    page = doc[idx]
                    page_num = idx + 1
                    text = str(page.get_text("text") or "").strip()
                    pages_data.append({"page": page_num, "text": text})
                    full_md_parts.append(f"<!-- PAGE {page_num} -->\n{text}")

        if not ocr_available and not any(str(p.get("text") or "").strip() for p in pages_data):
            py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
            log.warning(
                "PDF '%s' yielded no extractable text and 'rapidocr-onnxruntime' is not installed "
                "(pre-built wheels are unavailable on Python %s if >=3.13). "
                "For scanned/image-only PDFs, use Python 3.11-3.12 with rapidocr-onnxruntime, ArXiv HTML ingestion, or MinerU.",
                pdf_path.name,
                py_ver,
            )

        safe_id = paper_id.replace("/", "_")
        md_output_path = self.output_dir / f"{safe_id}.md"
        md_output_path.parent.mkdir(parents=True, exist_ok=True)
        md_output_path.write_text("\n\n".join(full_md_parts), encoding="utf-8")
        return pages_data
