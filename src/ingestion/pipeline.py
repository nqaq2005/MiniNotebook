import hashlib
import re
import shutil
from pathlib import Path
from typing import Collection, Dict, List, Optional

from src.config import settings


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


def stable_local_paper_id(stem: str, colliding_stems: Optional[Collection[str]] = None) -> str:
    """Return a safe paper ID, disambiguating distinct raw stems (e.g. `a+b` vs `a_b`) deterministically."""
    base = sanitize_local_paper_id(stem)
    if colliding_stems:
        others = [s for s in colliding_stems if s != stem and sanitize_local_paper_id(s) == base]
        if others:
            digest = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:6]
            return f"{base}_{digest}"
    return base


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


def cleanup_paper_disk_files(
    paper_id: str,
    raw_pdf_dir: Optional[Path] = None,
    parsed_md_dir: Optional[Path] = None,
    source_file: Optional[str] = None,
) -> None:
    """Delete cached raw PDF, parsed Markdown, and multimodal output directory safely within data dirs."""
    pid = validate_paper_id(paper_id)
    safe_id = pid.replace("/", "_")
    if safe_id in ("", ".", ".."):
        return
    target_raw_dir = raw_pdf_dir or settings.raw_pdf_dir
    target_parsed_dir = parsed_md_dir or settings.parsed_md_dir
    if source_file:
        src_p = Path(source_file)
        if src_p.exists() and src_p.is_file() and _is_within_dir(src_p, target_raw_dir):
            try:
                src_p.unlink(missing_ok=True)
            except Exception:
                pass
    pdf_file = target_raw_dir / f"{safe_id}.pdf"
    if pdf_file.exists() and _is_within_dir(pdf_file, target_raw_dir):
        try:
            pdf_file.unlink(missing_ok=True)
        except Exception:
            pass
    md_re = re.compile(rf"^{re.escape(safe_id)}(?:_page\d+|_html)?\.md$")
    if target_parsed_dir.is_dir():
        for fpath in target_parsed_dir.iterdir():
            if fpath.is_file() and md_re.match(fpath.name) and _is_within_dir(fpath, target_parsed_dir):
                try:
                    fpath.unlink(missing_ok=True)
                except Exception:
                    pass
    parsed_subdir = target_parsed_dir / safe_id
    if parsed_subdir.is_dir() and _is_within_dir(parsed_subdir, target_parsed_dir):
        shutil.rmtree(parsed_subdir, ignore_errors=True)
