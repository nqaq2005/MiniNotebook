import hashlib
import logging
import re
import shutil
from pathlib import Path
from typing import Collection, Dict, List, Optional

from src.config import settings

logger = logging.getLogger(__name__)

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


def stable_local_paper_id(
    stem: str,
    colliding_stems: Optional[Collection[str]] = None,
    reserved_ids: Optional[Collection[str]] = None,
) -> str:
    """Return a safe paper ID, disambiguating distinct raw stems without colliding with plain IDs."""
    base = sanitize_local_paper_id(stem)
    reserved = set(reserved_ids or ())
    others = [s for s in (colliding_stems or ()) if s != stem and sanitize_local_paper_id(s) == base]
    if others or base in reserved:
        if colliding_stems:
            for s in colliding_stems:
                if s != stem and not any(o != s and sanitize_local_paper_id(o) == sanitize_local_paper_id(s) for o in colliding_stems):
                    reserved.add(sanitize_local_paper_id(s))
        digest = hashlib.sha256(stem.encode("utf-8")).hexdigest()
        cand = f"{base}_{digest[:6]}"
        ext_len = 8
        while cand in reserved and ext_len <= len(digest):
            cand = f"{base}_{digest[:ext_len]}"
            ext_len += 2
        return cand
    return base


def allocate_local_paper_ids(
    pdf_paths: Collection[Path],
    existing_ids: Collection[str] = (),
    source_files_by_paper: Optional[Dict[str, str]] = None,
) -> Dict[Path, str]:
    """Deterministically assign paper IDs to local PDFs, preserving existing `source_file` ownership."""
    assigned: Dict[Path, str] = {}
    used: set[str] = set(existing_ids)
    paths = sorted(Path(p) for p in pdf_paths)

    src_map = source_files_by_paper or {}
    path_by_resolved: Dict[Path, str] = {}
    basenames: Dict[str, List[str]] = {}
    for pid, spath in src_map.items():
        if spath:
            try:
                p_src = Path(spath)
                path_by_resolved[p_src.resolve()] = pid
                if p_src.name:
                    basenames.setdefault(p_src.name, []).append(pid)
            except OSError:
                pass
    unique_by_basename: Dict[str, str] = {
        name: pids[0] for name, pids in basenames.items() if len(pids) == 1
    }

    unmatched: List[Path] = []
    for p in paths:
        try:
            owner_pid = path_by_resolved.get(p.resolve())
        except OSError:
            owner_pid = None
        if owner_pid is None:
            owner_pid = unique_by_basename.get(p.name)
        if owner_pid is not None:
            assigned[p] = owner_pid
            used.add(owner_pid)
        else:
            unmatched.append(p)

    # Backwards compatibility: match exact normalized IDs not claimed by a recorded source_file,
    # allowing at most one file per legacy ID (prefer exact stem match over sanitized variant).
    still_new: List[Path] = []
    claimed_legacy: set[str] = set()
    base_counts: Dict[str, int] = {}
    for p in unmatched:
        b = sanitize_local_paper_id(p.stem)
        base_counts[b] = base_counts.get(b, 0) + 1

    legacy_ordered = sorted(unmatched, key=lambda p: (0 if p.stem == sanitize_local_paper_id(p.stem) else 1, str(p)))
    legacy_matched: set[Path] = set()
    for p in legacy_ordered:
        b = sanitize_local_paper_id(p.stem)
        recorded_owner_src = src_map.get(b)
        if b in existing_ids and not recorded_owner_src and b not in claimed_legacy:
            assigned[p] = b
            used.add(b)
            claimed_legacy.add(b)
            legacy_matched.add(p)
    for p in unmatched:
        if p not in legacy_matched:
            still_new.append(p)

    # Reserve unique plain bases of remaining new files so generated hashes never steal another file's plain ID
    reserved_plain = set(used)
    for p in still_new:
        b = sanitize_local_paper_id(p.stem)
        if b not in used and base_counts.get(b, 0) == 1:
            reserved_plain.add(b)

    for p in still_new:
        b = sanitize_local_paper_id(p.stem)
        if b not in used and base_counts.get(b, 0) == 1:
            cand = b
        else:
            digest = hashlib.sha256(p.stem.encode("utf-8")).hexdigest()
            cand = f"{b}_{digest[:6]}"
            ext_len = 8
            suffix = 1
            while cand in reserved_plain or cand in used:
                if ext_len <= len(digest):
                    cand = f"{b}_{digest[:ext_len]}"
                    ext_len += 2
                else:
                    cand = f"{b}_{digest}_{suffix}"
                    suffix += 1
        assigned[p] = cand
        used.add(cand)
        reserved_plain.add(cand)
    return assigned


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
) -> List[str]:
    """Delete cached raw PDF, parsed Markdown, and multimodal output directory safely within data dirs.

    Returns the list of paths that could not be removed (empty on full success).
    """
    pid = validate_paper_id(paper_id)
    safe_id = pid.replace("/", "_")
    if safe_id in ("", ".", ".."):
        return []
    failed: List[str] = []
    target_raw_dir = raw_pdf_dir or settings.raw_pdf_dir
    target_parsed_dir = parsed_md_dir or settings.parsed_md_dir
    if source_file:
        src_p = Path(source_file)
        if src_p.exists() and src_p.is_file() and _is_within_dir(src_p, target_raw_dir):
            try:
                src_p.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to remove file '%s' for paper '%s': %s", src_p, pid, exc)
                failed.append(str(src_p))
    pdf_file = target_raw_dir / f"{safe_id}.pdf"
    if pdf_file.exists() and _is_within_dir(pdf_file, target_raw_dir):
        try:
            pdf_file.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove file '%s' for paper '%s': %s", pdf_file, pid, exc)
            failed.append(str(pdf_file))
    md_re = re.compile(rf"^{re.escape(safe_id)}(?:_page\d+|_html)?\.md$")
    if target_parsed_dir.is_dir():
        for fpath in target_parsed_dir.iterdir():
            if fpath.is_file() and md_re.match(fpath.name) and _is_within_dir(fpath, target_parsed_dir):
                try:
                    fpath.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Failed to remove file '%s' for paper '%s': %s", fpath, pid, exc)
                    failed.append(str(fpath))
    parsed_subdir = target_parsed_dir / safe_id
    if parsed_subdir.is_dir() and _is_within_dir(parsed_subdir, target_parsed_dir):
        try:
            shutil.rmtree(parsed_subdir)
        except OSError as exc:
            logger.warning("Failed to remove directory '%s' for paper '%s': %s", parsed_subdir, pid, exc)
            failed.append(str(parsed_subdir))
    return failed
