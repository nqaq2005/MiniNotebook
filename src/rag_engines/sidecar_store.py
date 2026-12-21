import json
import logging
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.config import settings
from src.ingestion.chunker import SectionAwareChunker
from src.models.schemas import PaperMetadata, RetrievedPassage, SectionChunk

logger = logging.getLogger(__name__)


def sanitize_id_token(raw: str) -> str:
    """Normalize a paper ID or model tag into a safe identifier token."""
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", raw.strip()) or "doc"


def format_provenance_chunk(chunk: SectionChunk, paper_title: Optional[str] = None) -> str:
    """Format a chunk with `[SOURCE_TAG: ... | chunk_id: ...]` provenance metadata for LightRAG indexing."""
    tag = RetrievedPassage(chunk=chunk).citation_tag
    return f"[SOURCE_TAG: {tag} | Title: {paper_title or chunk.paper_title} | chunk_id: {chunk.chunk_id}]\n{chunk.content}"


def content_list_to_parent_child_items(
    paper: PaperMetadata,
    content_list: List[Dict[str, Any]],
    chunker: Optional[SectionAwareChunker] = None,
    max_chars: Optional[int] = None,
) -> Tuple[List[SectionChunk], List[Dict[str, Any]], Dict[str, str]]:
    """Convert MinerU/ArXiv-HTML `content_list` blocks into Parent-Child `SectionChunk`s and provenance-tagged items."""
    chunks: List[SectionChunk] = []
    tagged_items: List[Dict[str, Any]] = []
    parents_by_id: Dict[str, str] = {}
    heading_stack: List[Tuple[int, str]] = []
    current_path: List[str] = ["Introduction / Overview"]
    pending_path: List[str] = ["Introduction / Overview"]
    current_section = pending_section = "Introduction / Overview"
    safe_pid = sanitize_id_token(paper.paper_id)
    active_chunker = chunker or SectionAwareChunker()
    use_parent_child = (max_chars is None) and (getattr(active_chunker, "chunking_mode", "parent_child") == "parent_child")
    flat_limit = getattr(active_chunker, "max_chars", settings.chunk_max_chars)
    char_limit = max(200, max_chars or (active_chunker.parent_max_chars if use_parent_child else flat_limit))
    child_limit = max(200, getattr(active_chunker, "child_max_chars", 900))
    child_overlap = min(getattr(active_chunker, "overlap_chars", 200), max(0, child_limit // 4))
    counter, parent_counter = 0, 0
    pending_parts: List[str] = []
    pending_pages: List[int] = []

    def _make_chunk(
        cid: str,
        section: str,
        section_path: List[str],
        pages: List[int],
        body: str,
        image_path: Optional[str] = None,
        parent_id: Optional[str] = None,
    ) -> SectionChunk:
        return SectionChunk(
            chunk_id=cid,
            paper_id=paper.paper_id,
            paper_title=paper.title,
            section_title=section,
            section_path=list(section_path),
            parent_id=parent_id,
            page_numbers=pages,
            content=body,
            token_estimate=max(1, len(body) // 4),
            image_path=image_path,
        )

    def _flush_pending() -> None:
        nonlocal counter, parent_counter, pending_parts, pending_pages
        if not pending_parts:
            return
        body = "\n\n".join(pending_parts).strip()
        pages = sorted({p for p in pending_pages if p is not None})
        sec_title = pending_section
        sec_path = list(pending_path)
        pending_parts, pending_pages = [], []
        if not body:
            return

        if use_parent_child and len(body) > child_limit and hasattr(active_chunker, "_split_text_with_overlap"):
            child_texts = active_chunker._split_text_with_overlap(body, limit=child_limit, overlap=child_overlap)
            if len(child_texts) > 1:
                pid = f"{safe_pid}_mm_p{parent_counter}"
                parent_counter += 1
                parents_by_id[pid] = body
                for ct in child_texts:
                    ct = ct.strip()
                    if not ct:
                        continue
                    chunks.append(_make_chunk(f"{safe_pid}_mm_{counter}", sec_title, sec_path, pages, ct, parent_id=pid))
                    counter += 1
                parent_stub = _make_chunk(pid, sec_title, sec_path, pages, body)
                tagged_items.append({
                    "type": "text",
                    "text": format_provenance_chunk(parent_stub, paper.title),
                    "page_idx": max(0, pages[0] - 1) if pages else 0,
                })
                return

        chunk = _make_chunk(f"{safe_pid}_mm_{counter}", sec_title, sec_path, pages, body)
        counter += 1
        chunks.append(chunk)
        tagged_items.append({
            "type": "text",
            "text": format_provenance_chunk(chunk, paper.title),
            "page_idx": max(0, pages[0] - 1) if pages else 0,
        })

    any_known_page = any(
        isinstance(r, dict)
        and (
            (r.get("page_idx") is not None)
            or (r.get("page") is not None)
            or (r.get("page_number") is not None)
        )
        for r in content_list
    )
    if paper.abstract:
        abs_pages = [1] if (any_known_page or not content_list) else []
        abs_c = _make_chunk(f"{safe_pid}_abstract_0", "Abstract", ["Abstract"], abs_pages, paper.abstract.strip())
        chunks.append(abs_c)
        tagged_items.append({"type": "text", "text": format_provenance_chunk(abs_c, paper.title), "page_idx": 0})

    distinct_levels: Set[int] = set()
    for raw in content_list:
        if isinstance(raw, dict) and str(raw.get("type") or "text").lower() == "text" and raw.get("text_level"):
            try:
                distinct_levels.add(max(1, int(raw.get("text_level") or 1)))
            except (TypeError, ValueError):
                pass
    flat_heading_levels = len(distinct_levels) <= 1

    for raw in content_list:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        btype = str(item.get("type") or "text").lower()
        if btype == "discarded":
            continue
        page_num: Optional[int]
        try:
            if "page_idx" in item and item["page_idx"] is None:
                page_num = None
            elif item.get("page_idx") is not None:
                page_num = max(1, int(item["page_idx"]) + 1)
            elif item.get("page") is not None or item.get("page_number") is not None:
                page_num = max(1, int(item.get("page") or item.get("page_number") or 1))
            else:
                page_num = None
        except (TypeError, ValueError):
            page_num = None

        text_val = str(item.get("text") or "").strip()
        if btype == "text" and item.get("text_level") and text_val:
            cand = text_val.lstrip("#* ").rstrip("* ").strip()
            if 1 < len(cand) <= 100:
                _flush_pending()
                try:
                    raw_lvl = max(1, int(item.get("text_level") or 1))
                except (TypeError, ValueError):
                    raw_lvl = 1
                lvl = (
                    SectionAwareChunker._detect_heading_level(f"{'#' * raw_lvl} {cand}", cand)
                    if flat_heading_levels
                    else raw_lvl
                )
                current_path = SectionAwareChunker.update_heading_stack(heading_stack, lvl, cand)
                pending_path = list(current_path)
                current_section = pending_section = " > ".join(current_path)
                continue
        if active_chunker._should_skip_section(current_section, current_path):
            continue
        if paper.abstract and current_path and current_path[-1].strip().lower() == "abstract":
            continue

        if btype not in ("image", "table", "equation"):
            if not text_val:
                if btype == "list":
                    items_raw = item.get("list_items") or []
                    if isinstance(items_raw, list):
                        text_val = "\n".join(f"- {str(it).strip()}" for it in items_raw if str(it).strip())
                    else:
                        text_val = str(items_raw).strip()
                elif btype == "code":
                    cap = item.get("code_caption") or []
                    cap_s = (" ".join(cap) if isinstance(cap, list) else str(cap or "")).strip()
                    cbody = str(item.get("code_body") or "").strip()
                    parts = ([f"Code: {cap_s}"] if cap_s else []) + ([f"```\n{cbody}\n```"] if cbody else [])
                    text_val = "\n".join(parts).strip()
            if not text_val:
                continue
            text_pieces = (
                active_chunker._split_text_with_overlap(text_val, limit=char_limit)
                if len(text_val) > char_limit and hasattr(active_chunker, "_split_text_with_overlap")
                else [text_val]
            )
            for piece in text_pieces:
                piece = piece.strip()
                if not piece:
                    continue
                if pending_parts and (
                    pending_section != current_section
                    or sum(len(p) for p in pending_parts) + len(piece) + 2 * len(pending_parts) > char_limit
                ):
                    _flush_pending()
                pending_section = current_section
                pending_path = list(current_path)
                pending_parts.append(piece)
                if page_num is not None:
                    pending_pages.append(page_num)
            continue

        _flush_pending()
        sec_label, body_parts = current_section, []
        img_path_val: Optional[str] = None
        if btype == "image":
            sec_label = f"{current_section} (Figure)"
            img_path_val = str(item.get("img_path") or item.get("image_path") or "").strip() or None
            caps = item.get("image_caption") or item.get("img_caption") or []
            foots = item.get("image_footnote") or item.get("img_footnote") or []
            cap_s = (" ".join(caps) if isinstance(caps, list) else str(caps or "")).strip()
            foot_s = (" ".join(foots) if isinstance(foots, list) else str(foots or "")).strip()
            if cap_s:
                body_parts.append(f"Figure Caption: {cap_s}")
            if foot_s:
                body_parts.append(f"Figure Note: {foot_s}")
            if text_val:
                body_parts.append(text_val)
            if not body_parts and img_path_val:
                if page_num is not None:
                    body_parts.append(f"Figure on page {page_num} ({Path(img_path_val).name})")
                else:
                    body_parts.append(f"Figure ({Path(img_path_val).name})")
        elif btype == "table":
            sec_label = f"{current_section} (Table)"
            caps, foots = item.get("table_caption") or [], item.get("table_footnote") or []
            cap_s = (" ".join(caps) if isinstance(caps, list) else str(caps or "")).strip()
            foot_s = (" ".join(foots) if isinstance(foots, list) else str(foots or "")).strip()
            tbody = str(item.get("table_body") or text_val or "").strip()
            if cap_s:
                body_parts.append(f"Table Caption: {cap_s}")
            if tbody:
                body_parts.append(tbody)
            if foot_s:
                body_parts.append(f"Table Note: {foot_s}")
        else:
            sec_label = f"{current_section} (Equation)"
            eq = str(item.get("latex") or text_val or "").strip()
            if eq:
                body_parts.append(eq)

        body = "\n".join(p for p in body_parts if p).strip()
        if not body:
            continue
        mm_pages = [page_num] if page_num is not None else []
        chunk = _make_chunk(f"{safe_pid}_mm_{counter}", sec_label, current_path, mm_pages, body, image_path=img_path_val)
        counter += 1
        chunks.append(chunk)
        header = f"[SOURCE_TAG: {RetrievedPassage(chunk=chunk).citation_tag} | Title: {paper.title} | chunk_id: {chunk.chunk_id}]"
        if btype == "image":
            ex = item.get("image_caption") or item.get("img_caption") or []
            item["image_caption"] = [header] + [c for c in (list(ex) if isinstance(ex, list) else [str(ex)]) if c]
        elif btype == "table":
            ex = item.get("table_caption") or []
            item["table_caption"] = [header] + [c for c in (list(ex) if isinstance(ex, list) else [str(ex)]) if c]
        else:
            item["text"] = f"{header}\n{body}"
            if not getattr(settings, "rag_anything_enable_equation", False):
                item["type"] = "text"
        tagged_items.append(item)

    _flush_pending()
    return chunks, tagged_items, parents_by_id


def content_list_to_chunks_and_tagged_items(
    paper: PaperMetadata,
    content_list: List[Dict[str, Any]],
    chunker: Optional[SectionAwareChunker] = None,
    max_chars: Optional[int] = None,
) -> Tuple[List[SectionChunk], List[Dict[str, Any]]]:
    """Compatibility wrapper returning `(chunks, tagged_items)` without `parents_by_id`."""
    chunks, tagged_items, _ = content_list_to_parent_child_items(
        paper=paper, content_list=content_list, chunker=chunker, max_chars=max_chars
    )
    return chunks, tagged_items


class ChunkSidecarStore:
    """Thread-safe atomic JSON sidecar storing `SectionChunk`, Parent-Child windows, and LightRAG doc IDs."""

    def __init__(self, sidecar_path: Path, lock: Optional[threading.RLock] = None) -> None:
        self.sidecar_path = Path(sidecar_path)
        self._lock = lock or threading.RLock()
        self.chunks_by_id: Dict[str, SectionChunk] = {}
        self.parents_by_id: Dict[str, str] = {}
        self.doc_ids_by_paper: Dict[str, List[str]] = {}
        self.pending_deletions: List[str] = []
        self.source_files_by_paper: Dict[str, str] = {}

    def _write_snapshot(
        self,
        chunks_by_id: Dict[str, SectionChunk],
        parents_by_id: Dict[str, str],
        doc_ids_by_paper: Dict[str, List[str]],
        pending_deletions: List[str],
        source_files_by_paper: Dict[str, str],
    ) -> None:
        self.sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks_by_id": {cid: c.model_dump() for cid, c in chunks_by_id.items()},
            "parents_by_id": parents_by_id,
            "doc_ids_by_paper": doc_ids_by_paper,
            "pending_deletions": pending_deletions,
            "source_files_by_paper": source_files_by_paper,
        }
        tmp = self.sidecar_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.sidecar_path)

    def load(self) -> None:
        with self._lock:
            if not self.sidecar_path.exists():
                self.chunks_by_id = {}
                self.parents_by_id = {}
                self.doc_ids_by_paper = {}
                self.pending_deletions = []
                self.source_files_by_paper = {}
                return
            try:
                raw = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("Sidecar JSON root must be an object.")
                raw_chunks = raw.get("chunks_by_id")
                raw_parents = raw.get("parents_by_id")
                raw_doc_ids = raw.get("doc_ids_by_paper")
                raw_pending = raw.get("pending_deletions")
                raw_sources = raw.get("source_files_by_paper")

                if raw_chunks is not None and not isinstance(raw_chunks, dict):
                    raise ValueError("Sidecar 'chunks_by_id' must be a dict.")
                if raw_parents is not None and not isinstance(raw_parents, dict):
                    raise ValueError("Sidecar 'parents_by_id' must be a dict.")
                if raw_doc_ids is not None and not isinstance(raw_doc_ids, dict):
                    raise ValueError("Sidecar 'doc_ids_by_paper' must be a dict.")
                if raw_pending is not None and not isinstance(raw_pending, list):
                    raise ValueError("Sidecar 'pending_deletions' must be a list.")
                if raw_sources is not None and not isinstance(raw_sources, dict):
                    raise ValueError("Sidecar 'source_files_by_paper' must be a dict.")

                loaded_chunks: Dict[str, SectionChunk] = {}
                for payload in (raw_chunks or {}).values():
                    if isinstance(payload, dict):
                        chunk = SectionChunk(**payload)
                        loaded_chunks[chunk.chunk_id] = chunk
                loaded_parents: Dict[str, str] = {
                    str(pid): str(txt)
                    for pid, txt in (raw_parents or {}).items()
                    if isinstance(txt, str) and txt.strip()
                }
                loaded_doc_ids: Dict[str, List[str]] = {
                    str(pid): [str(x) for x in ids]
                    for pid, ids in (raw_doc_ids or {}).items()
                    if isinstance(ids, list)
                }
                for cid, chunk in loaded_chunks.items():
                    bucket = loaded_doc_ids.setdefault(chunk.paper_id, [])
                    if cid not in bucket:
                        bucket.append(cid)
                loaded_pending = list(dict.fromkeys(str(x) for x in (raw_pending or []) if isinstance(x, str) and x.strip()))
                loaded_sources = {
                    str(pid): str(path)
                    for pid, path in (raw_sources or {}).items()
                    if isinstance(path, str) and path.strip()
                }

                # Atomically swap all validated maps together
                self.chunks_by_id = loaded_chunks
                self.parents_by_id = loaded_parents
                self.doc_ids_by_paper = loaded_doc_ids
                self.pending_deletions = loaded_pending
                self.source_files_by_paper = loaded_sources
            except Exception as exc:
                logger.warning("Failed to load LightRAG chunk sidecar '%s': %s", self.sidecar_path, exc)

    def save(self) -> None:
        with self._lock:
            self._write_snapshot(
                self.chunks_by_id,
                self.parents_by_id,
                self.doc_ids_by_paper,
                self.pending_deletions,
                self.source_files_by_paper,
            )

    def snapshot(self) -> Tuple[Dict[str, SectionChunk], Dict[str, str]]:
        with self._lock:
            return dict(self.chunks_by_id), dict(self.parents_by_id)

    def export_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "chunks_by_id": dict(self.chunks_by_id),
                "parents_by_id": dict(self.parents_by_id),
                "doc_ids_by_paper": {k: list(v) for k, v in self.doc_ids_by_paper.items()},
                "pending_deletions": list(self.pending_deletions),
                "source_files_by_paper": dict(self.source_files_by_paper),
            }

    def restore_snapshot(self, snap: Dict[str, Any]) -> None:
        with self._lock:
            chunks = dict(snap["chunks_by_id"])
            parents = dict(snap["parents_by_id"])
            doc_ids = {k: list(v) for k, v in snap["doc_ids_by_paper"].items()}
            pending = list(snap["pending_deletions"])
            sources = dict(snap["source_files_by_paper"])
            self._write_snapshot(chunks, parents, doc_ids, pending, sources)
            self.chunks_by_id = chunks
            self.parents_by_id = parents
            self.doc_ids_by_paper = doc_ids
            self.pending_deletions = pending
            self.source_files_by_paper = sources

    def register_paper_chunks(
        self,
        paper_id: str,
        chunks: List[SectionChunk],
        doc_ids: List[str],
        parents_by_id: Optional[Dict[str, str]] = None,
        source_file: Optional[str] = None,
        drop_old_cids: Optional[List[str]] = None,
        extra_pending_deletions: Optional[List[str]] = None,
    ) -> int:
        with self._lock:
            next_chunks = dict(self.chunks_by_id)
            next_parents = dict(self.parents_by_id)
            next_doc_ids = {k: list(v) for k, v in self.doc_ids_by_paper.items()}
            next_pending = list(self.pending_deletions)
            next_sources = dict(self.source_files_by_paper)

            sidecar_keep_ids = set(doc_ids) | set((parents_by_id or {}).keys()) | {c.chunk_id for c in chunks}
            backend_keep_ids = set(doc_ids) if doc_ids else {c.chunk_id for c in chunks}
            if drop_old_cids:
                stale_cids = [cid for cid in drop_old_cids if cid not in sidecar_keep_ids]
                stale_pids: Set[str] = {
                    pid
                    for cid in stale_cids
                    if cid in next_chunks
                    for pid in (next_chunks[cid].parent_id,)
                    if pid is not None
                }
                for cid in stale_cids:
                    next_chunks.pop(cid, None)
                for pid in stale_pids:
                    if pid not in sidecar_keep_ids:
                        next_parents.pop(pid, None)

            for c in chunks:
                next_chunks[c.chunk_id] = c
            if parents_by_id:
                next_parents.update(parents_by_id)
            next_doc_ids[paper_id] = list(dict.fromkeys(doc_ids)) if doc_ids else list(dict.fromkeys(c.chunk_id for c in chunks))
            if extra_pending_deletions:
                next_pending = list(dict.fromkeys(next_pending + [d for d in extra_pending_deletions if d not in backend_keep_ids]))
            if source_file:
                next_sources[paper_id] = source_file

            # Persist candidate snapshot BEFORE publishing to in-memory readers
            self._write_snapshot(next_chunks, next_parents, next_doc_ids, next_pending, next_sources)
            self.chunks_by_id = next_chunks
            self.parents_by_id = next_parents
            self.doc_ids_by_paper = next_doc_ids
            self.pending_deletions = next_pending
            self.source_files_by_paper = next_sources
        return len(chunks)

    def get_paper_ids_for_replace(self, paper_id: str) -> Tuple[List[str], List[str]]:
        with self._lock:
            old_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            old_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            return old_cids, old_doc_ids

    def get_source_file(self, paper_id: str) -> Optional[str]:
        with self._lock:
            return self.source_files_by_paper.get(paper_id)

    def set_pending_deletions(self, pending: List[str]) -> None:
        with self._lock:
            next_pending = list(dict.fromkeys(str(x) for x in pending if x))
            if next_pending == self.pending_deletions:
                return
            self._write_snapshot(
                self.chunks_by_id,
                self.parents_by_id,
                self.doc_ids_by_paper,
                next_pending,
                self.source_files_by_paper,
            )
            self.pending_deletions = next_pending

    def add_pending_deletions(self, doc_ids: Sequence[str]) -> None:
        extra = [str(x) for x in doc_ids if x]
        if not extra:
            return
        with self._lock:
            self.set_pending_deletions(list(self.pending_deletions) + extra)

    def collect_stale_doc_ids(self, old_cids: List[str], old_doc_ids: List[str], keep_ids: Set[str]) -> List[str]:
        candidates = old_doc_ids if old_doc_ids else old_cids
        return [did for did in dict.fromkeys(candidates) if did not in keep_ids]

    def drop_stale_entries(self, old_cids: List[str], keep_ids: Set[str]) -> None:
        with self._lock:
            stale_cids = [cid for cid in old_cids if cid not in keep_ids]
            stale_pids: Set[str] = {
                pid
                for cid in stale_cids
                if cid in self.chunks_by_id
                for pid in (self.chunks_by_id[cid].parent_id,)
                if pid is not None
            }
            for cid in stale_cids:
                self.chunks_by_id.pop(cid, None)
            for pid in stale_pids:
                if pid not in keep_ids:
                    self.parents_by_id.pop(pid, None)

    def get_paper_deletion_ids(self, paper_id: str) -> Tuple[List[str], int]:
        with self._lock:
            target_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            stored_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            all_doc_ids = list(dict.fromkeys(stored_doc_ids)) if stored_doc_ids else list(dict.fromkeys(target_cids))
            return all_doc_ids, len(target_cids)

    def pop_paper(self, paper_id: str) -> Tuple[List[str], int]:
        with self._lock:
            target_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            stored_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            all_doc_ids = list(dict.fromkeys(stored_doc_ids)) if stored_doc_ids else list(dict.fromkeys(target_cids))
            stale_pids: Set[str] = {
                pid
                for cid in target_cids
                for pid in (self.chunks_by_id[cid].parent_id,)
                if pid is not None
            }
            next_chunks = dict(self.chunks_by_id)
            next_parents = dict(self.parents_by_id)
            next_doc_ids = {k: list(v) for k, v in self.doc_ids_by_paper.items()}
            next_sources = dict(self.source_files_by_paper)

            next_doc_ids.pop(paper_id, None)
            next_sources.pop(paper_id, None)
            for cid in target_cids:
                next_chunks.pop(cid, None)
            for pid in stale_pids:
                next_parents.pop(pid, None)
            if target_cids or stored_doc_ids or paper_id in self.source_files_by_paper:
                self._write_snapshot(next_chunks, next_parents, next_doc_ids, self.pending_deletions, next_sources)
            self.chunks_by_id = next_chunks
            self.parents_by_id = next_parents
            self.doc_ids_by_paper = next_doc_ids
            self.source_files_by_paper = next_sources
            return all_doc_ids, len(target_cids)


def collect_html_image_dirs(
    html_out_dir: Path,
    *,
    blocks: Optional[List[Dict[str, Any]]] = None,
    chunks: Optional[Iterable[SectionChunk]] = None,
    paper_id: Optional[str] = None,
) -> Set[Path]:
    """Return resolved `images_*` directories under `html_out_dir` referenced by blocks or chunks."""
    dirs: Set[Path] = set()
    try:
        out_root = html_out_dir.resolve()
    except OSError:
        out_root = html_out_dir
    for raw_path in (
        *(str(b.get("img_path") or "") for b in (blocks or ())),
        *(
            str(c.image_path or "")
            for c in (chunks or ())
            if c.image_path and (paper_id is None or c.paper_id == paper_id)
        ),
    ):
        if not raw_path:
            continue
        try:
            parent = Path(raw_path).resolve().parent
        except OSError:
            continue
        if parent.name.startswith("images_") and parent.parent == out_root:
            dirs.add(parent)
    return dirs


def cleanup_html_image_dirs(candidate_dirs: Set[Path], keep_dirs: Set[Path]) -> None:
    """Remove only explicit `candidate_dirs` that are not present in `keep_dirs`."""
    for img_dir in candidate_dirs:
        if img_dir not in keep_dirs and img_dir.is_dir():
            shutil.rmtree(img_dir, ignore_errors=True)
