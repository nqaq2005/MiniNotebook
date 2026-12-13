import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
    char_limit = max(200, max_chars or (active_chunker.parent_max_chars if use_parent_child else settings.chunk_max_chars))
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
        pages = sorted(set(pending_pages)) or [1]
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
                    "page_idx": max(0, pages[0] - 1),
                })
                return

        chunk = _make_chunk(f"{safe_pid}_mm_{counter}", sec_title, sec_path, pages, body)
        counter += 1
        chunks.append(chunk)
        tagged_items.append({
            "type": "text",
            "text": format_provenance_chunk(chunk, paper.title),
            "page_idx": max(0, pages[0] - 1),
        })

    if paper.abstract:
        abs_c = _make_chunk(f"{safe_pid}_abstract_0", "Abstract", ["Abstract"], [1], paper.abstract.strip())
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
        try:
            page_num = (
                max(1, int(item["page_idx"]) + 1)
                if item.get("page_idx") is not None
                else max(1, int(item.get("page") or item.get("page_number") or 1))
            )
        except (TypeError, ValueError):
            page_num = 1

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
                body_parts.append(f"Figure on page {page_num} ({Path(img_path_val).name})")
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
        chunk = _make_chunk(f"{safe_pid}_mm_{counter}", sec_label, current_path, [page_num], body, image_path=img_path_val)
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

    def load(self) -> None:
        with self._lock:
            if not self.sidecar_path.exists():
                self.chunks_by_id = {}
                self.parents_by_id = {}
                self.doc_ids_by_paper = {}
                return
            try:
                raw = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
                loaded_chunks: Dict[str, SectionChunk] = {}
                for payload in (raw.get("chunks_by_id") or {}).values():
                    if isinstance(payload, dict):
                        chunk = SectionChunk(**payload)
                        loaded_chunks[chunk.chunk_id] = chunk
                self.chunks_by_id = loaded_chunks
                self.parents_by_id = {
                    str(pid): str(txt)
                    for pid, txt in (raw.get("parents_by_id") or {}).items()
                    if isinstance(txt, str) and txt.strip()
                }
                doc_ids: Dict[str, List[str]] = {
                    str(pid): [str(x) for x in ids]
                    for pid, ids in (raw.get("doc_ids_by_paper") or {}).items()
                    if isinstance(ids, list)
                }
                for cid, chunk in self.chunks_by_id.items():
                    bucket = doc_ids.setdefault(chunk.paper_id, [])
                    if cid not in bucket:
                        bucket.append(cid)
                self.doc_ids_by_paper = doc_ids
            except Exception as exc:
                logger.warning("Failed to load LightRAG chunk sidecar '%s': %s", self.sidecar_path, exc)

    def save(self) -> None:
        with self._lock:
            self.sidecar_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "chunks_by_id": {cid: c.model_dump() for cid, c in self.chunks_by_id.items()},
                "parents_by_id": self.parents_by_id,
                "doc_ids_by_paper": self.doc_ids_by_paper,
            }
            tmp = self.sidecar_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.sidecar_path)

    def snapshot(self) -> Tuple[Dict[str, SectionChunk], Dict[str, str]]:
        with self._lock:
            return dict(self.chunks_by_id), dict(self.parents_by_id)

    def register_paper_chunks(
        self,
        paper_id: str,
        chunks: List[SectionChunk],
        doc_ids: List[str],
        parents_by_id: Optional[Dict[str, str]] = None,
    ) -> int:
        with self._lock:
            for c in chunks:
                self.chunks_by_id[c.chunk_id] = c
            if parents_by_id:
                self.parents_by_id.update(parents_by_id)
            self.doc_ids_by_paper[paper_id] = list(dict.fromkeys(doc_ids + [c.chunk_id for c in chunks]))
            self.save()
        return len(chunks)

    def get_paper_ids_for_replace(self, paper_id: str) -> Tuple[List[str], List[str]]:
        with self._lock:
            old_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            old_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            return old_cids, old_doc_ids

    def collect_stale_doc_ids(self, old_cids: List[str], old_doc_ids: List[str], keep_ids: Set[str]) -> List[str]:
        stale_cids = [cid for cid in old_cids if cid not in keep_ids]
        return [did for did in dict.fromkeys(old_doc_ids + stale_cids) if did not in keep_ids]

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

    def pop_paper(self, paper_id: str) -> Tuple[List[str], int]:
        with self._lock:
            target_cids = [cid for cid, c in self.chunks_by_id.items() if c.paper_id == paper_id]
            stored_doc_ids = list(self.doc_ids_by_paper.get(paper_id, []))
            all_doc_ids = list(dict.fromkeys(stored_doc_ids + target_cids))
            stale_pids: Set[str] = {
                pid
                for cid in target_cids
                for pid in (self.chunks_by_id[cid].parent_id,)
                if pid is not None
            }
            self.doc_ids_by_paper.pop(paper_id, None)
            for cid in target_cids:
                self.chunks_by_id.pop(cid, None)
            for pid in stale_pids:
                self.parents_by_id.pop(pid, None)
            if target_cids or stored_doc_ids:
                self.save()
            return all_doc_ids, len(target_cids)
