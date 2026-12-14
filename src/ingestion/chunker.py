import re
from typing import Dict, List, Optional, Tuple

from src.config import settings
from src.models.schemas import PaperMetadata, SectionChunk


class SectionAwareChunker:
    """
    Splits parsed academic Markdown into logical section chunks with hierarchical
    section breadcrumbs (`Section > Subsection`) and optional Parent-Child
    (Small-to-Big) chunking while stripping noisy Bibliography/References sections.
    """

    HEADING_PATTERN = re.compile(
        r"^(#{1,6}\s+.+|\*\*(?:\d+(?:\.\d+)*\s+)?[A-Z][A-Za-z0-9\s\-:,]{2,60}\*\*)$",
        re.MULTILINE,
    )
    _NUMBERED_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+")
    _APPENDIX_SUB_RE = re.compile(r"^[A-Z](?:\.\d+)+[.)]?\s+")
    _APPENDIX_TOP_RE = re.compile(r"^(?:appendix(?:\s+[A-Z0-9]+)?|[A-Z][.)]\s+[A-Z])", re.IGNORECASE)
    TOP_LEVEL_HEADINGS = {
        "abstract", "introduction", "overview", "background", "related work",
        "preliminaries", "method", "methods", "methodology", "approach",
        "experiments", "experimental setup", "evaluation", "results",
        "discussion", "analysis", "ablation", "ablation study", "limitations",
        "broader impact", "conclusion", "conclusions", "future work",
        "references", "bibliography", "acknowledgments", "acknowledgements",
        "supplementary material", "appendix", "appendices",
    }
    SKIP_SECTIONS = {"references", "bibliography", "acknowledgments", "acknowledgements"}

    def __init__(
        self,
        max_chars: Optional[int] = None,
        overlap_chars: Optional[int] = None,
        skip_references: bool = True,
        chunking_mode: Optional[str] = None,
        parent_max_chars: Optional[int] = None,
        child_max_chars: Optional[int] = None,
    ):
        self.max_chars = settings.chunk_max_chars if max_chars is None else max_chars
        self.overlap_chars = settings.chunk_overlap_chars if overlap_chars is None else overlap_chars
        self.skip_references = skip_references
        self.chunking_mode = (chunking_mode or getattr(settings, "chunking_mode", "parent_child")).strip().lower()
        # If caller explicitly passed a custom max_chars without parent/child overrides, respect it in flat mode
        if max_chars is not None and chunking_mode is None and parent_max_chars is None and child_max_chars is None:
            self.chunking_mode = "flat"
        self.parent_max_chars = (
            getattr(settings, "chunk_parent_max_chars", 3000) if parent_max_chars is None else parent_max_chars
        )
        self.child_max_chars = (
            getattr(settings, "chunk_child_max_chars", 900) if child_max_chars is None else child_max_chars
        )
        if self.max_chars <= 0:
            raise ValueError(f"max_chars must be positive (got {self.max_chars}).")
        if self.parent_max_chars <= 0 or self.child_max_chars <= 0:
            raise ValueError("parent_max_chars and child_max_chars must be positive.")

    @staticmethod
    def _clean_heading(raw_heading: str) -> str:
        cleaned = raw_heading.strip().lstrip("#").strip()
        cleaned = cleaned.strip("*").strip()
        cleaned = re.sub(r"\*\*+", "", cleaned)
        return " ".join(cleaned.split()).strip()

    @classmethod
    def _detect_heading_level(cls, raw_heading: str, clean_title: str, min_hash_level: int = 1) -> int:
        m = cls._NUMBERED_PREFIX_RE.match(clean_title)
        if m:
            depth = m.group(1).count(".") + 1
            return max(1, min(depth, 4))
        if cls._APPENDIX_SUB_RE.match(clean_title):
            prefix = clean_title.split(None, 1)[0].rstrip(".)")
            return max(2, min(prefix.count(".") + 1, 4))
        norm = clean_title.lower().rstrip(":").strip()
        if norm in cls.TOP_LEVEL_HEADINGS or cls._APPENDIX_TOP_RE.match(clean_title):
            return 1
        stripped = raw_heading.strip()
        if stripped.startswith("#"):
            hashes = len(stripped) - len(stripped.lstrip("#"))
            rel = hashes - max(1, min_hash_level) + 1
            return max(1, min(rel, 4))
        return 1

    @staticmethod
    def update_heading_stack(stack: List[Tuple[int, str]], level: int, title: str) -> List[str]:
        """Update a mutable (level, title) heading stack and return the current breadcrumb path."""
        lvl = max(1, int(level))
        clean = " ".join(title.split()).strip()
        if not clean:
            return [t for _, t in stack]
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        stack.append((lvl, clean))
        return [t for _, t in stack]

    def _should_skip_section(self, section_title: str, section_path: Optional[List[str]] = None) -> bool:
        if not self.skip_references:
            return False
        candidates = list(section_path) if section_path else [section_title]
        for cand in candidates:
            normalized = re.sub(r"^\d+(?:\.\d+)*\s*", "", cand.lower()).strip().rstrip(":")
            if normalized in self.SKIP_SECTIONS or any(
                normalized.startswith(s) for s in self.SKIP_SECTIONS
            ):
                return True
        return False

    def chunk_paper(
        self,
        paper: PaperMetadata,
        pages_data: List[Dict],
    ) -> List[SectionChunk]:
        """Chunk a paper into section-aware segments with page tracking (returns chunks only)."""
        chunks, _ = self.chunk_paper_with_parents(paper=paper, pages_data=pages_data)
        return chunks

    def chunk_paper_with_parents(
        self,
        paper: PaperMetadata,
        pages_data: List[Dict],
    ) -> Tuple[List[SectionChunk], Dict[str, str]]:
        """
        Chunk a paper into hierarchical section-aware segments with exact per-chunk page numbers.
        In `parent_child` mode, long sections are split into parent windows (`parent_max_chars`)
        and child retrieval chunks (`child_max_chars`), returning `(chunks, parents_by_id)`.
        """
        chunks: List[SectionChunk] = []
        parents_by_id: Dict[str, str] = {}

        if paper.abstract:
            chunks.append(
                SectionChunk(
                    chunk_id=f"{paper.paper_id}_abstract_0",
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    section_title="Abstract",
                    section_path=["Abstract"],
                    page_numbers=[1],
                    content=paper.abstract,
                    token_estimate=len(paper.abstract) // 4,
                )
            )

        sections = self._extract_sections_from_pages(pages_data)
        use_parent_child = self.chunking_mode == "parent_child"

        for sec_idx, sec in enumerate(sections):
            sec_title = sec["section_title"]
            sec_path = list(sec.get("section_path") or [sec_title])
            if self._should_skip_section(sec_title, sec_path):
                continue
            if paper.abstract and sec_path[-1].strip().lower() == "abstract":
                continue

            page_segs = sec.get("page_segments") or [(p, sec["content"]) for p in sorted(sec["pages"])[:1]]
            if not use_parent_child:
                sub_items = self._split_page_segments_with_overlap(page_segs, limit=self.max_chars, overlap=self.overlap_chars)
                for sub_idx, (text, chunk_pages) in enumerate(sub_items):
                    if not text.strip():
                        continue
                    chunks.append(
                        SectionChunk(
                            chunk_id=f"{paper.paper_id}_sec{sec_idx}_{sub_idx}",
                            paper_id=paper.paper_id,
                            paper_title=paper.title,
                            section_title=sec_title,
                            section_path=sec_path,
                            page_numbers=chunk_pages or sorted(list(sec["pages"])),
                            content=text.strip(),
                            token_estimate=len(text) // 4,
                        )
                    )
                continue

            # Parent-Child mode: group into broad parent windows, then slice into crisp child chunks
            parent_items = self._split_page_segments_with_overlap(
                page_segs,
                limit=self.parent_max_chars,
                overlap=min(self.overlap_chars, 200),
                include_seg_map=True,
            )
            sub_idx = 0
            for p_idx, (parent_text, parent_pages, parent_page_segs) in enumerate(parent_items):
                parent_text = parent_text.strip()
                if not parent_text:
                    continue
                if len(parent_text) <= self.child_max_chars:
                    chunks.append(
                        SectionChunk(
                            chunk_id=f"{paper.paper_id}_sec{sec_idx}_{sub_idx}",
                            paper_id=paper.paper_id,
                            paper_title=paper.title,
                            section_title=sec_title,
                            section_path=sec_path,
                            page_numbers=parent_pages or sorted(list(sec["pages"])),
                            content=parent_text,
                            token_estimate=len(parent_text) // 4,
                        )
                    )
                    sub_idx += 1
                    continue

                parent_id = f"{paper.paper_id}_sec{sec_idx}_p{p_idx}"
                child_overlap = min(self.overlap_chars, max(0, self.child_max_chars // 4))
                child_items = self._split_page_segments_with_overlap(
                    parent_page_segs,
                    limit=self.child_max_chars,
                    overlap=child_overlap,
                )
                if len(child_items) <= 1:
                    chunks.append(
                        SectionChunk(
                            chunk_id=f"{paper.paper_id}_sec{sec_idx}_{sub_idx}",
                            paper_id=paper.paper_id,
                            paper_title=paper.title,
                            section_title=sec_title,
                            section_path=sec_path,
                            page_numbers=parent_pages or sorted(list(sec["pages"])),
                            content=parent_text,
                            token_estimate=len(parent_text) // 4,
                        )
                    )
                    sub_idx += 1
                    continue

                parents_by_id[parent_id] = parent_text
                for child_text, child_pages in child_items:
                    child_text = child_text.strip()
                    if not child_text:
                        continue
                    chunks.append(
                        SectionChunk(
                            chunk_id=f"{paper.paper_id}_sec{sec_idx}_{sub_idx}",
                            paper_id=paper.paper_id,
                            paper_title=paper.title,
                            section_title=sec_title,
                            section_path=sec_path,
                            parent_id=parent_id,
                            page_numbers=child_pages or parent_pages or sorted(list(sec["pages"])),
                            content=child_text,
                            token_estimate=len(child_text) // 4,
                        )
                    )
                    sub_idx += 1

        return chunks, parents_by_id

    def _extract_sections_from_pages(self, pages_data: List[Dict]) -> List[Dict]:
        """Group page text by detected academic section headings while tracking hierarchy."""
        sections: List[Dict] = []
        heading_stack: List[Tuple[int, str]] = []
        current_section = {
            "section_title": "Introduction / Overview",
            "section_path": ["Introduction / Overview"],
            "content": "",
            "pages": set(),
            "page_segments": [],
        }

        def _append_page_line(sec_obj: Dict, pnum: int, line_str: str) -> None:
            sec_obj["content"] += line_str + "\n"
            sec_obj["pages"].add(pnum)
            segs = sec_obj["page_segments"]
            if segs and segs[-1][0] == pnum:
                segs[-1] = (pnum, segs[-1][1] + line_str + "\n")
            else:
                segs.append((pnum, line_str + "\n"))

        hash_levels: List[int] = []
        for page_item in pages_data:
            for line in page_item["text"].splitlines():
                st = line.strip()
                if st.startswith("#") and self.HEADING_PATTERN.match(st):
                    hash_levels.append(len(st) - len(st.lstrip("#")))
        min_hash_level = min(hash_levels) if hash_levels else 1

        for page_item in pages_data:
            page_num = page_item["page"]
            lines = page_item["text"].splitlines()

            for line in lines:
                stripped = line.strip()
                is_caption = stripped.lower().startswith((
                    "**figure", "**fig.", "**fig ", "**table", "**tab.", "**tab ",
                    "**note", "**algorithm", "**definition", "**theorem", "**lemma"
                ))
                if not is_caption and self.HEADING_PATTERN.match(stripped):
                    if current_section["content"].strip():
                        sections.append(current_section)
                    clean_title = self._clean_heading(stripped)
                    level = self._detect_heading_level(stripped, clean_title, min_hash_level=min_hash_level)
                    path = self.update_heading_stack(heading_stack, level, clean_title)
                    current_section = {
                        "section_title": " > ".join(path),
                        "section_path": path,
                        "content": "",
                        "pages": {page_num},
                        "page_segments": [],
                    }
                else:
                    _append_page_line(current_section, page_num, line)

        if current_section["content"].strip():
            sections.append(current_section)

        return sections

    @staticmethod
    def _rfind_ws(text: str, start: int, end: int) -> int:
        for idx in range(end - 1, start - 1, -1):
            if text[idx].isspace():
                return idx
        return -1

    @staticmethod
    def _find_ws(text: str, start: int, end: int) -> int:
        for idx in range(start, end):
            if text[idx].isspace():
                return idx
        return -1

    @staticmethod
    def _tail_on_word_boundary(text: str, n: int) -> str:
        if n <= 0 or not text:
            return ""
        tail = text[-n:]
        if len(text) > n and not text[-n - 1].isspace():
            m = re.search(r"\s", tail)
            tail = tail[m.end():] if m else ""
        return tail.lstrip()

    def _tail_segments_on_word_boundary(self, segs: List[Tuple[int, str]], max_chars: int) -> List[Tuple[int, str]]:
        """Retain up to `max_chars` from the tail of `(page_num, text)` segments, trimming on a word boundary."""
        if max_chars <= 0 or not segs:
            return []
        kept: List[Tuple[int, str]] = []
        used = 0
        for pnum, txt in reversed(segs):
            if not txt:
                continue
            sep = 2 if kept else 0
            if used + sep + len(txt) <= max_chars:
                kept.append((pnum, txt))
                used += sep + len(txt)
            else:
                avail = max_chars - used - sep
                if avail > 0:
                    tail = self._tail_on_word_boundary(txt, avail)
                    if tail:
                        kept.append((pnum, tail))
                break
        kept.reverse()
        return kept

    def _slice_long_paragraph(self, para: str, effective_overlap: int, limit: Optional[int] = None) -> List[str]:
        max_len = self.max_chars if limit is None else limit
        if max_len <= 0:
            raise ValueError(f"Chunk limit must be positive (got {max_len}).")
        slices: List[str] = []
        n = len(para)
        start = 0
        while start < n:
            while start < n and para[start].isspace():
                start += 1
            if start >= n:
                break
            if n - start <= max_len:
                piece = para[start:].strip()
                if piece:
                    slices.append(piece)
                break
            end = start + max_len
            cut = end
            if end < n and not para[end].isspace():
                # Prefer sentence boundary ('. ', '? ', '! ') in the last 30% of the window before falling back to whitespace
                sent_floor = start + int(max_len * 0.7)
                sent_cut = max(para.rfind(". ", sent_floor, end), para.rfind("? ", sent_floor, end), para.rfind("! ", sent_floor, end))
                if sent_cut > start:
                    cut = sent_cut + 1
                else:
                    sp = self._rfind_ws(para, start, end)
                    if sp > start:
                        cut = sp
            piece = para[start:cut].strip()
            if piece:
                slices.append(piece)
            if cut >= n:
                break
            if effective_overlap > 0:
                ov_start = max(start + 1, cut - effective_overlap)
                if ov_start > 0 and not para[ov_start - 1].isspace():
                    sp_after = self._find_ws(para, ov_start, cut)
                    nxt = sp_after + 1 if sp_after != -1 else cut
                else:
                    nxt = ov_start
            else:
                nxt = cut
            if nxt <= start:
                nxt = cut
            start = nxt
        return slices

    def _split_page_segments_with_overlap(
        self,
        page_segments: List,
        limit: Optional[int] = None,
        overlap: Optional[int] = None,
        include_seg_map: bool = False,
    ) -> List:
        """Split (page_num, text) segments into (chunk_text, sorted_page_nums[, segs]) preserving exact chunk pages."""
        max_len = self.max_chars if limit is None else limit
        if max_len <= 0:
            raise ValueError(f"Chunk limit must be positive (got {max_len}).")
        ov_chars = self.overlap_chars if overlap is None else overlap
        tagged_paras = []
        for pnum, seg_text in page_segments:
            for para in (seg_text or "").split("\n\n"):
                cleaned = para.strip()
                if cleaned:
                    tagged_paras.append((int(pnum), cleaned))
        if not tagged_paras:
            return []

        effective_overlap = min(max(0, ov_chars), max(0, max_len - 1))
        results = []
        current = ""
        current_segs: List[Tuple[int, str]] = []

        def _emit(txt: str, segs: List[Tuple[int, str]]) -> None:
            pages = sorted({p for p, _ in segs})
            if include_seg_map:
                results.append((txt, pages, list(segs)))
            else:
                results.append((txt, pages))

        for pnum, para in tagged_paras:
            sep_len = 2 if current else 0
            if len(current) + sep_len + len(para) <= max_len:
                current = f"{current}\n\n{para}".strip() if current else para
                current_segs.append((pnum, para))
            else:
                if current:
                    _emit(current, current_segs)
                    ov_segs = self._tail_segments_on_word_boundary(current_segs, effective_overlap)
                else:
                    ov_segs = []

                if len(para) <= max_len:
                    max_ov = max_len - len(para) - 2
                    fitted_ov_segs = self._tail_segments_on_word_boundary(ov_segs, max_ov) if (ov_segs and max_ov > 0) else []
                    if fitted_ov_segs:
                        ov_fit = "\n\n".join(txt for _, txt in fitted_ov_segs)
                        current = f"{ov_fit}\n\n{para}".strip()
                        current_segs = fitted_ov_segs + [(pnum, para)]
                    else:
                        current = para
                        current_segs = [(pnum, para)]
                else:
                    slices = self._slice_long_paragraph(para, effective_overlap, limit=max_len)
                    for sl in slices[:-1]:
                        _emit(sl, [(pnum, sl)])
                    current = slices[-1] if slices else ""
                    current_segs = [(pnum, current)] if current else []

        if current:
            _emit(current, current_segs)
        return results

    def _split_text_with_overlap(self, text: str, limit: Optional[int] = None, overlap: Optional[int] = None) -> List[str]:
        """Split long section text by paragraphs while respecting max_chars and word-boundary overlap."""
        max_len = self.max_chars if limit is None else limit
        ov_chars = self.overlap_chars if overlap is None else overlap
        text = text.strip()
        if len(text) <= max_len:
            return [text]

        effective_overlap = min(max(0, ov_chars), max(0, max_len - 1))

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        results: List[str] = []
        current = ""

        for para in paragraphs:
            sep_len = 2 if current else 0
            if len(current) + sep_len + len(para) <= max_len:
                current = f"{current}\n\n{para}".strip() if current else para
            else:
                if current:
                    results.append(current)
                    overlap_txt = self._tail_on_word_boundary(current, effective_overlap)
                else:
                    overlap_txt = ""

                if len(para) <= max_len:
                    max_ov = max_len - len(para) - 2
                    ov_fit = self._tail_on_word_boundary(overlap_txt, max_ov) if overlap_txt and max_ov > 0 else ""
                    current = f"{ov_fit}\n\n{para}".strip() if ov_fit else para
                else:
                    results.extend(self._slice_long_paragraph(para, effective_overlap, limit=max_len))
                    current = ""

        if current:
            results.append(current)

        return results
