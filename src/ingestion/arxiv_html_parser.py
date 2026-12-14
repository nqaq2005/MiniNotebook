"""
ArXiv HTML (LaTeXML) parser producing MinerU/RAG-Anything-compatible content_list blocks.

Fetches official ArXiv HTML pages (`https://arxiv.org/html/{paper_id}`), preserves exact
section hierarchy, inline & display LaTeX (`<math alttext="...">`), structured Markdown tables,
and figure images + captions without requiring heavy PDF OCR (MinerU). Returns `None` cleanly
whenever HTML is unavailable so the caller seamlessly falls back to PDF ingestion.
"""

from __future__ import annotations

from html.parser import HTMLParser
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse
import uuid

import httpx

logger = logging.getLogger(__name__)

ARXIV_HTML_BASE = "https://arxiv.org/html"
_ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", re.IGNORECASE)
_MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB safety cap per downloaded figure
_MAX_TABLE_SPAN = 100
_MAX_TABLE_CELLS = 5000
_SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "svg", "button", "form"}
_VOID_HTML_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
}
_SKIP_CLASSES = {
    "ltx_bibliography",
    "ltx_page_header",
    "ltx_page_footer",
    "ltx_page_navbar",
    "ltx_dates",
    "ltx_authors",
    "ltx_role_author",
    "ltx_note_content",
    "package-alerts",
    "ar5iv-footer",
}


def is_arxiv_paper_id(paper_id: str) -> bool:
    """Return True if paper_id matches a standard ArXiv identifier."""
    return bool(_ARXIV_ID_RE.match((paper_id or "").strip()))


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _has_any_class(class_str: str, targets: set) -> bool:
    if not class_str:
        return False
    return bool(set(class_str.split()) & targets)


def _table_rows_to_markdown(rows: List[List[str]]) -> str:
    cleaned = [[_clean_ws(cell).replace("|", "\\|") for cell in row] for row in rows if any(_clean_ws(c) for c in row)]
    if not cleaned:
        return ""
    max_cols = max(len(r) for r in cleaned)
    if max_cols == 0:
        return ""
    norm = [r + [""] * (max_cols - len(r)) for r in cleaned]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep] + body)


class _LatexmlContentParser(HTMLParser):
    """Streaming HTMLParser tailored to ArXiv's LaTeXML DOM structure."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: List[Dict[str, Any]] = []
        self._skip_depth: int = 0
        self._in_article: bool = False
        self._saw_article: bool = False

        # Heading state
        self._heading_level: int = 0
        self._heading_buf: List[str] = []

        # Paragraph state
        self._in_p: bool = False
        self._p_buf: List[str] = []

        # MathML state (<math alttext="...">)
        self._math_depth: int = 0

        # Equation container state
        self._eq_depth: int = 0
        self._eq_buf: List[str] = []

        # Figure / Table figure state
        self._figure_kind: Optional[str] = None  # "image" | "table"
        self._figure_depth: int = 0
        self._caption_depth: int = 0
        self._caption_buf: List[str] = []
        self._figure_imgs: List[str] = []

        # HTML table state
        self._table_depth: int = 0
        self._table_rows: List[List[str]] = []
        self._cur_row: Optional[List[str]] = None
        self._cur_cell: Optional[List[str]] = None
        self._cur_cell_span: Tuple[int, int] = (1, 1)
        self._table_occupied: Dict[Tuple[int, int], str] = {}
        self._cur_row_idx: int = 0
        self._cur_col_idx: int = 0
        self._table_cells_used: int = 0

        # List state (<ul> / <ol> / <li>) using a stack for nested lists
        self._list_depth: int = 0
        self._list_items: List[str] = []
        self._li_stack: List[Tuple[int, int, List[str]]] = []

        # Code block state
        self._in_pre: bool = False
        self._pre_buf: List[str] = []

    @property
    def _in_li(self) -> bool:
        return bool(self._li_stack)

    @property
    def _in_caption(self) -> bool:
        return self._caption_depth > 0

    def _active(self) -> bool:
        if self._skip_depth > 0:
            return False
        return self._in_article or not self._saw_article

    def _append_text_target(self, text: str) -> None:
        if not text:
            return
        if self._in_caption:
            self._caption_buf.append(text)
        elif self._cur_cell is not None:
            self._cur_cell.append(text)
        elif self._eq_depth > 0:
            self._eq_buf.append(text)
        elif self._heading_level > 0:
            self._heading_buf.append(text)
        elif self._in_pre:
            self._pre_buf.append(text)
        elif self._li_stack:
            self._li_stack[-1][2].append(text)
        elif self._in_p:
            self._p_buf.append(text)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")

        if t == "article":
            self._in_article = True
            self._saw_article = True
            return

        if self._skip_depth > 0:
            if t not in _VOID_HTML_TAGS:
                self._skip_depth += 1
            return

        if t in _SKIP_TAGS or _has_any_class(cls, _SKIP_CLASSES):
            if t not in _VOID_HTML_TAGS:
                self._skip_depth = 1
            return

        if not self._active():
            return

        # MathML: capture alttext LaTeX and skip nested MathML presentation tags
        if t == "math":
            alt = (attr_map.get("alttext") or "").strip()
            display = (attr_map.get("display") or "").lower() == "block"
            self._math_depth += 1
            if alt:
                if self._eq_depth > 0:
                    self._eq_buf.append(alt)
                elif display and not self._in_p and not self._in_li and not self._in_caption and self._cur_cell is None:
                    self.blocks.append({"type": "equation", "latex": f"$${alt}$$", "text": f"$${alt}$$", "page_idx": None})
                else:
                    self._append_text_target(f"${alt}$")
            return

        if self._math_depth > 0:
            return

        # Display equation blocks in LaTeXML (often rendered as <table class="ltx_equation ...">)
        if _has_any_class(cls, {"ltx_equation", "ltx_equationgroup", "ltx_eqn_table"}):
            self._eq_depth += 1
            if self._eq_depth == 1:
                self._eq_buf = []
            return
        if self._eq_depth > 0:
            if t not in _VOID_HTML_TAGS:
                self._eq_depth += 1
            return

        # Figures & tables
        if t == "figure":
            if self._figure_depth == 0:
                if "ltx_table" in cls.split():
                    self._figure_kind = "table"
                else:
                    self._figure_kind = "image"
                self._caption_buf = []
                self._caption_depth = 0
                self._figure_imgs = []
                self._table_rows = []
            self._figure_depth += 1
            return

        if self._caption_depth == 0 and (t == "figcaption" or _has_any_class(cls, {"ltx_caption"})):
            if t not in _VOID_HTML_TAGS:
                self._caption_depth = 1
            return
        if self._caption_depth > 0:
            if t not in _VOID_HTML_TAGS:
                self._caption_depth += 1
            return

        if t == "img":
            src = (attr_map.get("src") or "").strip()
            if src:
                if self._figure_depth > 0:
                    self._figure_imgs.append(src)
                else:
                    alt = _clean_ws(attr_map.get("alt") or "")
                    self.blocks.append({
                        "type": "image",
                        "img_path": src,
                        "image_caption": [alt] if alt else [],
                        "page_idx": None,
                    })
            return

        # Tabular data
        if t == "table":
            if self._table_depth == 0:
                self._table_rows = []
                self._table_occupied = {}
                self._cur_row_idx = 0
                self._table_cells_used = 0
            self._table_depth += 1
            return
        if self._table_depth > 0:
            if t == "tr":
                self._cur_row = []
                self._cur_col_idx = 0
            elif t in ("td", "th"):
                self._cur_cell = []
                try:
                    rs = min(_MAX_TABLE_SPAN, max(1, int(attr_map.get("rowspan") or 1)))
                except ValueError:
                    rs = 1
                try:
                    cs = min(_MAX_TABLE_SPAN, max(1, int(attr_map.get("colspan") or 1)))
                except ValueError:
                    cs = 1
                self._cur_cell_span = (rs, cs)
            return

        # Headings (skip document <h1> title already in PaperMetadata)
        if t in ("h1", "h2", "h3", "h4", "h5", "h6") and not _has_any_class(cls, {"ltx_title_document"}):
            level = int(t[1])
            self._heading_level = level
            self._heading_buf = []
            return

        if t == "pre":
            self._in_pre = True
            self._pre_buf = []
            return

        if t in ("ul", "ol") and self._figure_depth == 0 and self._table_depth == 0:
            if self._list_depth == 0:
                self._list_items = []
            self._list_depth += 1
            return

        if t == "li" and self._list_depth > 0 and self._figure_depth == 0 and self._table_depth == 0:
            if self._li_stack and self._li_stack[-1][0] == self._list_depth:
                _, prev_slot, prev_buf = self._li_stack.pop()
                self._list_items[prev_slot] = _clean_ws("".join(prev_buf))
            slot = len(self._list_items)
            self._list_items.append("")
            self._li_stack.append((self._list_depth, slot, []))
            return

        if t == "p" and self._figure_depth == 0 and self._table_depth == 0:
            if self._li_stack:
                top_buf = self._li_stack[-1][2]
                if top_buf and not top_buf[-1].endswith((" ", "\n")):
                    top_buf.append(" ")
            else:
                self._in_p = True
                self._p_buf = []
            return

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _VOID_HTML_TAGS:
            return
        if t == "article" and self._in_article:
            self._in_article = False
            return

        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if t == "math" and self._math_depth > 0:
            self._math_depth -= 1
            return
        if self._math_depth > 0:
            return

        if self._eq_depth > 0:
            self._eq_depth -= 1
            if self._eq_depth == 0:
                eq = _clean_ws(" ".join(self._eq_buf))
                self._eq_buf = []
                if eq:
                    self.blocks.append({"type": "equation", "latex": f"$${eq}$$", "text": f"$${eq}$$", "page_idx": None})
            return

        if self._caption_depth > 0:
            self._caption_depth -= 1
            return

        if self._table_depth > 0:
            if t in ("td", "th") and self._cur_cell is not None:
                if self._cur_row is not None:
                    val = _clean_ws("".join(self._cur_cell))
                    while (self._cur_row_idx, self._cur_col_idx) in self._table_occupied:
                        self._cur_row.append(self._table_occupied.pop((self._cur_row_idx, self._cur_col_idx)))
                        self._cur_col_idx += 1
                    rs, cs = self._cur_cell_span
                    remaining_budget = max(0, _MAX_TABLE_CELLS - self._table_cells_used)
                    if remaining_budget == 0:
                        self._cur_cell = None
                        return
                    if rs * cs > remaining_budget:
                        cs = max(1, min(cs, remaining_budget))
                        rs = max(1, min(rs, remaining_budget // max(cs, 1)))
                    for r_off in range(rs):
                        for c_off in range(cs):
                            if self._table_cells_used >= _MAX_TABLE_CELLS:
                                break
                            self._table_cells_used += 1
                            if r_off == 0 and c_off == 0:
                                self._cur_row.append(val)
                            elif r_off == 0:
                                self._cur_row.append("")
                            else:
                                self._table_occupied[(self._cur_row_idx + r_off, self._cur_col_idx + c_off)] = ""
                    self._cur_col_idx += cs
                self._cur_cell = None
                return
            if t == "tr" and self._cur_row is not None:
                while (self._cur_row_idx, self._cur_col_idx) in self._table_occupied:
                    self._cur_row.append(self._table_occupied.pop((self._cur_row_idx, self._cur_col_idx)))
                    self._cur_col_idx += 1
                if any(self._cur_row):
                    self._table_rows.append(self._cur_row)
                    self._cur_row_idx += 1
                self._cur_row = None
                return
            if t == "table":
                self._table_depth -= 1
                if self._table_depth == 0 and self._figure_depth == 0:
                    md = _table_rows_to_markdown(self._table_rows)
                    if md:
                        self.blocks.append({"type": "table", "table_body": md, "table_caption": [], "page_idx": None})
                    self._table_rows = []
                    self._table_occupied = {}
                    self._table_cells_used = 0
                return

        if t == "figure" and self._figure_depth > 0:
            self._figure_depth -= 1
            if self._figure_depth == 0:
                caption = _clean_ws("".join(self._caption_buf))
                if self._figure_kind == "table" or (self._table_rows and not self._figure_imgs):
                    md = _table_rows_to_markdown(self._table_rows)
                    if md or caption:
                        self.blocks.append({
                            "type": "table",
                            "table_body": md,
                            "table_caption": [caption] if caption else [],
                            "page_idx": None,
                        })
                else:
                    if self._figure_imgs:
                        for img_src in self._figure_imgs:
                            self.blocks.append({
                                "type": "image",
                                "img_path": img_src,
                                "image_caption": [caption] if caption else [],
                                "page_idx": None,
                            })
                    elif caption:
                        self.blocks.append({"type": "text", "text": f"Figure Caption: {caption}", "page_idx": None})
                self._figure_kind = None
                self._caption_buf = []
                self._figure_imgs = []
                self._table_rows = []
                self._caption_depth = 0
            return

        if t in ("h1", "h2", "h3", "h4", "h5", "h6") and self._heading_level > 0:
            text = _clean_ws("".join(self._heading_buf))
            level = self._heading_level
            self._heading_level = 0
            self._heading_buf = []
            if text:
                self.blocks.append({"type": "text", "text": text, "text_level": level, "page_idx": None})
            return

        if t == "pre" and self._in_pre:
            code = "".join(self._pre_buf).strip()
            self._in_pre = False
            self._pre_buf = []
            if code:
                self.blocks.append({"type": "code", "code_body": code, "page_idx": None})
            return

        if t == "li" and self._li_stack:
            _, slot, li_buf = self._li_stack.pop()
            self._list_items[slot] = _clean_ws("".join(li_buf))
            if self._li_stack:
                parent_buf = self._li_stack[-1][2]
                if parent_buf and not parent_buf[-1].endswith((" ", "\n")):
                    parent_buf.append(" ")
            return

        if t in ("ul", "ol") and self._list_depth > 0:
            while self._li_stack and self._li_stack[-1][0] >= self._list_depth:
                _, slot, li_buf = self._li_stack.pop()
                self._list_items[slot] = _clean_ws("".join(li_buf))
            if self._li_stack:
                parent_buf = self._li_stack[-1][2]
                if parent_buf and not parent_buf[-1].endswith((" ", "\n")):
                    parent_buf.append(" ")
            self._list_depth -= 1
            if self._list_depth == 0:
                items = [it for it in self._list_items if it]
                if items:
                    self.blocks.append({"type": "list", "list_items": items, "page_idx": None})
                self._list_items = []
            return

        if t == "p" and self._in_p:
            text = _clean_ws("".join(self._p_buf))
            self._in_p = False
            self._p_buf = []
            if text:
                self.blocks.append({"type": "text", "text": text, "page_idx": None})
            return

    def handle_data(self, data: str) -> None:
        if not self._active() or self._math_depth > 0:
            return
        self._append_text_target(data)


class ArxivHTMLParser:
    """Fetches and converts ArXiv LaTeXML HTML papers into structured multimodal content lists."""

    def __init__(self, timeout: float = 30.0, transport: Optional[httpx.BaseTransport] = None):
        self.timeout = timeout
        self.transport = transport

    @staticmethod
    def build_html_url(paper_id: str) -> str:
        clean_id = (paper_id or "").strip()
        return f"{ARXIV_HTML_BASE}/{clean_id}"

    def _download_figure(
        self,
        client: httpx.Client,
        img_src: str,
        base_url: str,
        image_dir: Path,
        index: int,
    ) -> Optional[str]:
        if not img_src or img_src.startswith("data:"):
            return None
        resolved = urljoin(base_url.rstrip("/") + "/", img_src)
        parsed = urlparse(resolved)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return None
        host = parsed.hostname.lower()
        if not (host == "arxiv.org" or host.endswith(".arxiv.org")):
            return None
        try:
            with client.stream("GET", resolved) as resp:
                if resp.status_code != 200:
                    return None
                ctype = (resp.headers.get("content-type") or "").lower()
                if "image/" not in ctype and Path(parsed.path).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    return None
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > _MAX_IMAGE_BYTES:
                        return None
                if not buf:
                    return None
                raw_bytes = bytes(buf)
            ext = Path(parsed.path).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp"):
                ext = ".png" if "png" in ctype else (".webp" if "webp" in ctype else ".jpg")
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(parsed.path).stem)[:48] or f"fig_{index}"
            image_dir.mkdir(parents=True, exist_ok=True)
            out_path = image_dir / f"{index:03d}_{stem}{ext}"
            out_path.write_bytes(raw_bytes)
            return str(out_path)
        except Exception as exc:
            logger.debug("ArXiv HTML image download skipped (%s): %s", resolved, exc)
            return None

    def parse_html(
        self,
        html_text: str,
        base_url: str = "",
        image_dir: Optional[Path] = None,
        client: Optional[httpx.Client] = None,
        download_images: bool = True,
        min_text_blocks: int = 0,
    ) -> List[Dict[str, Any]]:
        """Parse ArXiv LaTeXML HTML text into a MinerU/RAG-Anything-compatible content_list."""
        if not html_text or not html_text.strip():
            return []
        parser = _LatexmlContentParser()
        parser.feed(html_text)
        parser.close()

        if min_text_blocks > 0:
            text_blocks = [
                b for b in parser.blocks
                if (b.get("type") == "text" and not b.get("text_level"))
                or (b.get("type") == "list" and b.get("list_items"))
            ]
            if len(text_blocks) < min_text_blocks:
                return []

        blocks: List[Dict[str, Any]] = []
        img_counter = 0
        for item in parser.blocks:
            if item.get("type") == "image":
                src = str(item.get("img_path") or "").strip()
                local_path: Optional[str] = None
                if download_images and src and base_url and image_dir is not None and client is not None:
                    img_counter += 1
                    local_path = self._download_figure(client, src, base_url, image_dir, img_counter)
                if local_path:
                    item["img_path"] = local_path
                    blocks.append(item)
                elif item.get("image_caption"):
                    # Keep caption as text even if image binary could not be downloaded
                    cap = " ".join(item["image_caption"]).strip()
                    if cap:
                        blocks.append({"type": "text", "text": f"Figure Caption: {cap}", "page_idx": None})
            else:
                blocks.append(item)
        return blocks

    @staticmethod
    def content_list_to_markdown(content_list: List[Dict[str, Any]]) -> str:
        """Render a parsed content_list into a readable Markdown archive."""
        parts: List[str] = []
        for item in content_list:
            btype = item.get("type", "text")
            if btype == "text":
                lvl = item.get("text_level")
                txt = str(item.get("text") or "").strip()
                if not txt:
                    continue
                if lvl:
                    parts.append(f"{'#' * max(1, min(int(lvl), 6))} {txt}")
                else:
                    parts.append(txt)
            elif btype == "list":
                items_raw = item.get("list_items") or []
                lines = [f"- {str(it).strip()}" for it in items_raw if str(it).strip()]
                if lines:
                    parts.append("\n".join(lines))
            elif btype == "equation":
                eq = str(item.get("latex") or item.get("text") or "").strip()
                if eq:
                    parts.append(eq)
            elif btype == "table":
                cap = " ".join(item.get("table_caption") or []).strip()
                body = str(item.get("table_body") or "").strip()
                if cap:
                    parts.append(f"**{cap}**")
                if body:
                    parts.append(body)
            elif btype == "image":
                cap = " ".join(item.get("image_caption") or []).strip()
                path = str(item.get("img_path") or "").strip()
                parts.append(f"![{cap or 'Figure'}]({path})")
            elif btype == "code":
                body = str(item.get("code_body") or "").strip()
                if body:
                    parts.append(f"```\n{body}\n```")
        return "\n\n".join(parts).strip()

    def fetch_and_parse(
        self,
        paper_id: str,
        output_dir: Optional[Path] = None,
        download_images: bool = True,
    ) -> Optional[List[Dict[str, Any]]]:
        """Fetch https://arxiv.org/html/{paper_id} and parse into content_list; return None on miss/error."""
        if not is_arxiv_paper_id(paper_id):
            return None
        url = self.build_html_url(paper_id)
        headers = {"User-Agent": "MiniNotebook/1.0 (+https://github.com/nqaq2005/MiniNotebook)"}
        try:
            with httpx.Client(
                timeout=self.timeout,
                follow_redirects=True,
                headers=headers,
                transport=self.transport,
            ) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    logger.info("ArXiv HTML unavailable for '%s' (HTTP %s); will fall back to PDF.", paper_id, resp.status_code)
                    return None
                ctype = (resp.headers.get("content-type") or "").lower()
                if "html" not in ctype:
                    logger.info("ArXiv HTML returned non-HTML content-type '%s' for '%s'; falling back to PDF.", ctype, paper_id)
                    return None
                html_text = resp.text
                if "No HTML for" in html_text[:2000] or len(html_text) < 500:
                    return None
                final_url = str(resp.url)
                img_dir = (output_dir / f"images_{uuid.uuid4().hex[:8]}") if output_dir is not None else None
                blocks = self.parse_html(
                    html_text=html_text,
                    base_url=final_url,
                    image_dir=img_dir,
                    client=client,
                    download_images=download_images,
                    min_text_blocks=3,
                )
        except Exception as exc:
            logger.info("ArXiv HTML fetch failed for '%s' (%s); falling back to PDF.", paper_id, exc)
            return None

        if not blocks:
            logger.info("ArXiv HTML for '%s' yielded too few text blocks; falling back to PDF.", paper_id)
            return None

        if output_dir is not None:
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                md_text = self.content_list_to_markdown(blocks)
                if md_text:
                    (output_dir / f"{paper_id.replace('/', '_')}_html.md").write_text(md_text, encoding="utf-8")
            except OSError:
                pass
        logger.info("ArXiv HTML parsed '%s' into %d blocks (skipped PDF OCR).", paper_id, len(blocks))
        return blocks
