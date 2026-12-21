"""Academic citation parsing, normalization, synthesis prompts, and chat-history bounding."""

import re
from typing import Any, List, Optional, Sequence, Set, Tuple

from src.models.schemas import ChatTurn


def get_synthesis_system_prompt(language: str = "vi") -> str:
    lang = (language or "vi").lower().strip()
    if lang in ("vi", "vietnamese", "tieng_viet", "tiếng việt"):
        lang_rule = (
            "4. IMPORTANT: You MUST write your ENTIRE synthesis in VIETNAMESE (Tiếng Việt) "
            "with a rigorous, fluent, and scholarly academic style. Translate complex scientific concepts clearly "
            "while preserving standard international technical terms and KEEPING EXACT inline citation tags "
            "[paper_id: Section, p.X] intact."
        )
    elif lang in ("en", "english"):
        lang_rule = (
            "4. IMPORTANT: You MUST write your ENTIRE synthesis in ENGLISH in a formal, scholarly, academic tone. "
            "Preserve exact inline citation tags [paper_id: Section, p.X] for every claim."
        )
    else:
        lang_rule = "4. Answer in the same language as the user's question. Be concise and well-structured."

    return (
        "You are an expert AI Research Assistant performing a rigorous literature review.\n"
        "Answer the user's question using ONLY the provided academic paper passages.\n"
        "Rules:\n"
        "1. Every claim MUST include the exact inline citation tag from the source, "
        "such as [2305.14314: 3 Methodology, p.4].\n"
        "2. If comparing multiple papers or methods, structure key differences clearly (a Markdown table is welcome).\n"
        "3. Do NOT invent facts or cite papers not present in the sources.\n"
        f"{lang_rule}"
    )


SYNTHESIS_SYSTEM_PROMPT = get_synthesis_system_prompt("vi")


NON_CITATION_PREFIXES = {
    "note", "notes", "warning", "caution", "tip", "example", "examples",
    "figure", "fig", "table", "tab", "section", "sec", "appendix",
    "source", "sources", "todo", "tbd", "ref", "refs", "equation", "eq",
    "lưu ý", "ghi chú", "ví dụ", "hình", "bảng", "chú thích",
}


def extract_citation_spans(text: str) -> List[Tuple[int, int, str]]:
    """Extract top-level `[...]` spans (supporting nested brackets and soft line breaks, resetting on blank lines)."""
    spans: List[Tuple[int, int, str]] = []
    depth = 0
    start = -1
    s = text or ""
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch == "\n":
            # Reset only across blank-line paragraph boundaries so soft wraps inside `[id: sec,\np.1]` still parse
            j = i + 1
            while j < n and s[j] in (" ", "\t"):
                j += 1
            if j < n and s[j] == "\n":
                depth = 0
                start = -1
                i = j + 1
                continue
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                spans.append((start, i + 1, " ".join(s[start + 1 : i].split())))
                start = -1
        i += 1
    return spans


_ARXIV_CIT_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$", re.IGNORECASE)
_LIKELY_PAPER_ID_RE = re.compile(r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?$")


def normalize_arxiv_citation_id(paper_id: str) -> str:
    """Strip `vN` version suffix only when `paper_id` is an arXiv ID (preserving local IDs like `studyv2`)."""
    pid = (paper_id or "").strip()
    if _ARXIV_CIT_ID_RE.match(pid):
        return re.sub(r"v\d+$", "", pid, flags=re.IGNORECASE)
    return pid


def extract_citation_ids(text: str, valid_ids: Optional[Set[str]] = None) -> List[str]:
    """Extract cited paper IDs from `[paper_id: Section, p.X]` and semicolon multi-citations."""
    cited: List[str] = []
    known = valid_ids or set()
    known_norm = {normalize_arxiv_citation_id(x) for x in known} | known
    for _, _, raw_bracket in extract_citation_spans(text):
        if ":" not in raw_bracket:
            continue
        segs = [s for s in raw_bracket.split(";")]
        if len(segs) == 1:
            prefix = segs[0].split(":", 1)[0].strip()
            if prefix and (prefix in known or prefix.lower() not in NON_CITATION_PREFIXES):
                cited.append(prefix)
            continue

        # Multi-segment `[id1: sec1; id2: sec2]` — avoid splitting section headings that contain `;` and `:`
        first_prefix = segs[0].split(":", 1)[0].strip()
        extra_prefixes: List[str] = []
        for seg in segs[1:]:
            if ":" not in seg:
                continue
            cand = seg.split(":", 1)[0].strip()
            if cand and (
                cand in known
                or normalize_arxiv_citation_id(cand) in known_norm
                or (
                    _LIKELY_PAPER_ID_RE.match(cand)
                    and cand.lower() not in NON_CITATION_PREFIXES
                    and bool(re.search(r"[\d_./-]", cand))
                )
            ):
                extra_prefixes.append(cand)
        if first_prefix and (first_prefix in known or first_prefix.lower() not in NON_CITATION_PREFIXES):
            cited.append(first_prefix)
        cited.extend(extra_prefixes)
    return cited


def strip_citation_spans(text: str) -> str:
    """Remove top-level `[...]` citation spans (including nested brackets) from text."""
    spans = extract_citation_spans(text)
    if not spans:
        return text
    parts: List[str] = []
    cursor = 0
    for s, e, _ in spans:
        parts.append(text[cursor:s])
        parts.append(" ")
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


def normalize_chat_history(
    raw_history: Optional[Sequence[Any]],
    max_turns: int = 6,
    max_chars_per_turn: int = 1000,
) -> List[ChatTurn]:
    """Validate and bound recent chat turns for multi-turn contextual RAG."""
    if not raw_history:
        return []
    cleaned: List[ChatTurn] = []
    for item in raw_history:
        if isinstance(item, ChatTurn):
            role = item.role
            content = item.content
        elif isinstance(item, dict):
            raw_role = str(item.get("role") or "").strip().lower()
            if raw_role not in ("user", "assistant"):
                continue
            role = "user" if raw_role == "user" else "assistant"
            content = str(item.get("content") or "")
        else:
            continue
        compact = " ".join(content.split()).strip()
        if not compact:
            continue
        if len(compact) > max_chars_per_turn:
            compact = compact[: max_chars_per_turn - 1].rstrip() + "…"
        cleaned.append(ChatTurn(role=role, content=compact))
    return cleaned[-max(1, max_turns) :]

