"""Core Agentic Literature Review workflow nodes."""

import logging
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from src.agent.citations import NON_CITATION_PREFIXES as NON_CITATION_PREFIXES
from src.agent.citations import SYNTHESIS_SYSTEM_PROMPT as SYNTHESIS_SYSTEM_PROMPT
from src.agent.citations import extract_citation_ids as extract_citation_ids
from src.agent.citations import extract_citation_spans as extract_citation_spans
from src.agent.citations import get_synthesis_system_prompt as get_synthesis_system_prompt
from src.agent.citations import normalize_arxiv_citation_id as normalize_arxiv_citation_id
from src.agent.citations import normalize_chat_history as normalize_chat_history
from src.agent.citations import strip_citation_spans as strip_citation_spans
from src.agent.llm_client import GeminiClient as GeminiClient
from src.agent.llm_client import LLMClient as LLMClient
from src.agent.llm_client import StreamEvent as StreamEvent
from src.agent.llm_client import _ThinkTagRouter as _ThinkTagRouter
from src.agent.state import ResearchAgentState
from src.config import settings
from src.models.schemas import ChatTurn, RetrievedPassage

logger = logging.getLogger(__name__)


class AgentNodes:
    """Core nodes for the Agentic Literature Review workflow."""

    COMPARISON_SPLIT_PATTERN = re.compile(
        r"\b(?:vs\.?|versus|compare|comparing|difference between|so sánh|khác nhau giữa)\b",
        re.IGNORECASE,
    )
    _FOLLOWUP_SIGNAL_RE = re.compile(
        r"(?:\b(?:it|its|they|them|their|this|that|these|those|former|latter|first|second|third|above|previous|prior|also|moreover)\b"
        r"|^(?:what about|how about|and\b|compare them|explain it)"
        r"|\b(?:nó|chúng|này|đó|ấy|trên|vừa rồi|trước đó|thứ nhất|thứ hai|thứ ba|mô hình đầu|mô hình sau|phương pháp đầu|phương pháp sau|bài đầu|bài sau)\b"
        r"|^(?:còn\b|vậy còn|thế còn|so sánh thêm|giải thích thêm))",
        re.IGNORECASE,
    )
    _ORDINAL_FIRST_RE = re.compile(r"\b(?:first|former|thứ nhất|đầu tiên|mô hình đầu|phương pháp đầu|bài đầu)\b", re.IGNORECASE)
    _ORDINAL_SECOND_RE = re.compile(r"\b(?:second|latter|thứ hai|thứ 2|mô hình sau|phương pháp sau|bài sau)\b", re.IGNORECASE)
    _HISTORY_STOPWORDS = {
        "the", "this", "that", "these", "those", "with", "from", "into", "about", "their",
        "what", "which", "how", "why", "when", "where", "who", "compare", "comparing",
        "versus", "between", "paper", "papers", "method", "methods", "model", "models",
        "approach", "results", "architecture", "system", "framework", "table", "figure",
        "section", "abstract", "introduction", "conclusion", "experiments", "user", "assistant",
        "can", "could", "would", "should", "will", "may", "might", "must", "please",
        "tell", "explain", "describe", "show", "list", "give", "does", "did", "are", "is",
        "was", "were", "have", "has", "had", "yes", "no", "hey", "hi",
        "của", "các", "những", "trong", "cho", "với", "như", "thế", "nào", "phương", "pháp",
    }

    def __init__(
        self,
        retriever: Optional[Any] = None,
        llm_client: Optional[LLMClient] = None,
        per_query_top_k: int = settings.rerank_top_k,
    ):
        self.retriever = retriever
        self.llm = llm_client or LLMClient()
        self.per_query_top_k = per_query_top_k

    @classmethod
    def resolve_conversational_query(cls, question: str, history: Optional[Sequence[ChatTurn]]) -> str:
        """Deterministically resolve follow-up pronouns/ordinals using recent conversation history (<1ms)."""
        q = question.strip()
        if not q or not history:
            return q
        is_followup = bool(cls._FOLLOWUP_SIGNAL_RE.search(q)) or len(q.split()) <= 7
        if not is_followup:
            return q

        prefer_first = bool(cls._ORDINAL_FIRST_RE.search(q))
        prefer_second = bool(cls._ORDINAL_SECOND_RE.search(q))

        def _extract_entities(text: str) -> List[str]:
            clean_txt = strip_citation_spans(text)
            cands = re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]{1,}|[A-Za-z]+-[A-Za-z0-9\-]+)\b", clean_txt)
            out: List[str] = []
            for tok in cands:
                if tok.lower() in cls._HISTORY_STOPWORDS:
                    continue
                if tok not in out:
                    out.append(tok)
            return out

        anchors: List[str] = []
        # Check ordinal references against the most recent turns containing >=2 entities or paper IDs
        if prefer_first or prefer_second:
            # Prefer user turns first so assistant acronyms/metrics (e.g. NF4) don't shadow the compared methods
            ordered_turns = [t for t in reversed(history) if t.role == "user"] + [
                t for t in reversed(history) if t.role != "user"
            ]
            for turn in ordered_turns:
                # Prefer entities inside explicit comparison clauses (e.g. "compare X vs Y" / "between X and Y")
                comp_m = re.search(
                    r"(?:\bcompare\b|\bcomparing\b|\bbetween\b|\bso sánh\b)(.+)",
                    strip_citation_spans(turn.content),
                    re.IGNORECASE,
                )
                ents = _extract_entities(comp_m.group(1)) if comp_m else []
                if len(ents) < 2:
                    ents = _extract_entities(turn.content)
                if len(ents) >= 2:
                    anchors.append(ents[0] if prefer_first else ents[1])
                    break
            for turn in reversed(history):
                pids = list(dict.fromkeys(extract_citation_ids(turn.content)))
                if len(pids) >= 2:
                    if anchors:
                        ent_re = re.compile(rf"(?<!\w){re.escape(anchors[0])}(?!\w)", re.IGNORECASE)
                        best_pre: Optional[Tuple[int, str]] = None
                        best_post: Optional[Tuple[int, str]] = None
                        for pid in pids:
                            pos = turn.content.find(pid)
                            if pos < 0:
                                continue
                            pre = turn.content[max(0, pos - 60) : pos]
                            pre_matches = list(ent_re.finditer(pre))
                            if pre_matches:
                                dist = len(pre) - pre_matches[-1].end()
                                if best_pre is None or dist < best_pre[0]:
                                    best_pre = (dist, pid)
                                continue
                            post = turn.content[pos : pos + 40]
                            post_match = ent_re.search(post)
                            if post_match:
                                dist = post_match.start()
                                if best_post is None or dist < best_post[0]:
                                    best_post = (dist, pid)
                        matched_pid = (best_pre[1] if best_pre else (best_post[1] if best_post else None))
                        anchors.append(matched_pid or pids[0 if prefer_first else 1])
                    else:
                        anchors.append(pids[0] if prefer_first else pids[1])
                    break

        if not anchors:
            for turn in reversed(history):
                for ent in _extract_entities(turn.content):
                    if ent.lower() not in q.lower() and ent not in anchors:
                        anchors.append(ent)
                for pid in extract_citation_ids(turn.content):
                    if pid not in q and pid not in anchors:
                        anchors.append(pid)
                if len(anchors) >= 4:
                    break

        dedup = [a for a in dict.fromkeys(anchors) if a.lower() not in q.lower()][:4]
        if not dedup:
            return q
        return f"{q} ({' '.join(dedup)})"

    @staticmethod
    def format_history_block(history: Optional[Sequence[ChatTurn]], max_total_chars: int = 1800) -> str:
        """Format recent conversation turns with old citation tags stripped so claims stay grounded in current passages."""
        if not history:
            return ""
        selected_rev: List[str] = []
        used = 0
        # Select newest turns first within the budget, then restore chronological order
        for turn in reversed(history[-6:]):
            clean = " ".join(strip_citation_spans(turn.content).split()).strip()
            if not clean:
                continue
            if len(clean) > 450:
                clean = clean[:449].rstrip() + "…"
            line = f"{turn.role.upper()}: {clean}"
            if used + len(line) > max_total_chars:
                break
            selected_rev.append(line)
            used += len(line) + 1
        if not selected_rev:
            return ""
        lines = list(reversed(selected_rev))
        return (
            "Recent Conversation History (use ONLY to resolve follow-up references/pronouns; "
            "every factual claim in your answer MUST still be backed by and cited from Context Passages above):\n"
            + "\n".join(lines)
        )

    def decompose_query(self, state: ResearchAgentState) -> ResearchAgentState:
        """
        Node 1: Fast deterministic query decomposition (<1ms) so we don't waste an extra
        LLM round-trip before the main synthesis call.
        """
        question = state["question"].strip()
        history = normalize_chat_history(state.get("history"))
        contextual_query = self.resolve_conversational_query(question, history)
        state["contextual_query"] = contextual_query

        sub_queries: List[str] = [contextual_query]
        if question not in sub_queries:
            sub_queries.append(question)
        if self.COMPARISON_SPLIT_PATTERN.search(contextual_query):
            _stopwords = {
                "compare", "comparing", "comparison", "contrast", "difference", "differences",
                "between", "versus", "what", "which", "how", "why", "when", "where", "who",
                "explain", "describe", "analyze", "analyse", "evaluate", "summarize", "summarise",
                "list", "show", "give", "tell", "does", "did", "are", "was", "were",
                "the", "this", "that", "these", "those", "with", "from", "into", "about", "their",
                "method", "methods", "methodology", "model", "models", "paper", "papers", "approach",
                "performance", "results", "architecture", "system", "framework", "using", "based",
            }
            entities = [
                e for e in re.findall(r"\b(?:[A-Z][A-Za-z0-9\-]{2,}|[A-Z][0-9]|[A-Z]{2})\b", contextual_query)
                if e.lower() not in _stopwords
            ]
            unique_entities = list(dict.fromkeys(entities))
            if len(unique_entities) < 2:
                # Fallback: extract terms across comparison separators (e.g. lowercase 'compare bert vs roberta') (COR-13)
                cleaned = re.sub(
                    r"^\s*(?:compare|comparing|difference between|so sánh|khác nhau giữa)\s+",
                    "",
                    question,
                    flags=re.IGNORECASE,
                )
                sub_parts = re.split(r"\b(?:vs\.?|versus|and|và|with|với)\b|,", cleaned, flags=re.IGNORECASE)
                refined = []
                for p in sub_parts:
                    term = p.strip().strip("?.,\"'")
                    term = re.sub(r"^(?:mô hình|phương pháp|thuật toán|the|model|method)\s+", "", term, flags=re.IGNORECASE).strip()
                    if len(term) >= 2:
                        refined.append(term)
                if len(refined) >= 2:
                    unique_entities = refined[:3]

            if len(unique_entities) >= 2:
                for ent in unique_entities[:3]:
                    sq = f"{ent} methodology architecture experiments and performance"
                    if sq not in sub_queries:
                        sub_queries.append(sq)

        state["sub_queries"] = sub_queries
        return state

    @staticmethod
    def _compact(text: str, limit: int) -> str:
        """Collapse whitespace / OCR picture-text noise and cap passage length to keep prefill fast."""
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
        text = re.sub(r"<br\s*/?>", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

    def build_synthesis_prompt(
        self,
        question: str,
        passages: List[RetrievedPassage],
        history: Optional[Sequence[ChatTurn]] = None,
    ) -> str:
        limit = settings.llm_context_chars_per_passage
        context_blocks = [
            f"Source {idx} {p.citation_tag} (Title: {p.chunk.paper_title}):\n{self._compact(p.chunk.content, limit)}"
            for idx, p in enumerate(passages, start=1)
        ]
        context_str = "\n\n---\n\n".join(context_blocks)
        history_block = self.format_history_block(history)
        history_sec = f"\n\n{history_block}" if history_block else ""
        return (
            f"Context Passages:\n{context_str}{history_sec}\n\n"
            f"User Question: {question}\n\n"
            "Synthesized Literature Review Answer:"
        )

    @staticmethod
    def build_extractive_answer(
        question: str,
        passages: List[RetrievedPassage],
        related: List[str],
        language: str = "vi",
    ) -> str:
        """Structured extractive synthesis used when the LLM is not configured or fails."""
        is_vi = (language or "vi").lower().startswith("vi")
        header = f"### Tổng hợp tài liệu nghiên cứu: *{question}*\n" if is_vi else f"### Literature Review Synthesis: *{question}*\n"
        lines = [header]
        for p in passages:
            snippet = p.chunk.content.strip().replace("\n", " ")
            if len(snippet) > 360:
                snippet = snippet[:357] + "..."
            lines.append(f"- **{p.chunk.paper_title}** ({p.citation_tag}): {snippet}")
        if related:
            net_hdr = "\n#### Mạng lưới liên kết trích dẫn" if is_vi else "\n#### Citation Network Connections"
            lines.append(net_hdr)
            for rel in related[:5]:
                lines.append(f"- {rel}")
        return "\n".join(lines)

    def synthesize_answer(self, state: ResearchAgentState, prompt_override: Optional[str] = None) -> ResearchAgentState:
        """Node 3: Synthesize a grounded scientific response with inline section & page citations."""
        question = state["question"]
        passages = state.get("retrieved_passages", [])
        lang = state.get("language") or getattr(settings, "llm_language", "vi")

        if not passages:
            state["draft_answer"] = (
                "Không tìm thấy đoạn trích phù hợp trong thư viện tài liệu đã đánh chỉ mục. "
                "Vui lòng nạp thêm bài báo ArXiv hoặc tải PDF lên."
                if (lang or "").lower().startswith("vi")
                else "No relevant passages were found in the indexed research papers. Please ingest relevant ArXiv papers first."
            )
            return state

        system_prompt = get_synthesis_system_prompt(lang)
        if self.llm.is_configured:
            generated = self.llm.generate(
                prompt_override or self.build_synthesis_prompt(question, passages, history=state.get("history")),
                temperature=0.1,
                system=system_prompt,
            )
            if generated:
                state["draft_answer"] = generated
                return state

        state["draft_answer"] = self.build_extractive_answer(
            question, passages, state.get("related_papers_from_graph", []), language=lang
        )
        return state

    def synthesize_answer_stream(self, state: ResearchAgentState, prompt_override: Optional[str] = None) -> Iterator[Dict]:
        """Streaming variant of Node 3 yielding thinking/token/error/fallback events."""
        question = state["question"]
        passages = state.get("retrieved_passages", [])
        lang = state.get("language") or getattr(settings, "llm_language", "vi")

        if not passages:
            msg = (
                "Không tìm thấy đoạn trích phù hợp trong thư viện tài liệu đã đánh chỉ mục. "
                "Vui lòng nạp thêm bài báo ArXiv hoặc tải PDF lên."
                if (lang or "").lower().startswith("vi")
                else "No relevant passages were found in the indexed research papers. Please ingest relevant ArXiv papers first."
            )
            state["draft_answer"] = msg
            yield {"type": "token", "text": msg}
            return

        system_prompt = get_synthesis_system_prompt(lang)
        answer_parts: List[str] = []
        stream_error: Optional[str] = None
        if self.llm.is_configured:
            t0 = time.perf_counter()
            first_token_at: Optional[float] = None
            try:
                for kind, text in self.llm.stream(
                    prompt_override or self.build_synthesis_prompt(question, passages, history=state.get("history")),
                    temperature=0.1,
                    system=system_prompt,
                ):
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                        state["ttft_ms"] = round((first_token_at - t0) * 1000)
                    if kind == "token":
                        answer_parts.append(text)
                    yield {"type": kind, "text": text}
            except Exception as exc:
                stream_error = str(exc)
                state["is_partial"] = bool(answer_parts)
                yield {"type": "error", "message": f"Stream interrupted: {stream_error}"}

            state["llm_ms"] = round((time.perf_counter() - t0) * 1000)

            answer = "".join(answer_parts).strip()
            if answer:
                state["draft_answer"] = answer
                return
            reason = stream_error or self.llm.last_error or "the model returned an empty answer"
        else:
            reason = "no LLM is configured"

        fallback = self.build_extractive_answer(
            question, passages, state.get("related_papers_from_graph", []), language=lang
        )
        state["draft_answer"] = fallback
        yield {
            "type": "fallback",
            "message": f"LLM unavailable ({reason}). Showing extractive synthesis instead.",
            "text": fallback,
        }

    def verify_grounding(self, state: ResearchAgentState) -> ResearchAgentState:
        """
        Node 4 (Hallucination & Citation Guard): Verify that cited paper IDs in the answer
        exist in the retrieved context and compute a grounding confidence score.
        """
        answer = state.get("draft_answer", "")
        passages = state.get("retrieved_passages", [])
        if not passages:
            state["is_grounded"] = False
            state["grounding_score"] = 0.0
            state["verification_notes"] = "No retrieved context available."
            return state

        valid_paper_ids = {p.chunk.paper_id for p in passages}
        valid_normalized = {normalize_arxiv_citation_id(pid) for pid in valid_paper_ids} | valid_paper_ids

        cited_brackets = extract_citation_ids(answer, valid_ids=valid_paper_ids)

        if not cited_brackets:
            state["is_grounded"] = False
            state["grounding_score"] = 0.0
            state["verification_notes"] = "Answer did not include explicit inline citation tags."
            return state

        verified_citations = [
            cid for cid in cited_brackets
            if cid in valid_paper_ids or normalize_arxiv_citation_id(cid) in valid_normalized
        ]
        id_score = len(verified_citations) / len(cited_brackets)

        # Lexical & technical-term evidence support check (cross-lingual safe for VI answers over EN sources)
        context_text = " ".join(
            f"{p.chunk.paper_title} {p.chunk.section_title} {p.chunk.content}".lower()
            for p in passages
        )
        context_tokens = set(re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", context_text))
        context_words = set(re.findall(r"\b\w{4,}\b", context_text))

        # Remove citation brackets before measuring lexical support so citation tags alone cannot fake overlap
        answer_without_tags = strip_citation_spans(answer)
        answer_words = set(re.findall(r"\b\w{4,}\b", answer_without_tags.lower()))
        lexical_overlap = len(answer_words & context_words) / max(1, len(answer_words)) if answer_words else 1.0

        # For cross-lingual answers (e.g. Vietnamese prose citing English papers), compare preserved
        # ASCII technical terms / acronyms / numbers in the answer against the English source tokens.
        ascii_answer_terms = {
            tok for tok in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", answer_without_tags.lower())
            if len(tok) >= 3 or any(ch.isdigit() for ch in tok)
        }
        has_non_ascii = any(ord(ch) > 127 for ch in answer_without_tags)
        lang = (state.get("language") or "vi").lower()
        is_cross_lingual = has_non_ascii or not lang.startswith("en")

        if is_cross_lingual and ascii_answer_terms:
            tech_overlap = len(ascii_answer_terms & context_tokens) / len(ascii_answer_terms)
            effective_overlap = max(lexical_overlap, tech_overlap)
        else:
            effective_overlap = lexical_overlap

        min_overlap = 0.20 if is_cross_lingual else 0.25
        score = 0.7 * id_score + 0.3 * min(1.0, effective_overlap * 2.0)
        state["grounding_score"] = round(score, 2)
        state["is_grounded"] = id_score >= 0.8 and effective_overlap >= min_overlap
        state["verification_notes"] = (
            f"Verified {len(verified_citations)}/{len(cited_brackets)} citations "
            f"(evidence overlap: {round(effective_overlap * 100)}%)."
        )
        return state
