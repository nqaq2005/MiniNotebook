"""Retrieval and synthesis query mixin for LightRAGEngine."""

import asyncio
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple, cast

from src.agent.nodes import AgentNodes, LLMClient, normalize_chat_history
from src.agent.state import ResearchAgentState
from src.agent.workflow import passage_to_dict
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import tokenize_scientific_text
from src.models.schemas import ChatTurn, RetrievedPassage, SectionChunk, SynthesisResponse
from src.rag_engines.loop_runner import (
    _ACTIVE_LLM_CLIENT,
    _CHUNK_ID_MARKER_RE,
    _CHUNK_SECTION_SPLIT_RE,
    _EMBED_IS_QUERY,
    _SOURCE_TAG_LINE_RE,
    VALID_LIGHTRAG_MODES,
    _AsyncLoopRunner,
    _QueryParamShim,
)
from src.rag_engines.sidecar_store import ChunkSidecarStore
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class LightRAGQueryMixin:
    """Mixin implementing LightRAG retrieval, passage reconstruction, and streaming synthesis."""

    if TYPE_CHECKING:
        _loop_runner: _AsyncLoopRunner
        _embed_role_lock: threading.Lock
        _active_query_count: int
        _pending_query_texts: Dict[str, int]
        _lock: threading.RLock
        _sidecar: ChunkSidecarStore
        citation_graph: CitationGraphStore
        llm_client: LLMClient
        @property
        def chunks_by_id(self) -> Dict[str, SectionChunk]: ...
        @chunks_by_id.setter
        def chunks_by_id(self, value: Dict[str, SectionChunk]) -> None: ...
        @property
        def parents_by_id(self) -> Dict[str, str]: ...
        @parents_by_id.setter
        def parents_by_id(self, value: Dict[str, str]) -> None: ...
        @property
        def reranker(self) -> CrossEncoderReranker: ...
        @reranker.setter
        def reranker(self, value: Optional[CrossEncoderReranker]) -> None: ...

        async def _ensure_backends_async(self) -> Any: ...
        def _register_query_texts(self, texts: Sequence[str]) -> List[str]: ...
        def _unregister_query_texts(self, texts: Sequence[str]) -> None: ...

    @staticmethod
    def _resolve_query_mode(mode: Optional[str]) -> str:
        cand = (mode or settings.lightrag_query_mode or "hybrid").strip().lower()
        if cand in VALID_LIGHTRAG_MODES:
            return cand
        fallback = (settings.lightrag_query_mode or "hybrid").strip().lower()
        return fallback if fallback in VALID_LIGHTRAG_MODES else "hybrid"

    @staticmethod
    def _build_query_param(mode: str, top_k: int) -> Any:
        try:
            from lightrag import QueryParam
            try:
                return QueryParam(mode=cast(Any, mode), only_need_context=True, top_k=top_k)
            except TypeError:
                return QueryParam(mode=cast(Any, mode), only_need_context=True)
        except ImportError:
            return _QueryParamShim(mode=mode, only_need_context=True, top_k=top_k)

    async def _query_raw_contexts_async(self, sub_queries: List[str], active_mode: str) -> List[str]:
        lr = await self._ensure_backends_async()
        if lr is None:
            raise RuntimeError("Configured LightRAG instance is unavailable.")
        param = self._build_query_param(active_mode, top_k=settings.initial_top_k)
        raw_contexts: List[str] = []
        for sq in sub_queries:
            q_tok = _EMBED_IS_QUERY.set(True)
            with self._embed_role_lock:
                self._active_query_count += 1
            registered = self._register_query_texts([sq])
            try:
                if hasattr(lr, "aquery"):
                    res = await lr.aquery(sq, param=param)
                elif hasattr(lr, "query"):
                    res = await asyncio.to_thread(lr.query, sq, param=param)
                else:
                    raise RuntimeError("Configured LightRAG instance does not expose 'aquery' or 'query'.")
                if isinstance(res, str) and res.strip():
                    raw_contexts.append(res.strip())
                elif isinstance(res, dict) and res.get("context"):
                    raw_contexts.append(str(res["context"]).strip())
            except Exception as exc:
                logger.warning("LightRAG query failed for sub-query '%s': %s", sq, exc)
            finally:
                self._unregister_query_texts(registered)
                with self._embed_role_lock:
                    self._active_query_count = max(0, self._active_query_count - 1)
                    if self._active_query_count == 0:
                        self._pending_query_texts.clear()
                _EMBED_IS_QUERY.reset(q_tok)
        return raw_contexts

    @staticmethod
    def _distill_kg_context(raw_contexts: List[str], max_chars: int = 2200) -> str:
        blocks: List[str] = []
        for ctx in raw_contexts:
            head = _CHUNK_SECTION_SPLIT_RE.split(ctx, maxsplit=1)[0]
            cleaned = _SOURCE_TAG_LINE_RE.sub("", "\n".join(ln for ln in head.splitlines() if "[SOURCE_TAG:" not in ln)).strip()
            if cleaned and cleaned not in blocks:
                blocks.append(cleaned)
        merged = "\n\n".join(blocks).strip()
        return AgentNodes._compact(merged, max_chars) if merged else ""

    def _reconstruct_passages_and_kg(
        self,
        question: str,
        sub_queries: List[str],
        raw_contexts: List[str],
        paper_id_filter: Optional[str] = None,
        rerank_query: Optional[str] = None,
    ) -> Tuple[List[RetrievedPassage], List[str], str]:
        combined_raw = "\n\n".join(raw_contexts)
        kg_context = "" if paper_id_filter else self._distill_kg_context(raw_contexts)
        chunks_snapshot, parents_snapshot = self._sidecar.snapshot()
        if not chunks_snapshot:
            return [], [], kg_context

        children_by_parent: Dict[str, List[str]] = {}
        for cid, ch in chunks_snapshot.items():
            if ch.parent_id:
                children_by_parent.setdefault(ch.parent_id, []).append(cid)

        matched_ids: List[str] = []
        seen = set()
        for m in _CHUNK_ID_MARKER_RE.finditer(combined_raw):
            raw_id = m.group(1).strip()
            candidate_ids = [raw_id] if raw_id in chunks_snapshot else children_by_parent.get(raw_id, [])
            for cid in candidate_ids:
                if cid in chunks_snapshot and cid not in seen:
                    if paper_id_filter and chunks_snapshot[cid].paper_id != paper_id_filter:
                        continue
                    seen.add(cid)
                    matched_ids.append(cid)

        active_rerank_query = rerank_query or question
        explicit = [
            RetrievedPassage(chunk=chunks_snapshot[cid], retrieval_score=0.0, rerank_score=0.0)
            for cid in matched_ids
        ]
        if explicit:
            explicit = self.reranker.rerank(query=active_rerank_query, passages=explicit, top_k=max(len(explicit), settings.rerank_top_k))
            for p in explicit:
                base_s = min(1.0, max(0.0, float(p.rerank_score)))
                p.rerank_score = min(1.0, base_s + 0.15 * (1.0 - base_s))

        def _logical_key(ch: SectionChunk) -> str:
            return ch.parent_id if (ch.parent_id and ch.parent_id in parents_snapshot) else ch.chunk_id

        logical_keys = {_logical_key(p.chunk) for p in explicit}
        target_k = min(max(1, settings.llm_max_context_passages), max(settings.rerank_top_k, len(logical_keys)))
        merged: Dict[str, RetrievedPassage] = {p.chunk.chunk_id: p for p in explicit}
        if len(logical_keys) < settings.rerank_top_k:
            remaining = [
                c for cid, c in chunks_snapshot.items()
                if cid not in merged and _logical_key(c) not in logical_keys and (not paper_id_filter or c.paper_id == paper_id_filter)
            ]
            if remaining:
                q_toks = set(tokenize_scientific_text(" ".join([active_rerank_query] + sub_queries + ([kg_context[:600]] if kg_context else []))))
                scored = sorted(
                    ((len(q_toks & set(tokenize_scientific_text(f"{c.paper_title} {c.section_title} {c.content}"))) / max(1, len(q_toks)), c) for c in remaining),
                    key=lambda pair: pair[0], reverse=True,
                )
                shortlist = [RetrievedPassage(chunk=c, retrieval_score=ov, rerank_score=ov) for ov, c in scored[: max(settings.initial_top_k * 2, 30)]]
                for p in self.reranker.rerank(query=active_rerank_query, passages=shortlist, top_k=max(settings.rerank_top_k * 3, target_k * 3)):
                    if len(logical_keys) >= target_k:
                        break
                    lkey = _logical_key(p.chunk)
                    if lkey in logical_keys:
                        continue
                    merged[p.chunk.chunk_id] = p
                    logical_keys.add(lkey)

        ranked = sorted(merged.values(), key=lambda p: p.rerank_score, reverse=True)
        final: List[RetrievedPassage] = []
        seen_parents = set()
        max_passages = max(1, settings.llm_max_context_passages)
        for p in ranked:
            if len(final) >= max_passages:
                break
            pid = p.chunk.parent_id
            if pid and pid in parents_snapshot:
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                parent_txt = parents_snapshot[pid]
                sibling_pages = sorted(
                    {
                        pg
                        for scid in children_by_parent.get(pid, [])
                        if scid in chunks_snapshot
                        for pg in chunks_snapshot[scid].page_numbers
                    }
                ) or p.chunk.page_numbers
                expanded_chunk = p.chunk.model_copy(
                    update={
                        "content": parent_txt,
                        "page_numbers": sibling_pages,
                        "token_estimate": max(1, len(parent_txt) // 4),
                    }
                )
                final.append(RetrievedPassage(chunk=expanded_chunk, retrieval_score=p.retrieval_score, rerank_score=p.rerank_score))
            else:
                final.append(p)
        return final, self.citation_graph.get_related_papers(list({p.chunk.paper_id for p in final})), kg_context

    def _retrieve_stage1(self, state: ResearchAgentState, active_mode: str, active_llm: LLMClient) -> Tuple[ResearchAgentState, str]:
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        state = nodes.decompose_query(state)
        sub_queries = state.get("sub_queries") or [state["question"]]
        rerank_query = state.get("contextual_query") or state["question"]

        async def _query_with_llm() -> List[str]:
            tok = _ACTIVE_LLM_CLIENT.set(active_llm)
            try:
                return await self._query_raw_contexts_async(sub_queries=sub_queries, active_mode=active_mode)
            finally:
                _ACTIVE_LLM_CLIENT.reset(tok)

        raw_contexts = self._loop_runner.run(_query_with_llm())
        passages, related, kg_context = self._reconstruct_passages_and_kg(
            question=state["question"],
            sub_queries=sub_queries,
            raw_contexts=raw_contexts,
            paper_id_filter=state.get("paper_id_filter"),
            rerank_query=rerank_query,
        )
        state["retrieved_passages"] = passages
        state["related_papers_from_graph"] = related
        return state, kg_context

    @staticmethod
    def _build_lightrag_synthesis_prompt(
        question: str,
        passages: List[RetrievedPassage],
        kg_context: str,
        history: Optional[Sequence[ChatTurn]] = None,
    ) -> str:
        limit = settings.llm_context_chars_per_passage
        ctx_str = "\n\n---\n\n".join(
            f"Source {i} {p.citation_tag} (Title: {p.chunk.paper_title}):\n{AgentNodes._compact(p.chunk.content, limit)}"
            for i, p in enumerate(passages, start=1)
        )
        kg_sec = (
            f"\n\nKnowledge Graph Context (Entity & Relationship structure — use to connect concepts, "
            f"and ALWAYS cite the exact [paper_id: Section, p.X] tags from Context Passages above):\n{kg_context}"
            if kg_context else ""
        )
        history_block = AgentNodes.format_history_block(history)
        history_sec = f"\n\n{history_block}" if history_block else ""
        return f"Context Passages:\n{ctx_str}{kg_sec}{history_sec}\n\nUser Question: {question}\n\nSynthesized Literature Review Answer:"

    def run(
        self,
        question: str,
        language: str = "vi",
        paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
        history: Optional[Sequence[Any]] = None,
    ) -> SynthesisResponse:
        active_llm = llm_client or self.llm_client
        lang = language or getattr(settings, "llm_language", "vi")
        norm_history = normalize_chat_history(history)
        state: ResearchAgentState = {
            "question": question,
            "language": lang,
            "paper_id_filter": paper_id_filter,
            "history": norm_history,
        }
        state, kg_context = self._retrieve_stage1(state, active_mode=self._resolve_query_mode(mode), active_llm=active_llm)
        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        prompt = self._build_lightrag_synthesis_prompt(question, state.get("retrieved_passages", []), kg_context, history=norm_history)
        state = nodes.synthesize_answer(state, prompt_override=prompt)
        state = nodes.verify_grounding(state)
        return SynthesisResponse(
            question=question,
            sub_queries=state.get("sub_queries", [question]),
            answer=state.get("draft_answer", ""),
            citations=state.get("retrieved_passages", []),
            related_papers_from_graph=state.get("related_papers_from_graph", []),
            is_grounded=state.get("is_grounded", False),
        )

    def run_stream(
        self,
        question: str,
        language: str = "vi",
        paper_id_filter: Optional[str] = None,
        mode: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
        history: Optional[Sequence[Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        t_start = time.perf_counter()
        active_llm = llm_client or self.llm_client
        active_mode = self._resolve_query_mode(mode)
        lang = language or getattr(settings, "llm_language", "vi")
        norm_history = normalize_chat_history(history)
        state: ResearchAgentState = {
            "question": question,
            "language": lang,
            "paper_id_filter": paper_id_filter,
            "history": norm_history,
        }

        yield {"type": "status", "stage": "retrieval", "message": f"Searching Knowledge Graph & sources (LightRAG {active_mode})..."}
        state, kg_context = self._retrieve_stage1(state, active_mode=active_mode, active_llm=active_llm)
        retrieval_ms = round((time.perf_counter() - t_start) * 1000)
        passages = state.get("retrieved_passages", [])

        yield {
            "type": "sources",
            "sub_queries": state.get("sub_queries", [question]),
            "citations": [passage_to_dict(p) for p in passages],
            "related_papers_from_graph": state.get("related_papers_from_graph", []),
            "retrieval_ms": retrieval_ms,
        }
        yield {"type": "status", "stage": "generation", "message": "Waiting for the model's first token..."}

        nodes = AgentNodes(retriever=cast(Any, None), llm_client=active_llm)
        prompt = self._build_lightrag_synthesis_prompt(question, passages, kg_context, history=norm_history)
        yield from nodes.synthesize_answer_stream(state, prompt_override=prompt)
        state = nodes.verify_grounding(state)
        yield {
            "type": "done",
            "answer": state.get("draft_answer", ""),
            "is_grounded": state.get("is_grounded", False),
            "grounding_score": state.get("grounding_score", 0.0),
            "is_partial": state.get("is_partial", False),
            "timings": {
                "retrieval_ms": retrieval_ms,
                "ttft_ms": state.get("ttft_ms"),
                "llm_ms": state.get("llm_ms"),
                "total_ms": round((time.perf_counter() - t_start) * 1000),
            },
        }
