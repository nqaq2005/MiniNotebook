"""Luồng hỏi đáp RAG: kiểm tra rỗng, viết lại câu hỏi, aquery_data, stream Gemini & trích dẫn."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

from mininotebook.config import Settings
from mininotebook.models.llm import generate_text, stream_text
from mininotebook.rag.citations import (
    build_sources,
    could_still_be_not_found_prefix,
    is_not_found_response,
    reconcile_citations,
)
from mininotebook.rag.engine import LightRAGEngine
from mininotebook.rag.prompts import (
    ANSWER_SYSTEM_PROMPT,
    EMPTY_NOTEBOOK_MESSAGE,
    NO_RELEVANT_CHUNKS_MESSAGE,
    NOT_FOUND_ABSTAIN_MESSAGE,
    REWRITE_SYSTEM_PROMPT,
    build_answer_prompt,
    build_rewrite_prompt,
)
from mininotebook.schemas import (
    ChatHistoryTurn,
    GraphContext,
    QueryMode,
    QueryResult,
    StreamEvent,
    normalize_text,
    validate_notebook_id,
    validate_question,
)
from mininotebook.storage import (
    ChatHistoryRepository,
    DocumentRepository,
    NotebookNotFoundError,
    NotebookRepository,
)

RewriteFn = Callable[[str, str], Awaitable[str]]
AnswerStreamFn = Callable[[str, str], AsyncIterator[str]]


class QueryService:
    """Điều phối toàn bộ pipeline hỏi đáp của MiniNotebook v2."""

    def __init__(
        self,
        settings: Settings,
        engine: LightRAGEngine,
        *,
        notebook_repo: NotebookRepository | None = None,
        doc_repo: DocumentRepository | None = None,
        chat_repo: ChatHistoryRepository | None = None,
        resolve_filename: Callable[[str], str | None] | None = None,
        has_documents_fn: Callable[[str], Awaitable[bool]] | None = None,
        rewrite_llm_fn: RewriteFn | None = None,
        answer_stream_fn: AnswerStreamFn | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self._notebook_repo = notebook_repo
        self._doc_repo = doc_repo
        self._chat_repo = chat_repo
        self._resolve_filename = resolve_filename
        self._has_documents_fn = has_documents_fn
        self._rewrite_llm_fn = rewrite_llm_fn or self._default_rewrite
        self._custom_answer_stream_fn = answer_stream_fn
        self._answer_stream_fn = answer_stream_fn or self._default_stream

    async def _persist_turn_if_configured(
        self,
        notebook_id: str,
        result: QueryResult,
    ) -> QueryResult:
        if self._chat_repo is None:
            return result
        saved = await self._chat_repo.add_turn(
            notebook_id=notebook_id,
            question=result.question,
            rewritten_question=result.rewritten_question,
            answer=result.answer,
            mode=result.mode,
            citations=result.citations,
            sources=result.sources,
            graph=result.graph,
            abstained=result.abstained,
        )
        return result.model_copy(update={"turn_id": saved.turn_id})

    async def clear_history(self, notebook_id: str) -> int:
        """Xóa toàn bộ lịch sử hỏi đáp của một notebook."""
        validate_notebook_id(notebook_id)
        if self._notebook_repo is not None and not await self._notebook_repo.exists(notebook_id):
            raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")
        if self._chat_repo is None:
            return 0
        return await self._chat_repo.clear_by_notebook(notebook_id)

    async def _default_rewrite(self, prompt: str, system_prompt: str) -> str:
        return await generate_text(
            prompt,
            model=self.settings.extract_llm_model,
            api_key=self.settings.gemini_api_key,
            system_prompt=system_prompt,
            disable_thinking=True,
            temperature=0.0,
        )

    def _default_stream(
        self,
        prompt: str,
        system_prompt: str,
        *,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        return stream_text(
            prompt,
            model=model or self.settings.chat_llm_model,
            api_key=self.settings.gemini_api_key,
            system_prompt=system_prompt,
            disable_thinking=True,
        )

    async def _rewrite_question(
        self,
        question: str,
        history: Sequence[ChatHistoryTurn],
    ) -> str:
        recent = list(history)[-self.settings.history_turns :]
        if not recent:
            return question
        prompt = build_rewrite_prompt(question, recent)
        rewritten = await self._rewrite_llm_fn(prompt, REWRITE_SYSTEM_PROMPT)
        cleaned = normalize_text(rewritten).strip().strip("\"'`")
        # Chỉ lấy dòng đầu nếu model lỡ xuống dòng thừa; fallback nếu quá ngắn/không hợp lệ.
        first_line = next((ln.strip() for ln in cleaned.split("\n") if ln.strip()), "")
        if not first_line:
            return question
        try:
            return validate_question(first_line)
        except ValueError:
            return question

    async def ask_stream(
        self,
        notebook_id: str,
        question: str,
        *,
        mode: QueryMode | None = None,
        chat_model: str | None = None,
        history: Sequence[ChatHistoryTurn] | None = None,
        resolve_filename: Callable[[str], str | None] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Thực thi hỏi đáp và phát chuỗi sự kiện SSE (status, sources, token, done)."""
        clean_question = validate_question(question)
        validate_notebook_id(notebook_id)

        if self._notebook_repo is not None and not await self._notebook_repo.exists(notebook_id):
            raise NotebookNotFoundError(f"Không tìm thấy notebook {notebook_id!r}.")

        effective_mode: QueryMode = mode or self.settings.query_mode

        # 1. Kiểm tra notebook rỗng (không gọi LLM, không ghi chat_turns).
        if self._has_documents_fn is not None:
            has_docs = await self._has_documents_fn(notebook_id)
        elif self._doc_repo is not None:
            has_docs = (await self._doc_repo.count_by_notebook(notebook_id)) > 0
        else:
            has_docs = await self.engine.has_documents(notebook_id)
        if not has_docs:
            result = QueryResult(
                question=clean_question,
                rewritten_question=clean_question,
                answer=EMPTY_NOTEBOOK_MESSAGE,
                mode=effective_mode,
                abstained=True,
            )
            yield StreamEvent(event="token", data={"text": EMPTY_NOTEBOOK_MESSAGE})
            yield StreamEvent(event="done", data=result.model_dump())
            return

        # 2. Viết lại câu hỏi nếu có lịch sử hội thoại.
        effective_history: Sequence[ChatHistoryTurn]
        if history is not None:
            effective_history = history
        elif self._chat_repo is not None and self.settings.history_turns > 0:
            effective_history = await self._chat_repo.list_recent_history_turns(
                notebook_id,
                limit=self.settings.history_turns,
            )
        else:
            effective_history = ()

        rewritten_question = clean_question
        if effective_history and self.settings.history_turns > 0:
            yield StreamEvent(event="status", data={"stage": "rewriting"})
            rewritten_question = await self._rewrite_question(clean_question, effective_history)

        # 3. Truy xuất đồ thị + vector qua LightRAG aquery_data.
        yield StreamEvent(
            event="status",
            data={"stage": "retrieving", "mode": effective_mode},
        )
        retrieval = await self.engine.query_data(
            notebook_id,
            rewritten_question,
            mode=effective_mode,
        )
        graph = GraphContext(
            entities=retrieval.entities,
            relationships=retrieval.relationships,
        )

        # 4. Không có chunk liên quan -> từ chối, không gọi LLM sinh câu trả lời.
        if not retrieval.chunks:
            result = QueryResult(
                question=clean_question,
                rewritten_question=rewritten_question,
                answer=NO_RELEVANT_CHUNKS_MESSAGE,
                mode=effective_mode,
                abstained=True,
                graph=graph,
            )
            result = await self._persist_turn_if_configured(notebook_id, result)
            yield StreamEvent(event="token", data={"text": NO_RELEVANT_CHUNKS_MESSAGE})
            yield StreamEvent(event="done", data=result.model_dump())
            return

        # 5. Đánh nhãn nguồn [S#] và gửi trước xuống client.
        if resolve_filename is not None:
            resolver: Callable[[str], str | None] | None = resolve_filename
        elif self._resolve_filename is not None:
            resolver = self._resolve_filename
        elif self._doc_repo is not None:
            resolver = await self._doc_repo.build_filename_resolver(notebook_id)
        else:
            resolver = None
        sources = build_sources(retrieval.chunks, resolve=resolver)
        yield StreamEvent(
            event="sources",
            data={
                "sources": [s.model_dump() for s in sources],
                "graph": graph.model_dump(),
            },
        )

        # 6. Stream câu trả lời, giữ phần đầu để bắt NOT_FOUND trước khi đẩy ra UI.
        prompt = build_answer_prompt(
            rewritten_question,
            retrieval.entities,
            retrieval.relationships,
            sources,
            retrieval.chunks,
        )
        raw_parts: list[str] = []
        prefix_buf = ""
        buffering = True

        clean_model = (chat_model or "").strip() or None
        if self._answer_stream_fn == self._default_stream:
            answer_iter = self._default_stream(
                prompt,
                ANSWER_SYSTEM_PROMPT,
                model=clean_model,
            )
        else:
            answer_iter = self._answer_stream_fn(prompt, ANSWER_SYSTEM_PROMPT)

        async for chunk in answer_iter:
            if not chunk:
                continue
            raw_parts.append(chunk)
            if buffering:
                prefix_buf += chunk
                if not could_still_be_not_found_prefix(prefix_buf):
                    buffering = False
                    yield StreamEvent(event="token", data={"text": prefix_buf})
            else:
                yield StreamEvent(event="token", data={"text": chunk})

        full_raw = "".join(raw_parts)
        if not full_raw.strip() or is_not_found_response(full_raw):
            result = QueryResult(
                question=clean_question,
                rewritten_question=rewritten_question,
                answer=NOT_FOUND_ABSTAIN_MESSAGE,
                mode=effective_mode,
                abstained=True,
                citations=[],
                sources=[],
                graph=graph,
            )
            result = await self._persist_turn_if_configured(notebook_id, result)
            if buffering:
                yield StreamEvent(event="token", data={"text": NOT_FOUND_ABSTAIN_MESSAGE})
            yield StreamEvent(event="done", data=result.model_dump())
            return

        if buffering and prefix_buf:
            yield StreamEvent(event="token", data={"text": prefix_buf})

        cleaned_answer, cited_sources, updated_sources = reconcile_citations(
            full_raw.strip(),
            sources,
        )
        result = QueryResult(
            question=clean_question,
            rewritten_question=rewritten_question,
            answer=cleaned_answer,
            mode=effective_mode,
            abstained=False,
            citations=cited_sources,
            sources=updated_sources,
            graph=graph,
        )
        result = await self._persist_turn_if_configured(notebook_id, result)
        yield StreamEvent(event="done", data=result.model_dump())

    async def ask(
        self,
        notebook_id: str,
        question: str,
        *,
        mode: QueryMode | None = None,
        chat_model: str | None = None,
        history: Sequence[ChatHistoryTurn] | None = None,
        resolve_filename: Callable[[str], str | None] | None = None,
    ) -> QueryResult:
        """Hàm tiện ích gom stream và trả về QueryResult cuối cùng."""
        final_result: QueryResult | None = None
        async for event in self.ask_stream(
            notebook_id,
            question,
            mode=mode,
            chat_model=chat_model,
            history=history,
            resolve_filename=resolve_filename,
        ):
            if event.event == "done":
                final_result = QueryResult.model_validate(event.data)

        if final_result is None:
            raise RuntimeError("Luồng hỏi đáp kết thúc mà không phát sự kiện done.")
        return final_result
