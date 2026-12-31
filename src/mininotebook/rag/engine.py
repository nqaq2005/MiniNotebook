"""Lớp bọc duy nhất quanh LightRAG (mọi import lightrag chỉ nằm trong module này)."""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.config_store import StorageAnchor, publish_anchor, read_anchor
from lightrag.exceptions import ConfigurationIdentityError
from lightrag.kg.anchor_lock import anchor_bind_lock
from lightrag.query_validation import meets_min_rag_query_weight
from lightrag.utils import EmbeddingFunc, Tokenizer

from mininotebook.config import Settings
from mininotebook.models.embeddings import make_gemini_embed_fn
from mininotebook.models.llm import make_lightrag_llm_fn
from mininotebook.schemas import (
    CHUNK_DELIMITER,
    DocumentChunk,
    EntityItem,
    NotebookGraphData,
    QueryMode,
    RelationItem,
    RetrievalData,
    RetrievedChunk,
    normalize_text,
    validate_notebook_id,
)

EMBEDDING_MAX_TOKEN_SIZE = 8192
logger = logging.getLogger(__name__)


class QuotaExhaustedError(RuntimeError):
    """Gemini API từ chối do vượt hạn mức (429 RESOURCE_EXHAUSTED) sau khi đã retry."""


def _workspace_has_persisted_data(ws_dir: Path) -> bool:
    """Kiểm tra thư mục workspace có chứa bất kỳ tệp dữ liệu/snapshot thực tế nào không."""
    if not ws_dir.is_dir():
        return False
    for entry in ws_dir.iterdir():
        if entry.name.startswith(".") and entry.name.endswith(".lock"):
            continue
        return True
    return False


class SimpleCharTokenizer:
    """Tokenizer offline đơn giản (thread-safe, copy.deepcopy-safe) cho unit test."""

    def encode(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(tok) for tok in tokens)

    def __deepcopy__(self, memo: dict[int, Any]) -> SimpleCharTokenizer:
        return self


def _coerce_tokenizer(tokenizer: Any | None) -> Tokenizer | None:
    if tokenizer is None:
        return None
    if isinstance(tokenizer, Tokenizer):
        return tokenizer
    return Tokenizer(model_name="custom-offline", tokenizer=tokenizer)


def _status_str(raw_status: Any) -> str:
    if raw_status is None:
        return ""
    return str(raw_status.value if hasattr(raw_status, "value") else raw_status)


def _clean_graph_field(value: Any, *, sep: str = "\n") -> str:
    """Tách chuỗi ghép <SEP> của LightRAG, bỏ trùng và giữ nguyên thứ tự."""
    raw = str(value or "")
    if not raw:
        return ""
    seen: set[str] = set()
    parts: list[str] = []
    for seg in raw.split("<SEP>"):
        cleaned = seg.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            parts.append(cleaned)
    return sep.join(parts)


def _safe_weight(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


class LightRAGEngine:
    """Quản lý vòng đời các instance LightRAG theo từng notebook_id."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm_func: Callable[..., Awaitable[str]] | None = None,
        embed_func: Callable[..., Awaitable[np.ndarray]] | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.settings = settings
        self._llm_func = llm_func or make_lightrag_llm_fn(settings)
        self._embed_func = embed_func or make_gemini_embed_fn(settings)
        self._tokenizer = tokenizer
        self._instances: dict[str, LightRAG] = {}
        self._init_lock = asyncio.Lock()

    async def get_or_create(self, notebook_id: str) -> LightRAG:
        """Lấy instance LightRAG đã cache hoặc khởi tạo mới cho workspace notebook_id."""
        validate_notebook_id(notebook_id)

        async with self._init_lock:
            existing = self._instances.get(notebook_id)
            if existing is not None:
                return existing

            self.settings.lightrag_dir.mkdir(parents=True, exist_ok=True)
            ws_dir = self.settings.lightrag_dir / notebook_id
            if not _workspace_has_persisted_data(ws_dir):
                await self._unregister_anchor_member(notebook_id)

            embedding_wrapper = EmbeddingFunc(
                embedding_dim=self.settings.embedding_dim,
                func=self._embed_func,
                model_name=self.settings.embedding_model,
                max_token_size=EMBEDDING_MAX_TOKEN_SIZE,
                supports_asymmetric=True,
            )

            rag_kwargs: dict[str, Any] = {
                "working_dir": str(self.settings.lightrag_dir),
                "workspace": notebook_id,
                "llm_model_func": self._llm_func,
                "llm_model_name": self.settings.extract_llm_model,
                "embedding_func": embedding_wrapper,
                "addon_params": {"language": self.settings.summary_language},
                "entity_extract_max_gleaning": self.settings.entity_extract_max_gleaning,
                "llm_model_max_async": self.settings.llm_max_async,
                "embedding_func_max_async": self.settings.embedding_max_async,
                "embedding_batch_num": self.settings.embedding_batch_size,
                "default_embedding_timeout": self.settings.embedding_timeout_sec,
                "default_llm_timeout": self.settings.llm_timeout_sec,
                "cosine_better_than_threshold": self.settings.cosine_threshold,
            }
            coerced_tok = _coerce_tokenizer(self._tokenizer)
            if coerced_tok is not None:
                rag_kwargs["tokenizer"] = coerced_tok

            rag = LightRAG(**rag_kwargs)
            await rag.initialize_storages()
            self._instances[notebook_id] = rag
            return rag

    async def insert_chunks(
        self,
        notebook_id: str,
        doc_id: str,
        file_path_label: str,
        chunks: Sequence[DocumentChunk | str],
    ) -> None:
        """Nạp danh sách chunk bằng split_by_character và kiểm tra doc_status=processed."""
        texts = [c.text if isinstance(c, DocumentChunk) else str(c) for c in chunks]
        texts = [t for t in texts if t.strip()]
        if not texts:
            raise ValueError(f"Không có chunk nào để nạp cho tài liệu {doc_id!r}.")
        if not file_path_label.strip():
            raise ValueError("file_path_label phải khác rỗng và duy nhất cho mỗi tài liệu.")

        joined_text = CHUNK_DELIMITER.join(texts)
        rag = await self.get_or_create(notebook_id)
        await rag.ainsert(
            joined_text,
            split_by_character=CHUNK_DELIMITER,
            split_by_character_only=False,
            ids=doc_id,
            file_paths=file_path_label,
        )

        # LightRAG không ném lỗi khi embedding thất bại; phải kiểm tra aget_docs_by_ids.
        docs = await rag.aget_docs_by_ids([doc_id])
        doc_info = docs.get(doc_id)
        raw_status = (
            doc_info.get("status")
            if isinstance(doc_info, dict)
            else getattr(doc_info, "status", None)
        )
        status = _status_str(raw_status)
        if status != "processed":
            err = (
                doc_info.get("error_msg")
                if isinstance(doc_info, dict)
                else getattr(doc_info, "error_msg", None)
            )
            err_text = str(err or "")
            if "429" in err_text or "resource_exhausted" in err_text.lower() or "quota" in err_text.lower():
                raise QuotaExhaustedError(
                    "Vượt hạn mức gọi Gemini API (429 RESOURCE_EXHAUSTED) trong lúc nạp tài liệu. "
                    "Các chunk đã trích xuất đã được lưu vào cache; hãy chờ khoảng 1 phút rồi tải tệp lên lại."
                )
            raise RuntimeError(
                f"LightRAG nạp tài liệu {doc_id!r} không hoàn tất "
                f"(status={status!r}, error={err!r})."
            )

    async def has_documents(self, notebook_id: str) -> bool:
        """Kiểm tra notebook có ít nhất một tài liệu ở trạng thái processed hay không."""
        validate_notebook_id(notebook_id)
        status_file = self.settings.lightrag_dir / notebook_id / "kv_store_doc_status.json"
        if notebook_id not in self._instances and not status_file.exists():
            return False

        rag = await self.get_or_create(notebook_id)
        counts = await rag.doc_status.get_status_counts()
        return any(_status_str(k) == "processed" and int(v) > 0 for k, v in counts.items())

    async def query_data(
        self,
        notebook_id: str,
        query: str,
        mode: QueryMode = "mix",
    ) -> RetrievalData:
        """Truy xuất entities, relationships và chunks bằng aquery_data (không sinh câu trả lời)."""
        clean_q = normalize_text(query).strip()
        if not clean_q or not any(ch.isalnum() for ch in clean_q):
            return RetrievalData(mode=mode)
        if not meets_min_rag_query_weight(clean_q):
            if len(clean_q) >= 2:
                clean_q = f"{clean_q}?"
            else:
                return RetrievalData(mode=mode)

        rag = await self.get_or_create(notebook_id)
        raw = await rag.aquery_data(
            clean_q,
            param=QueryParam(mode=mode, enable_rerank=False),
        )
        data = (raw or {}).get("data") or {}

        entities = [
            EntityItem(
                name=str(item.get("entity_name") or ""),
                entity_type=str(item.get("entity_type") or "UNKNOWN"),
                description=str(item.get("description") or ""),
                file_path=str(item.get("file_path") or ""),
            )
            for item in data.get("entities") or []
            if isinstance(item, dict) and item.get("entity_name")
        ]

        relationships = [
            RelationItem(
                source=str(item.get("src_id") or ""),
                target=str(item.get("tgt_id") or ""),
                description=str(item.get("description") or ""),
                keywords=str(item.get("keywords") or ""),
                weight=float(item.get("weight") or 1.0),
                file_path=str(item.get("file_path") or ""),
            )
            for item in data.get("relationships") or []
            if isinstance(item, dict) and (item.get("src_id") or item.get("tgt_id"))
        ]

        chunks = [
            RetrievedChunk(
                chunk_id=str(item.get("chunk_id") or ""),
                content=str(item.get("content") or ""),
                file_path=str(item.get("file_path") or ""),
            )
            for item in data.get("chunks") or []
            if isinstance(item, dict) and str(item.get("content") or "").strip()
        ]

        return RetrievalData(
            mode=mode,
            entities=entities,
            relationships=relationships,
            chunks=chunks,
        )

    async def get_notebook_graph(
        self,
        notebook_id: str,
        *,
        limit: int = 150,
    ) -> NotebookGraphData:
        """Đọc đồ thị tri thức toàn bộ notebook trực tiếp từ storage LightRAG (không tạo workspace rỗng)."""
        validate_notebook_id(notebook_id)
        capped_limit = max(1, min(int(limit), 500))
        graph_file = (
            self.settings.lightrag_dir / notebook_id / "graph_chunk_entity_relation.graphml"
        )
        if notebook_id not in self._instances and not graph_file.exists():
            return NotebookGraphData(notebook_id=notebook_id)

        rag = await self.get_or_create(notebook_id)
        raw_nodes = await rag.chunk_entity_relation_graph.get_all_nodes()
        raw_edges = await rag.chunk_entity_relation_graph.get_all_edges()

        degree: dict[str, int] = {}
        relationships: list[RelationItem] = []
        for edge in raw_edges or []:
            if not isinstance(edge, dict):
                continue
            src = str(edge.get("source") or edge.get("src_id") or "").strip()
            tgt = str(edge.get("target") or edge.get("tgt_id") or "").strip()
            if not src and not tgt:
                continue
            if src:
                degree[src] = degree.get(src, 0) + 1
            if tgt:
                degree[tgt] = degree.get(tgt, 0) + 1
            relationships.append(
                RelationItem(
                    source=src,
                    target=tgt,
                    description=_clean_graph_field(edge.get("description"), sep="\n"),
                    keywords=_clean_graph_field(edge.get("keywords"), sep=", "),
                    weight=_safe_weight(edge.get("weight", 1.0)),
                    file_path=_clean_graph_field(edge.get("file_path"), sep=", "),
                )
            )

        entities: list[EntityItem] = []
        for node in raw_nodes or []:
            if not isinstance(node, dict):
                continue
            name = str(node.get("id") or node.get("entity_id") or "").strip()
            if not name:
                continue
            entities.append(
                EntityItem(
                    name=name,
                    entity_type=str(node.get("entity_type") or "UNKNOWN").strip() or "UNKNOWN",
                    description=_clean_graph_field(node.get("description"), sep="\n"),
                    file_path=_clean_graph_field(node.get("file_path"), sep=", "),
                )
            )

        entities.sort(key=lambda e: (-degree.get(e.name, 0), e.name.lower()))
        relationships.sort(
            key=lambda r: (
                -r.weight,
                -(degree.get(r.source, 0) + degree.get(r.target, 0)),
                r.source.lower(),
                r.target.lower(),
            )
        )

        total_entities = len(entities)
        total_relationships = len(relationships)
        return NotebookGraphData(
            notebook_id=notebook_id,
            entities=entities[:capped_limit],
            relationships=relationships[:capped_limit],
            total_entities=total_entities,
            total_relationships=total_relationships,
            truncated=(total_entities > capped_limit or total_relationships > capped_limit),
        )

    async def delete_document(
        self,
        notebook_id: str,
        doc_id: str,
        *,
        allow_not_found: bool = False,
    ) -> None:
        """Xóa một tài liệu khỏi đồ thị và vector store của LightRAG."""
        rag = await self.get_or_create(notebook_id)
        res = await rag.adelete_by_doc_id(doc_id)
        status = _status_str(getattr(res, "status", ""))
        allowed = {"success", "not_found"} if allow_not_found else {"success"}
        if status not in allowed:
            msg = getattr(res, "message", str(res))
            raise RuntimeError(f"Xóa tài liệu {doc_id!r} thất bại (status={status!r}): {msg}")

    async def _unregister_anchor_member(self, notebook_id: str) -> None:
        """Gỡ notebook_id khỏi danh sách members của config_storage_anchor.json (giữ file anchor)."""
        if not self.settings.lightrag_dir.is_dir():
            return
        wd = str(self.settings.lightrag_dir)
        async with anchor_bind_lock(wd):
            try:
                anchor = read_anchor(wd)
            except ConfigurationIdentityError as exc:
                logger.warning(
                    "Không đọc được config_storage_anchor.json khi gỡ %s: %s",
                    notebook_id,
                    exc,
                )
                return
            if anchor is None or anchor.members is None or notebook_id not in anchor.members:
                return
            remaining = tuple(m for m in anchor.members if m != notebook_id)
            updated = StorageAnchor(
                backend=anchor.backend,
                storage_uuid=anchor.storage_uuid,
                members=remaining,
            )
            publish_anchor(wd, updated, replace=True)

    async def delete_notebook(self, notebook_id: str) -> None:
        """Đóng storage, xóa thư mục workspace và gỡ tên workspace khỏi members của anchor."""
        validate_notebook_id(notebook_id)
        async with self._init_lock:
            rag = self._instances.pop(notebook_id, None)
            if rag is not None:
                await rag.finalize_storages()

            ws_dir = self.settings.lightrag_dir / notebook_id
            if ws_dir.exists():
                shutil.rmtree(ws_dir)

            await self._unregister_anchor_member(notebook_id)

    async def close(self) -> None:
        """Đóng toàn bộ instance LightRAG đang giữ trong RAM."""
        async with self._init_lock:
            instances = list(self._instances.values())
            self._instances.clear()
            for rag in instances:
                await rag.finalize_storages()
