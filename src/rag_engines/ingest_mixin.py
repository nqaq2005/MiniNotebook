"""Ingestion, re-indexing, rollback, and deletion mixin for LightRAGEngine."""

import asyncio
import importlib.util
import inspect
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Dict, List, Optional, Sequence, Set, Tuple, TypeVar

from src.agent.nodes import LLMClient
from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import EmbedderProtocol
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.arxiv_html_parser import ArxivHTMLParser, is_arxiv_paper_id
from src.ingestion.chunker import SectionAwareChunker
from src.ingestion.pdf_parser import AcademicPDFParser
from src.ingestion.pipeline import cleanup_paper_disk_files, infer_pdf_title, sanitize_local_paper_id
from src.models.schemas import PaperMetadata, SectionChunk
from src.rag_engines.loop_runner import (
    _ACTIVE_LLM_CLIENT,
    _AsyncLoopRunner,
    _content_revision_suffix,
    _doc_status_value,
    _is_delete_ok,
    _LightRAGIndexingError,
)
from src.rag_engines.sidecar_store import (
    ChunkSidecarStore,
    cleanup_html_image_dirs,
    collect_html_image_dirs,
    content_list_to_parent_child_items,
    format_provenance_chunk,
    sanitize_id_token,
)
from src.rag_engines.vlm_client import is_local_ollama

logger = logging.getLogger(__name__)
T = TypeVar("T")


class LightRAGIngestMixin:
    """Mixin implementing PDF/HTML ingestion, re-indexing, rollback, and deletion."""

    if TYPE_CHECKING:
        _lightrag: Optional[Any]
        _rag_anything: Optional[Any]
        _lock: threading.RLock
        _storage_io_lock: threading.RLock
        _embed_role_lock: threading.Lock
        _active_ingest_count: int
        _loop_runner: _AsyncLoopRunner
        _sidecar: ChunkSidecarStore
        working_dir: Path
        embedder: EmbedderProtocol
        citation_graph: CitationGraphStore
        llm_client: LLMClient
        fetcher: ArxivFetcher
        parser: AcademicPDFParser
        html_parser: ArxivHTMLParser
        chunker: SectionAwareChunker
        @property
        def chunks_by_id(self) -> Dict[str, SectionChunk]: ...
        @chunks_by_id.setter
        def chunks_by_id(self, value: Dict[str, SectionChunk]) -> None: ...
        @property
        def parents_by_id(self) -> Dict[str, str]: ...
        @parents_by_id.setter
        def parents_by_id(self, value: Dict[str, str]) -> None: ...
        @property
        def doc_ids_by_paper(self) -> Dict[str, List[str]]: ...
        @doc_ids_by_paper.setter
        def doc_ids_by_paper(self, value: Dict[str, List[str]]) -> None: ...

        async def _ensure_backends_async(self) -> Any: ...
        def _guard_writable_embedder(self) -> None: ...
        def _run_with_llm(self, coro_factory: Callable[[], Coroutine[Any, Any, T]], llm_client: Optional[LLMClient] = None) -> T: ...

    async def _prune_stuck_doc_status_async(self) -> int:
        """Purge orphaned PENDING/PROCESSING/FAILED doc_status entries left by crashed runs."""
        lr = self._lightrag
        if lr is None:
            return 0
        doc_status = getattr(lr, "doc_status", None)
        if doc_status is None:
            return 0

        stale_ids: List[str] = []
        if hasattr(doc_status, "get_docs_by_status"):
            try:
                from lightrag.base import DocStatus
                target_statuses: List[Any] = [DocStatus.PENDING, DocStatus.PROCESSING, DocStatus.FAILED]
            except ImportError:  # lightrag-hku not installed; fall back to raw status strings
                target_statuses = ["pending", "processing", "failed"]
            for st in target_statuses:
                try:
                    res = await doc_status.get_docs_by_status(st)
                    if isinstance(res, dict):
                        stale_ids.extend(str(k) for k in res.keys())
                except Exception as exc:
                    logger.debug("LightRAG get_docs_by_status(%r) failed: %s", st, exc)

        if not stale_ids:
            raw_map: Any = None
            if hasattr(doc_status, "get_all"):
                try:
                    raw_map = await doc_status.get_all()
                except Exception as exc:
                    logger.debug("LightRAG doc_status.get_all() failed: %s", exc)
                    raw_map = None
            if raw_map is None:
                raw_map = getattr(doc_status, "_data", None)
            if isinstance(raw_map, dict):
                for did, entry in list(raw_map.items()):
                    st_str = _doc_status_value(entry)
                    if st_str and st_str != "processed":
                        stale_ids.append(str(did))

        stale_ids = list(dict.fromkeys(stale_ids))
        if not stale_ids:
            return 0

        try:
            if hasattr(doc_status, "delete"):
                await doc_status.delete(stale_ids)
            elif isinstance(getattr(doc_status, "_data", None), dict):
                for did in stale_ids:
                    doc_status._data.pop(did, None)
            if hasattr(doc_status, "index_done_callback"):
                await doc_status.index_done_callback()
        except Exception as exc:
            logger.warning("Failed to prune %d stuck doc_status entries: %s", len(stale_ids), exc)
            return 0

        full_docs = getattr(lr, "full_docs", None)
        if full_docs is not None:
            try:
                if hasattr(full_docs, "delete"):
                    await full_docs.delete(stale_ids)
                elif isinstance(getattr(full_docs, "_data", None), dict):
                    for did in stale_ids:
                        full_docs._data.pop(did, None)
                if hasattr(full_docs, "index_done_callback"):
                    await full_docs.index_done_callback()
            except Exception as exc:
                logger.debug("Optional full_docs cleanup skipped during prune: %s", exc)

        logger.warning(
            "Pruned %d stuck LightRAG doc_status entries before ingest (%s%s).",
            len(stale_ids),
            ", ".join(stale_ids[:5]),
            "..." if len(stale_ids) > 5 else "",
        )
        return len(stale_ids)

    async def _cleanup_aborted_docs_async(
        self, lr: Any, doc_ids: Sequence[str], prior_set: Set[str], paper_id: str, label: str
    ) -> None:
        if lr is None or not hasattr(lr, "adelete_by_doc_id"):
            return
        failed_cleanup: List[str] = []
        for did in dict.fromkeys(doc_ids):
            if did in prior_set:
                continue
            try:
                res = await lr.adelete_by_doc_id(did)
                if not _is_delete_ok(res):
                    logger.warning("%s adelete_by_doc_id('%s') returned non-OK (%s) for '%s'.", label, did, res, paper_id)
                    failed_cleanup.append(did)
            except Exception as exc:
                logger.warning("%s adelete_by_doc_id('%s') failed for '%s': %s", label, did, paper_id, exc)
                failed_cleanup.append(did)
        if failed_cleanup:
            self._sidecar.add_pending_deletions(failed_cleanup)

    async def _insert_chunks_lightrag_async(
        self,
        paper: PaperMetadata,
        chunks: List[SectionChunk],
        parents_by_id: Optional[Dict[str, str]] = None,
        prior_doc_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        self._guard_writable_embedder()
        lr = await self._ensure_backends_async()
        if lr is None or not chunks:
            return []
        await self._prune_stuck_doc_status_async()
        parents_map = dict(parents_by_id or {})
        tagged_texts: List[str] = []
        chunk_ids: List[str] = []
        emitted_parents = set()
        for c in chunks:
            if c.parent_id and c.parent_id in parents_map:
                if c.parent_id in emitted_parents:
                    continue
                emitted_parents.add(c.parent_id)
                siblings = [sc for sc in chunks if sc.parent_id == c.parent_id]
                all_pages = sorted({p for sc in siblings for p in sc.page_numbers}) or c.page_numbers
                parent_stub = c.model_copy(update={"chunk_id": c.parent_id, "content": parents_map[c.parent_id], "page_numbers": all_pages})
                tagged_texts.append(format_provenance_chunk(parent_stub, paper.title))
                chunk_ids.append(c.parent_id)
            else:
                tagged_texts.append(format_provenance_chunk(c, paper.title))
                chunk_ids.append(c.chunk_id)

        # If replacing an existing revision and any ID collides with a prior processed ID,
        # append a deterministic content-revision suffix ONLY to the backend doc ID (keep provenance chunk_id stable).
        prior_set = set(prior_doc_ids or ())
        if prior_set and any(cid in prior_set for cid in chunk_ids):
            rev = _content_revision_suffix(tagged_texts)
            chunk_ids = [f"{cid}_r{rev}" if cid in prior_set else cid for cid in chunk_ids]

        active_llm = _ACTIVE_LLM_CLIENT.get() or self.llm_client
        batch_size = 3 if is_local_ollama(active_llm) and len(tagged_texts) > 3 else max(1, len(tagged_texts))
        with self._embed_role_lock:
            self._active_ingest_count += 1
        attempted_ids: List[str] = []
        try:
            try:
                for start in range(0, len(tagged_texts), batch_size):
                    batch_texts = tagged_texts[start : start + batch_size]
                    batch_ids = chunk_ids[start : start + batch_size]
                    attempted_ids.extend(batch_ids)
                    if hasattr(lr, "ainsert"):
                        try:
                            await lr.ainsert(batch_texts, ids=batch_ids)
                        except TypeError:
                            try:
                                await lr.ainsert(batch_texts)
                            except TypeError:
                                for txt in batch_texts:
                                    await lr.ainsert(txt)
                    elif hasattr(lr, "insert"):
                        try:
                            await asyncio.to_thread(lr.insert, batch_texts, ids=batch_ids)
                        except TypeError:
                            await asyncio.to_thread(lr.insert, batch_texts)
                    else:
                        raise RuntimeError("Configured LightRAG instance does not expose 'ainsert' or 'insert'.")
            except Exception:
                await self._cleanup_aborted_docs_async(lr, attempted_ids, prior_set, paper.paper_id, "Batch abort")
                raise
        finally:
            with self._embed_role_lock:
                self._active_ingest_count = max(0, self._active_ingest_count - 1)

        await self._verify_doc_status_async(lr, chunk_ids, paper.paper_id, prior_set)
        return chunk_ids

    async def _verify_doc_status_async(self, lr: Any, doc_ids: Sequence[str], paper_id: str, prior_set: set) -> None:
        doc_status = getattr(lr, "doc_status", None)
        if doc_status is None or not hasattr(doc_status, "get_by_ids") or not doc_ids:
            return
        statuses: Any = None
        last_exc: Optional[Exception] = None
        for _ in range(3):
            try:
                statuses = await doc_status.get_by_ids(list(doc_ids))
                last_exc = None
                break
            except Exception as exc:  # transient read failure; last_exc is re-raised after 3 retries
                last_exc = exc
                await asyncio.sleep(0.1)
        if last_exc is not None:
            raise RuntimeError(f"LightRAG failed to verify indexing status for '{paper_id}': {last_exc}") from last_exc
        items = list(statuses.values()) if isinstance(statuses, dict) else (statuses if isinstance(statuses, list) else [])
        bad = sum(
            1
            for it in items
            if _doc_status_value(it) in ("failed", "pending", "processing")
        )
        if bad > 0:
            await self._cleanup_aborted_docs_async(lr, doc_ids, prior_set, paper_id, "Cleanup")
            raise RuntimeError(f"LightRAG failed to index {bad}/{len(doc_ids)} doc(s) for '{paper_id}'. Check LLM/VLM configuration.")

    async def _try_ingest_multimodal_async(
        self, paper: PaperMetadata, pdf_path: Path, prior_doc_ids: Optional[Sequence[str]] = None
    ) -> Optional[Tuple[List[SectionChunk], List[str], Dict[str, str]]]:
        await self._ensure_backends_async()
        ra = self._rag_anything
        if ra is None or not (hasattr(ra, "parse_document") and hasattr(ra, "insert_content_list")):
            return None
        self._guard_writable_embedder()

        output_dir = (getattr(self.parser, "output_dir", None) or settings.parsed_md_dir) / paper.paper_id.replace("/", "_")
        base_doc_id = f"doc_{sanitize_id_token(paper.paper_id)}"

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            parse_fn = ra.parse_document
            parsed_res = await (
                parse_fn(file_path=str(pdf_path), output_dir=str(output_dir))
                if inspect.iscoroutinefunction(parse_fn)
                else asyncio.to_thread(parse_fn, file_path=str(pdf_path), output_dir=str(output_dir))
            )
            content_list = parsed_res[0] if isinstance(parsed_res, tuple) else parsed_res
            if not isinstance(content_list, list) or not content_list:
                raise RuntimeError("RAG-Anything parse_document returned an empty content_list.")
            chunks, tagged_items, parents_map = content_list_to_parent_child_items(paper, content_list, chunker=self.chunker)
            if not chunks:
                raise RuntimeError("No usable chunks extracted from multimodal content_list.")
        except Exception as exc:
            logger.warning("RAG-Anything multimodal parsing failed for '%s' (%s); falling back to text LightRAG.", paper.paper_id, exc)
            if output_dir.is_dir() and not any(output_dir.iterdir()):
                try:
                    output_dir.rmdir()
                except OSError:
                    pass
            return None

        prior_set = set(prior_doc_ids or ())
        doc_id = base_doc_id
        if doc_id in prior_set:
            rev = _content_revision_suffix([str(it.get("text") or "") for it in tagged_items])
            doc_id = f"{base_doc_id}_r{rev}"

        await self._prune_stuck_doc_status_async()
        with self._embed_role_lock:
            self._active_ingest_count += 1
        try:
            insert_fn = ra.insert_content_list
            try:
                await (
                    insert_fn(content_list=tagged_items, file_path=str(pdf_path), doc_id=doc_id)
                    if inspect.iscoroutinefunction(insert_fn)
                    else asyncio.to_thread(insert_fn, content_list=tagged_items, file_path=str(pdf_path), doc_id=doc_id)
                )
            except TypeError:
                await (
                    insert_fn(tagged_items, str(pdf_path))
                    if inspect.iscoroutinefunction(insert_fn)
                    else asyncio.to_thread(insert_fn, tagged_items, str(pdf_path))
                )
            await self._verify_doc_status_async(self._lightrag, [doc_id], paper.paper_id, prior_set)
            return chunks, [doc_id], parents_map
        except Exception as exc:
            logger.warning("RAG-Anything indexing failed for '%s' after parsing succeeded (%s); aborting without re-parsing.", paper.paper_id, exc)
            await self._cleanup_aborted_docs_async(self._lightrag, [doc_id], prior_set, paper.paper_id, "Multimodal abort")
            raise _LightRAGIndexingError(f"LightRAG multimodal indexing failed for '{paper.paper_id}': {exc}") from exc
        finally:
            with self._embed_role_lock:
                self._active_ingest_count = max(0, self._active_ingest_count - 1)

    def _register_paper_chunks(self, paper_id: str, chunks: List[SectionChunk], doc_ids: List[str], **kw: Any) -> int:
        return self._sidecar.register_paper_chunks(paper_id, chunks, doc_ids, **kw)

    def _remove_paper_from_registry_and_lightrag(self, paper_id: str) -> int:
        with self._storage_io_lock, self._lock:
            all_doc_ids, _ = self._sidecar.get_paper_deletion_ids(paper_id)
            has_disk_store = any(self.working_dir.glob("kv_store_*.json"))
            has_lr_pkg = importlib.util.find_spec("lightrag") is not None

            if all_doc_ids:
                if self._lightrag is None and not has_lr_pkg:
                    if has_disk_store:
                        raise RuntimeError(f"LightRAG unavailable; cannot confirm deletion for '{paper_id}'.")
                else:
                    async def _del() -> List[str]:
                        try:
                            lr = await self._ensure_backends_async()
                        except ImportError as exc:
                            if has_disk_store:
                                raise RuntimeError(f"LightRAG unavailable; cannot confirm deletion for '{paper_id}'.") from exc
                            return []
                        if lr is None or not hasattr(lr, "adelete_by_doc_id"):
                            if has_disk_store:
                                raise RuntimeError(f"LightRAG backend missing adelete_by_doc_id for '{paper_id}'.")
                            return []
                        failed_ids: List[str] = []
                        for did in all_doc_ids:
                            try:
                                res = await lr.adelete_by_doc_id(did)
                                if not _is_delete_ok(res):
                                    failed_ids.append(did)
                            except Exception as exc:
                                logger.warning("LightRAG adelete_by_doc_id('%s') failed: %s", did, exc)
                                failed_ids.append(did)
                        return failed_ids

                    failed_ids = self._loop_runner.run(_del())
                    if failed_ids:
                        raise RuntimeError(
                            f"LightRAG failed to delete document(s) for '{paper_id}': {', '.join(failed_ids[:5])}"
                        )

            _, removed_count = self._sidecar.pop_paper(paper_id)
        return removed_count

    def _cleanup_stale_paper_ids(self, targets: List[str]) -> List[str]:
        lr = self._lightrag
        failed_deletions: List[str] = []
        if targets and lr is not None and hasattr(lr, "adelete_by_doc_id"):
            async def _del_stale() -> List[str]:
                failed: List[str] = []
                for did in targets:
                    try:
                        res = await lr.adelete_by_doc_id(did)
                        if not _is_delete_ok(res):
                            failed.append(did)
                    except Exception as exc:
                        logger.warning("Stale LightRAG adelete_by_doc_id('%s') failed: %s", did, exc)
                        failed.append(did)
                return failed
            try:
                failed_deletions = self._loop_runner.run(_del_stale())
            except Exception as exc:
                logger.warning("Stale LightRAG cleanup loop failed (%d doc(s)): %s", len(targets), exc)
                failed_deletions = list(targets)
        elif targets:
            failed_deletions = list(targets)
        self._sidecar.set_pending_deletions(failed_deletions)
        return failed_deletions

    def _rollback_failed_commit(self, paper_id: str, new_doc_ids: Sequence[str], prev_snap: Dict[str, Any]) -> None:
        prev_pending = set(prev_snap.get("pending_deletions", []))
        prev_all_live = {d for ids in prev_snap.get("doc_ids_by_paper", {}).values() for d in ids}
        added_pending = [
            d for d in self._sidecar.pending_deletions if d not in prev_pending and d not in prev_all_live
        ]
        self.citation_graph.load()
        self._sidecar.restore_snapshot(prev_snap)
        prev_ids = set(prev_snap.get("doc_ids_by_paper", {}).get(paper_id, []))
        to_del = [d for d in new_doc_ids if d not in prev_ids]
        failed_undo: List[str] = []
        lr = self._lightrag
        if to_del and lr is not None and hasattr(lr, "adelete_by_doc_id"):
            async def _undo() -> List[str]:
                failed: List[str] = []
                for d in to_del:
                    try:
                        res = await lr.adelete_by_doc_id(d)
                        if not _is_delete_ok(res):
                            logger.warning("Rollback adelete_by_doc_id('%s') returned non-OK (%s) for '%s'.", d, res, paper_id)
                            failed.append(d)
                    except Exception as exc:
                        logger.warning("Rollback adelete_by_doc_id('%s') failed for '%s': %s", d, paper_id, exc)
                        failed.append(d)
                return failed
            try:
                failed_undo = self._loop_runner.run(_undo())
            except Exception as exc:
                logger.warning("Rollback cleanup loop failed for '%s' (%d doc(s)): %s", paper_id, len(to_del), exc)
                failed_undo = list(to_del)
        retry_later = list(dict.fromkeys(added_pending + failed_undo))
        if retry_later:
            self._sidecar.add_pending_deletions(retry_later)

    def _flush_pending_stale_deletions(self) -> None:
        if self._sidecar.pending_deletions:
            self._cleanup_stale_paper_ids(list(self._sidecar.pending_deletions))

    def _commit_replacement_chunks(
        self, paper_id: str, new_chunks: List[SectionChunk], new_doc_ids: List[str], new_parents: Dict[str, str],
        old_cids: List[str], old_doc_ids: List[str], replace_existing: bool, source_file: Optional[str] = None,
        defer_stale_cleanup: bool = False,
    ) -> int:
        with self._lock:
            backend_keep_ids = set(new_doc_ids) if new_doc_ids else {c.chunk_id for c in new_chunks}
            stale_targets: List[str] = []
            if replace_existing and (old_cids or old_doc_ids or self._sidecar.pending_deletions):
                raw_stale = list(self._sidecar.pending_deletions) + self._sidecar.collect_stale_doc_ids(old_cids, old_doc_ids, backend_keep_ids)
                stale_targets = [d for d in dict.fromkeys(raw_stale) if d not in backend_keep_ids]
            count = self._register_paper_chunks(
                paper_id, new_chunks, new_doc_ids, parents_by_id=new_parents, source_file=source_file,
                drop_old_cids=old_cids if replace_existing else None, extra_pending_deletions=stale_targets,
            )
            if stale_targets and not defer_stale_cleanup:
                self._cleanup_stale_paper_ids(stale_targets)
            return count

    def _index_pdf_for_paper(
        self,
        paper: PaperMetadata,
        pdf_path: Path,
        preparsed_pages: Optional[List[Dict[str, Any]]] = None,
        replace_existing: bool = False,
        llm_client: Optional[LLMClient] = None,
        source_file: Optional[str] = None,
        defer_stale_cleanup: bool = False,
    ) -> int:
        with self._storage_io_lock:
            old_cids, old_doc_ids = self._sidecar.get_paper_ids_for_replace(paper.paper_id) if replace_existing else ([], [])
            mm_res = self._run_with_llm(
                lambda: self._try_ingest_multimodal_async(paper, pdf_path, prior_doc_ids=old_doc_ids),
                llm_client=llm_client,
            )
            new_parents: Dict[str, str] = {}
            if mm_res is not None:
                new_chunks, new_doc_ids, new_parents = mm_res
            else:
                pages = preparsed_pages if preparsed_pages is not None else self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper.paper_id)
                if hasattr(self.chunker, "chunk_paper_with_parents"):
                    new_chunks, new_parents = self.chunker.chunk_paper_with_parents(paper=paper, pages_data=pages)
                else:
                    new_chunks = self.chunker.chunk_paper(paper=paper, pages_data=pages)
                if not new_chunks:
                    raise ValueError(f"No extractable text chunks found in PDF '{pdf_path.name}' (possibly scanned or empty).")
                new_doc_ids = self._run_with_llm(
                    lambda: self._insert_chunks_lightrag_async(
                        paper, new_chunks, parents_by_id=new_parents, prior_doc_ids=old_doc_ids
                    ),
                    llm_client=llm_client,
                )

            if not new_chunks:
                raise ValueError(f"No extractable text chunks found in PDF '{pdf_path.name}' (possibly scanned or empty).")

            return self._commit_replacement_chunks(
                paper.paper_id, new_chunks, new_doc_ids, new_parents, old_cids, old_doc_ids, replace_existing,
                source_file=source_file, defer_stale_cleanup=defer_stale_cleanup,
            )

    def ingest_topic(self, query: str, max_papers: int = 3, llm_client: Optional[LLMClient] = None) -> Dict[str, Any]:
        papers = self.fetcher.search_papers(query=query, max_results=max_papers)
        total_chunks, success, failed = 0, 0, []
        for paper in papers:
            try:
                total_chunks += self.ingest_single_paper(paper, llm_client=llm_client)
                success += 1
            except Exception as exc:
                failed.append({"paper_id": paper.paper_id, "error": str(exc)})
        if success > 0:
            self.citation_graph.resolve_reference_titles(max_nodes=40)
            self.citation_graph.save()
        return {"papers_ingested": success, "chunks_indexed": total_chunks, "failed": failed}

    async def _ingest_content_list_async(
        self,
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        source_label: str,
        prior_doc_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[SectionChunk], List[str], Dict[str, str]]:
        self._guard_writable_embedder()
        await self._ensure_backends_async()
        chunks, tagged_items, parents_map = content_list_to_parent_child_items(paper, content_list, chunker=self.chunker)
        if not chunks:
            raise ValueError(f"No usable chunks extracted from '{source_label}'.")
        prior_set = set(prior_doc_ids or ())
        ra = self._rag_anything
        if ra is not None and hasattr(ra, "insert_content_list"):
            await self._prune_stuck_doc_status_async()
            base_doc_id = f"doc_{sanitize_id_token(paper.paper_id)}"
            doc_id = base_doc_id
            if doc_id in prior_set:
                rev = _content_revision_suffix([str(it.get("text") or "") for it in tagged_items])
                doc_id = f"{base_doc_id}_r{rev}"
            insert_fn = ra.insert_content_list
            with self._embed_role_lock:
                self._active_ingest_count += 1
            try:
                try:
                    await (
                        insert_fn(content_list=tagged_items, file_path=source_label, doc_id=doc_id)
                        if inspect.iscoroutinefunction(insert_fn)
                        else asyncio.to_thread(insert_fn, content_list=tagged_items, file_path=source_label, doc_id=doc_id)
                    )
                except TypeError:
                    await (
                        insert_fn(tagged_items, source_label)
                        if inspect.iscoroutinefunction(insert_fn)
                        else asyncio.to_thread(insert_fn, tagged_items, source_label)
                    )
                await self._verify_doc_status_async(self._lightrag, [doc_id], paper.paper_id, prior_set)
                return chunks, [doc_id], parents_map
            except Exception as exc:
                await self._cleanup_aborted_docs_async(self._lightrag, [doc_id], prior_set, paper.paper_id, "Content-list abort")
                raise _LightRAGIndexingError(f"LightRAG indexing failed for '{paper.paper_id}': {exc}") from exc
            finally:
                with self._embed_role_lock:
                    self._active_ingest_count = max(0, self._active_ingest_count - 1)
        try:
            new_doc_ids = await self._insert_chunks_lightrag_async(
                paper, chunks, parents_by_id=parents_map, prior_doc_ids=prior_doc_ids
            )
        except Exception as exc:
            raise _LightRAGIndexingError(f"LightRAG indexing failed for '{paper.paper_id}': {exc}") from exc
        return chunks, new_doc_ids, parents_map

    def _index_content_list_for_paper(
        self,
        paper: PaperMetadata,
        content_list: List[Dict[str, Any]],
        source_label: str,
        replace_existing: bool = False,
        llm_client: Optional[LLMClient] = None,
        defer_stale_cleanup: bool = False,
    ) -> int:
        with self._storage_io_lock:
            old_cids, old_doc_ids = self._sidecar.get_paper_ids_for_replace(paper.paper_id) if replace_existing else ([], [])
            new_chunks, new_doc_ids, new_parents = self._run_with_llm(
                lambda: self._ingest_content_list_async(paper, content_list, source_label, prior_doc_ids=old_doc_ids),
                llm_client=llm_client,
            )
            return self._commit_replacement_chunks(
                paper.paper_id, new_chunks, new_doc_ids, new_parents, old_cids, old_doc_ids, replace_existing,
                defer_stale_cleanup=defer_stale_cleanup,
            )

    def _cleanup_unused_html_images(
        self, paper_id: str, html_out_dir: Path, candidate_dirs: Optional[Set[Path]] = None
    ) -> None:
        if not html_out_dir.is_dir() or not candidate_dirs:
            return
        with self._lock:
            used_dirs = collect_html_image_dirs(html_out_dir, chunks=self.chunks_by_id.values(), paper_id=paper_id)
        cleanup_html_image_dirs(candidate_dirs, used_dirs)

    def ingest_single_paper(self, paper: PaperMetadata, force: bool = False, llm_client: Optional[LLMClient] = None) -> int:
        if not force and self.citation_graph.has_ingested_paper(paper.paper_id):
            with self._lock:
                if any(c.paper_id == paper.paper_id for c in self.chunks_by_id.values()):
                    return 0
        paper = self.fetcher.enrich_citations_openalex(paper)

        indexed: Optional[int] = None
        html_out_dir = (getattr(self.parser, "output_dir", None) or settings.parsed_md_dir) / paper.paper_id.replace("/", "_")
        if getattr(settings, "arxiv_prefer_html", True) and is_arxiv_paper_id(paper.paper_id):
            html_blocks = None
            try:
                html_blocks = self.html_parser.fetch_and_parse(
                    paper.paper_id,
                    output_dir=html_out_dir,
                    download_images=getattr(settings, "arxiv_html_download_images", True),
                )
            except Exception as exc:
                logger.warning("ArXiv HTML fetch/parse failed for '%s' (%s); falling back to PDF.", paper.paper_id, exc)
                html_blocks = None
            if html_blocks:
                attempt_img_dirs = collect_html_image_dirs(html_out_dir, blocks=html_blocks)
                with self._storage_io_lock:
                    prev_snap = self._sidecar.export_snapshot()
                    prev_html_dirs = collect_html_image_dirs(
                        html_out_dir, chunks=prev_snap["chunks_by_id"].values(), paper_id=paper.paper_id
                    )
                    try:
                        indexed = self._index_content_list_for_paper(
                            paper=paper,
                            content_list=html_blocks,
                            source_label=self.html_parser.build_html_url(paper.paper_id),
                            replace_existing=True,
                            llm_client=llm_client,
                            defer_stale_cleanup=True,
                        )
                        self.citation_graph.add_paper(paper)
                        self.citation_graph.save()
                        self._flush_pending_stale_deletions()
                        self._cleanup_unused_html_images(paper.paper_id, html_out_dir, prev_html_dirs)
                        return indexed
                    except ValueError as exc:
                        cleanup_html_image_dirs(attempt_img_dirs, set())
                        logger.warning("ArXiv HTML yielded no usable chunks for '%s' (%s); falling back to PDF.", paper.paper_id, exc)
                        indexed = None
                    except Exception:
                        self._rollback_failed_commit(paper.paper_id, self._sidecar.doc_ids_by_paper.get(paper.paper_id, []), prev_snap)
                        cleanup_html_image_dirs(attempt_img_dirs, set())
                        raise

        pdf_path = self.fetcher.download_pdf(paper)
        with self._storage_io_lock:
            prev_snap = self._sidecar.export_snapshot()
            prev_html_dirs = collect_html_image_dirs(
                html_out_dir, chunks=prev_snap["chunks_by_id"].values(), paper_id=paper.paper_id
            )
            try:
                indexed = self._index_pdf_for_paper(
                    paper=paper,
                    pdf_path=pdf_path,
                    replace_existing=True,
                    llm_client=llm_client,
                    source_file=str(pdf_path),
                    defer_stale_cleanup=True,
                )
                self.citation_graph.add_paper(paper)
                self.citation_graph.save()
                self._flush_pending_stale_deletions()
                self._cleanup_unused_html_images(paper.paper_id, html_out_dir, prev_html_dirs)
                return indexed
            except Exception:
                self._rollback_failed_commit(paper.paper_id, self._sidecar.doc_ids_by_paper.get(paper.paper_id, []), prev_snap)
                raise

    def ingest_local_pdf(
        self,
        pdf_path: Path,
        title: Optional[str] = None,
        force: bool = False,
        llm_client: Optional[LLMClient] = None,
        paper_id_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        pdf_path = Path(pdf_path)
        paper_id = paper_id_override or sanitize_local_paper_id(pdf_path.stem)
        if not force and self.citation_graph.has_ingested_paper(paper_id):
            with self._lock:
                if any(c.paper_id == paper_id for c in self.chunks_by_id.values()):
                    node = self.citation_graph.get_paper_node(paper_id) or {}
                    existing_title = str(node.get("title") or title or pdf_path.stem)
                    logger.info("Skipping already-indexed local PDF '%s' (pass force=True to re-index).", paper_id)
                    return {"paper_id": paper_id, "title": existing_title, "chunks_indexed": 0, "skipped": True}
        pages = None if title else self.parser.parse_pdf_to_pages(pdf_path=pdf_path, paper_id=paper_id)
        inferred_title = infer_pdf_title(pdf_path, pages, explicit_title=title)
        paper = PaperMetadata(
            paper_id=paper_id,
            title=inferred_title,
            authors=["Local Upload"],
            published_date=None,
            abstract="",
            pdf_url=None,
            local_pdf_path=str(pdf_path),
            categories=["local-pdf"],
            citation_count=0,
            openalex_id=None,
        )
        with self._storage_io_lock:
            prev_snap = self._sidecar.export_snapshot()
            try:
                indexed = self._index_pdf_for_paper(
                    paper=paper,
                    pdf_path=pdf_path,
                    preparsed_pages=pages,
                    replace_existing=True,
                    llm_client=llm_client,
                    source_file=str(pdf_path),
                    defer_stale_cleanup=True,
                )
                self.citation_graph.add_paper(paper)
                self.citation_graph.save()
                self._flush_pending_stale_deletions()
                return {"paper_id": paper_id, "title": inferred_title, "chunks_indexed": indexed}
            except Exception:
                self._rollback_failed_commit(paper_id, self._sidecar.doc_ids_by_paper.get(paper_id, []), prev_snap)
                raise

    def reindex_paper_pdf(
        self, paper: PaperMetadata, pdf_path: Path, llm_client: Optional[LLMClient] = None
    ) -> int:
        """Atomically re-index a paper from a local PDF with rollback if graph persistence fails."""
        with self._storage_io_lock:
            prev_snap = self._sidecar.export_snapshot()
            try:
                indexed = self._index_pdf_for_paper(
                    paper=paper,
                    pdf_path=pdf_path,
                    replace_existing=True,
                    llm_client=llm_client,
                    source_file=str(pdf_path),
                    defer_stale_cleanup=True,
                )
                self.citation_graph.add_paper(paper)
                self.citation_graph.save()
                self._flush_pending_stale_deletions()
                return indexed
            except Exception:
                self._rollback_failed_commit(
                    paper.paper_id, self._sidecar.doc_ids_by_paper.get(paper.paper_id, []), prev_snap
                )
                raise

    def delete_paper(self, paper_id: str) -> int:
        with self._storage_io_lock:
            source_file = self._sidecar.get_source_file(paper_id)
            removed = self._remove_paper_from_registry_and_lightrag(paper_id)
            self.citation_graph.remove_paper(paper_id)
            cleanup_paper_disk_files(
                paper_id,
                raw_pdf_dir=getattr(self.fetcher, "download_dir", None) or settings.raw_pdf_dir,
                parsed_md_dir=getattr(self.parser, "output_dir", None) or settings.parsed_md_dir,
                source_file=source_file,
            )
            return removed

