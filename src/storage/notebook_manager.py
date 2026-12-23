from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import unicodedata
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

from src.config import settings
from src.indexing.citation_graph import CitationGraphStore
from src.indexing.vector_store import EmbedderProtocol
from src.ingestion.arxiv_fetcher import ArxivFetcher
from src.ingestion.pdf_parser import AcademicPDFParser
from src.rag_engines.lightrag_engine import LightRAGEngine
from src.rag_engines.sidecar_store import sanitize_id_token
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

DEFAULT_NOTEBOOK_ID = "default"
DEFAULT_NOTEBOOK_TITLE = "Sổ tay nghiên cứu"
_NOTEBOOK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def validate_notebook_id(raw_id: Optional[str]) -> str:
    """Validate and normalize a notebook slug (`default` or `^[a-z0-9][a-z0-9_-]{0,47}$`)."""
    if raw_id is None:
        return DEFAULT_NOTEBOOK_ID
    cleaned = str(raw_id).strip()
    if not cleaned:
        return DEFAULT_NOTEBOOK_ID
    if not _NOTEBOOK_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid notebook_id '{raw_id}': use lowercase letters, digits, '-' or '_' (1-48 chars)."
        )
    return cleaned


def slugify_notebook_id(title: str, existing_ids: Optional[set[str]] = None) -> str:
    """Convert an arbitrary notebook title (including Vietnamese) into a unique valid slug."""
    norm = unicodedata.normalize("NFKD", (title or "").replace("đ", "d").replace("Đ", "D"))
    ascii_only = norm.encode("ascii", "ignore").decode("ascii").lower()
    base = re.sub(r"[^a-z0-9_-]+", "-", ascii_only).strip("-_")
    if not base:
        base = "notebook"
    base = base[:40].strip("-_") or "notebook"
    taken = existing_ids or set()
    if base not in taken:
        return base
    for i in range(2, 1000):
        cand = f"{base[:36]}-{i}"
        if cand not in taken:
            return cand
    raise ValueError("Could not allocate a unique notebook_id.")


def _is_within_dir(target: Path, base_dir: Path) -> bool:
    try:
        t_res = target.resolve()
        b_res = base_dir.resolve()
        t_res.relative_to(b_res)
        return t_res != b_res
    except ValueError:
        return False


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _resolve_effective_embedding_model_name() -> str:
    """Resolve the active embedding model name matching `get_default_embedder()`."""
    backend = (settings.embedding_backend or "fastembed").strip().lower()
    raw_model = (settings.embedding_model or "").strip()
    v1_defaults = ("BAAI/bge-small-en-v1.5", "intfloat/multilingual-e5-large", "intfloat/multilingual-e5-small")
    if backend == "qwen":
        return "Qwen/Qwen3-Embedding-0.6B" if (not raw_model or raw_model in v1_defaults) else raw_model
    if backend == "qwen_vl":
        return "Qwen/Qwen3-VL-Embedding-2B" if (not raw_model or raw_model in v1_defaults) else raw_model
    if "qwen" in raw_model.lower():
        return "intfloat/multilingual-e5-large"
    return raw_model


class _NotebookSyncGuard:
    """Thread-safe, re-entrant context-manager guard for DriveSync target locks."""

    def __init__(self, stack_factory: Callable[[ExitStack], None]) -> None:
        self._stack_factory = stack_factory
        self._local = threading.local()

    def __enter__(self) -> _NotebookSyncGuard:
        stack = ExitStack()
        try:
            self._stack_factory(stack)
        except BaseException:
            stack.close()
            raise
        stacks: List[ExitStack] = getattr(self._local, "stacks", [])
        stacks.append(stack)
        self._local.stacks = stacks
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        stacks: List[ExitStack] = getattr(self._local, "stacks", [])
        if not stacks:
            return False
        stack = stacks.pop()
        return stack.__exit__(exc_type, exc, tb)


@dataclass
class NotebookWorkspace:
    """Isolated per-notebook workspace sharing only the process-level Embedder & Reranker."""

    notebook_id: str
    title: str
    root_dir: Path
    raw_pdf_dir: Path
    parsed_md_dir: Path
    citation_graph_path: Path
    lightrag_working_dir: Path
    citation_graph: CitationGraphStore
    engine: LightRAGEngine
    created_at: str
    updated_at: str


class NotebookManager:
    """
    Manages isolated research notebooks (`default` -> `data/`, custom -> `data/notebooks/<slug>/`)
    while sharing a single Embedder & CrossEncoderReranker in RAM/VRAM.
    """

    REGISTRY_FILENAME = "notebooks_registry.json"

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        default_engine_getter: Optional[Callable[[], Tuple[CitationGraphStore, LightRAGEngine]]] = None,
        shared_embedder: Optional[EmbedderProtocol] = None,
        shared_reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        self._explicit_data_dir = Path(data_dir) if data_dir is not None else None
        self._default_engine_getter = default_engine_getter
        self._shared_embedder = shared_embedder
        self._shared_reranker = shared_reranker
        self._lock = threading.RLock()
        self._workspaces: Dict[str, NotebookWorkspace] = {}
        self._registry: Dict[str, Dict[str, str]] = {}
        self._pending_cleanups: Dict[str, List[str]] = {}
        self._load_registry()
        with self._lock, self._registry_file_lock():
            if self._pending_cleanups:
                self._retry_pending_cleanups_locked()

    @property
    def data_dir(self) -> Path:
        return self._explicit_data_dir if self._explicit_data_dir is not None else Path(settings.data_dir)

    @property
    def notebooks_root(self) -> Path:
        return self.data_dir / "notebooks"

    @property
    def _staging_root(self) -> Path:
        return self.data_dir / ".deleting_notebooks"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / self.REGISTRY_FILENAME

    @property
    def registry_sync_lock(self) -> _NotebookSyncGuard:
        """Context-manager lock protecting `notebooks_registry.json` during DriveSync operations."""
        def _acquire(stack: ExitStack) -> None:
            stack.enter_context(self._lock)
            stack.enter_context(self._registry_file_lock())
        return _NotebookSyncGuard(_acquire)

    @property
    def notebooks_sync_lock(self) -> _NotebookSyncGuard:
        """Context-manager lock protecting `notebooks/` and all cached workspace engines in consistent lock order."""
        def _acquire(stack: ExitStack) -> None:
            stack.enter_context(self._lock)
            stack.enter_context(self._registry_file_lock())
            for _, ws in sorted(self._workspaces.items()):
                stack.enter_context(ws.engine._storage_io_lock)
                stack.enter_context(ws.citation_graph._lock)
        return _NotebookSyncGuard(_acquire)

    @contextmanager
    def _registry_file_lock(self) -> Iterator[None]:
        """Serialize `notebooks_registry.json` reads/writes across processes (API server + CLI)."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.data_dir / ".notebooks_registry.lock"
        fh = open(lock_path, "a+", encoding="utf-8")
        try:
            if _fcntl is not None:
                _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
            yield
        finally:
            try:
                if _fcntl is not None:
                    _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
            except OSError:
                pass
            fh.close()

    def _get_shared_embedder_and_reranker(self) -> Tuple[Optional[EmbedderProtocol], Optional[CrossEncoderReranker]]:
        if self._default_engine_getter is not None:
            try:
                _, eng = self._default_engine_getter()
                return eng.embedder, eng.reranker
            except Exception as exc:
                logger.warning("Default engine getter failed; falling back to shared embedder/reranker: %s", exc)
        return self._shared_embedder, self._shared_reranker

    def _load_registry_locked(self) -> None:
        now = _utc_now_iso()
        loaded: Dict[str, Dict[str, str]] = {}
        loaded_cleanups: Dict[str, List[str]] = {}
        if self.registry_path.exists():
            try:
                raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("notebooks"), dict):
                    for nid, meta in raw["notebooks"].items():
                        if isinstance(meta, dict):
                            try:
                                valid_id = validate_notebook_id(nid)
                            except ValueError:
                                continue
                            loaded[valid_id] = {
                                "notebook_id": valid_id,
                                "title": str(meta.get("title") or valid_id).strip() or valid_id,
                                "created_at": str(meta.get("created_at") or now),
                                "updated_at": str(meta.get("updated_at") or now),
                            }
                if isinstance(raw, dict) and isinstance(raw.get("pending_cleanups"), dict):
                    for nid, paths in raw["pending_cleanups"].items():
                        try:
                            valid_id = validate_notebook_id(nid)
                        except ValueError:
                            continue
                        if isinstance(paths, list):
                            valid_paths = [
                                str(p)
                                for p in paths
                                if isinstance(p, str) and p.strip() and _is_within_dir(Path(p), self._staging_root)
                            ]
                            if valid_paths:
                                loaded_cleanups[valid_id] = list(dict.fromkeys(valid_paths))
            except Exception as exc:
                logger.warning("Failed to load notebooks registry '%s': %s", self.registry_path, exc)

        if DEFAULT_NOTEBOOK_ID not in loaded:
            loaded[DEFAULT_NOTEBOOK_ID] = {
                "notebook_id": DEFAULT_NOTEBOOK_ID,
                "title": DEFAULT_NOTEBOOK_TITLE,
                "created_at": now,
                "updated_at": now,
            }

        # Auto-discover notebook subdirectories restored via DriveSync (ignoring .deleting_* staging dirs)
        if self.notebooks_root.is_dir():
            for sub in sorted(self.notebooks_root.iterdir()):
                if not sub.is_dir() or sub.name.startswith("."):
                    continue
                try:
                    valid_id = validate_notebook_id(sub.name)
                except ValueError:
                    continue
                if valid_id != DEFAULT_NOTEBOOK_ID and valid_id not in loaded:
                    loaded[valid_id] = {
                        "notebook_id": valid_id,
                        "title": valid_id.replace("-", " ").replace("_", " ").title(),
                        "created_at": now,
                        "updated_at": now,
                    }
        self._registry = loaded
        self._pending_cleanups = loaded_cleanups

    def _sync_cached_workspaces_locked(self) -> None:
        for nb_id, ws in list(self._workspaces.items()):
            meta = self._registry.get(nb_id)
            if meta is None:
                self._workspaces.pop(nb_id, None)
                try:
                    ws.engine.close()
                except Exception as exc:
                    logger.warning("Failed to close evicted notebook engine '%s': %s", nb_id, exc)
            else:
                ws.title = meta["title"]
                ws.updated_at = meta["updated_at"]

    def _load_registry(self) -> None:
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()

    def _save_registry(
        self,
        registry_data: Optional[Dict[str, Dict[str, str]]] = None,
        pending_cleanups: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            data_to_save = registry_data if registry_data is not None else self._registry
            cleanups_to_save = pending_cleanups if pending_cleanups is not None else self._pending_cleanups
            payload: Dict[str, Any] = {"notebooks": data_to_save, "updated_at": _utc_now_iso()}
            if cleanups_to_save:
                payload["pending_cleanups"] = {k: list(v) for k, v in cleanups_to_save.items() if v}
            tmp = self.registry_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.registry_path)

    def _retry_pending_cleanups_locked(self, target_nb_id: Optional[str] = None) -> List[str]:
        errors: List[str] = []
        next_cleanups = {k: list(v) for k, v in self._pending_cleanups.items()}
        changed = False
        for nid, paths in list(next_cleanups.items()):
            if target_nb_id is not None and nid != target_nb_id:
                continue
            remaining: List[str] = []
            for p_str in paths:
                p = Path(p_str)
                if not p.exists():
                    changed = True
                    continue
                if not _is_within_dir(p, self._staging_root):
                    changed = True
                    continue
                try:
                    shutil.rmtree(p)
                    changed = True
                except OSError as exc:
                    remaining.append(p_str)
                    errors.append(f"{p}: {exc}")
            if remaining:
                next_cleanups[nid] = remaining
            else:
                next_cleanups.pop(nid, None)
        if changed:
            self._save_registry(self._registry, next_cleanups)
            self._pending_cleanups = next_cleanups
        return errors

    def has_notebook_or_pending_cleanup(self, notebook_id: str) -> bool:
        nb_id = validate_notebook_id(notebook_id)
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            return nb_id in self._registry or bool(self._pending_cleanups.get(nb_id))

    def _dirs_for(self, notebook_id: str) -> Tuple[Path, Path, Path, Path, Path]:
        if notebook_id == DEFAULT_NOTEBOOK_ID:
            if self._explicit_data_dir is not None:
                root = self._explicit_data_dir
                return (
                    root,
                    root / "raw_pdfs",
                    root / "parsed_md",
                    root / "citation_graph" / "graph.json",
                    root / "lightrag_storage",
                )
            return (
                self.data_dir,
                Path(settings.raw_pdf_dir),
                Path(settings.parsed_md_dir),
                Path(settings.citation_graph_path),
                Path(settings.lightrag_working_dir),
            )
        root = self.notebooks_root / notebook_id
        return (
            root,
            root / "raw_pdfs",
            root / "parsed_md",
            root / "citation_graph" / "graph.json",
            root / "lightrag_storage",
        )

    def _read_disk_counts(self, notebook_id: str) -> Tuple[int, int]:
        """Lightweight stats lookup without initializing LightRAG for unopened notebooks."""
        with self._lock:
            if notebook_id == DEFAULT_NOTEBOOK_ID and self._default_engine_getter is not None:
                cg, eng = self._default_engine_getter()
                return cg.get_stats().get("ingested_papers", 0), len(eng.chunks_by_id)
            if notebook_id in self._workspaces:
                ws = self._workspaces[notebook_id]
                return ws.citation_graph.get_stats().get("ingested_papers", 0), len(ws.engine.chunks_by_id)

        _, _, _, cg_path, lr_base = self._dirs_for(notebook_id)
        papers_count = 0
        if cg_path.exists():
            try:
                raw_cg = json.loads(cg_path.read_text(encoding="utf-8"))
                papers_count = sum(1 for n in (raw_cg.get("nodes") or []) if isinstance(n, dict) and n.get("ingested"))
            except Exception as exc:
                logger.warning("Failed to read citation graph '%s' for notebook '%s': %s", cg_path, notebook_id, exc)
        chunks_count = 0
        if lr_base.is_dir():
            active_emb, _ = self._get_shared_embedder_and_reranker()
            if active_emb is not None:
                model_tag = getattr(active_emb, "model_name", None) or type(active_emb).__name__
                active_sub = lr_base / f"{sanitize_id_token(str(model_tag))}_{active_emb.dimension}"
                sidecar = active_sub / LightRAGEngine.SIDECAR_FILENAME
                if sidecar.is_file():
                    try:
                        raw_sc = json.loads(sidecar.read_text(encoding="utf-8"))
                        chunks_count = len(raw_sc.get("chunks_by_id") or {})
                    except Exception as exc:
                        logger.warning("Failed to read sidecar '%s' for notebook '%s': %s", sidecar, notebook_id, exc)
            else:
                model_prefix = sanitize_id_token(_resolve_effective_embedding_model_name()) + "_"
                matching = sorted(lr_base.glob(f"{model_prefix}*/{LightRAGEngine.SIDECAR_FILENAME}"))
                target_sidecar = matching[-1] if matching else None
                if target_sidecar is None:
                    all_sidecars = sorted(
                        (p for p in lr_base.glob(f"*/{LightRAGEngine.SIDECAR_FILENAME}") if p.is_file()),
                        key=lambda p: p.stat().st_mtime,
                    )
                    target_sidecar = all_sidecars[-1] if all_sidecars else None
                if target_sidecar is not None and target_sidecar.is_file():
                    try:
                        raw_sc = json.loads(target_sidecar.read_text(encoding="utf-8"))
                        chunks_count = len(raw_sc.get("chunks_by_id") or {})
                    except Exception as exc:
                        logger.warning("Failed to read sidecar '%s' for notebook '%s': %s", target_sidecar, notebook_id, exc)
        return papers_count, chunks_count

    def list_notebooks(self) -> List[Dict[str, Any]]:
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            items: List[Dict[str, Any]] = []
            ordered_ids = [DEFAULT_NOTEBOOK_ID] + sorted(
                (nid for nid in self._registry if nid != DEFAULT_NOTEBOOK_ID),
                key=lambda nid: self._registry[nid].get("created_at", ""),
            )
            for nid in ordered_ids:
                meta = self._registry[nid]
                papers_count, chunks_count = self._read_disk_counts(nid)
                items.append({
                    "notebook_id": nid,
                    "title": meta["title"],
                    "is_default": nid == DEFAULT_NOTEBOOK_ID,
                    "ingested_papers": papers_count,
                    "indexed_chunks": chunks_count,
                    "created_at": meta["created_at"],
                    "updated_at": meta["updated_at"],
                })
            return items

    def create_notebook(self, title: str, notebook_id: Optional[str] = None) -> Dict[str, Any]:
        clean_title = " ".join((title or "").split()).strip()
        if not clean_title:
            raise ValueError("Notebook title cannot be empty.")
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            if notebook_id is not None and notebook_id.strip():
                nb_id = validate_notebook_id(notebook_id)
                if nb_id == DEFAULT_NOTEBOOK_ID or nb_id in self._registry:
                    raise ValueError(f"Notebook '{nb_id}' already exists.")
            else:
                nb_id = slugify_notebook_id(clean_title, existing_ids=set(self._registry.keys()))

            nb_root, raw_dir, md_dir, cg_path, lr_dir = self._dirs_for(nb_id)
            existed = nb_root.exists()
            now = _utc_now_iso()
            meta = {
                "notebook_id": nb_id,
                "title": clean_title,
                "created_at": now,
                "updated_at": now,
            }
            candidate = dict(self._registry)
            candidate[nb_id] = meta
            try:
                raw_dir.mkdir(parents=True, exist_ok=True)
                md_dir.mkdir(parents=True, exist_ok=True)
                cg_path.parent.mkdir(parents=True, exist_ok=True)
                lr_dir.mkdir(parents=True, exist_ok=True)
                self._save_registry(candidate)
            except Exception:
                if not existed and nb_root.is_dir() and _is_within_dir(nb_root, self.notebooks_root):
                    shutil.rmtree(nb_root, ignore_errors=True)
                raise
            self._registry = candidate
            return {
                "notebook_id": nb_id,
                "title": clean_title,
                "is_default": False,
                "ingested_papers": 0,
                "indexed_chunks": 0,
                "created_at": now,
                "updated_at": now,
            }

    def rename_notebook(self, notebook_id: str, title: str) -> Dict[str, Any]:
        nb_id = validate_notebook_id(notebook_id)
        clean_title = " ".join((title or "").split()).strip()
        if not clean_title:
            raise ValueError("Notebook title cannot be empty.")
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            if nb_id not in self._registry:
                raise KeyError(f"Notebook '{nb_id}' not found.")
            now = _utc_now_iso()
            candidate = {k: dict(v) for k, v in self._registry.items()}
            candidate[nb_id]["title"] = clean_title
            candidate[nb_id]["updated_at"] = now
            self._save_registry(candidate)
            self._registry = candidate
            if nb_id in self._workspaces:
                self._workspaces[nb_id].title = clean_title
                self._workspaces[nb_id].updated_at = now
            papers_count, chunks_count = self._read_disk_counts(nb_id)
            return {
                "notebook_id": nb_id,
                "title": clean_title,
                "is_default": nb_id == DEFAULT_NOTEBOOK_ID,
                "ingested_papers": papers_count,
                "indexed_chunks": chunks_count,
                "created_at": self._registry[nb_id]["created_at"],
                "updated_at": now,
            }

    def delete_notebook(self, notebook_id: str) -> Dict[str, Any]:
        nb_id = validate_notebook_id(notebook_id)
        if nb_id == DEFAULT_NOTEBOOK_ID:
            raise ValueError("Cannot delete the default notebook.")
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            if nb_id not in self._registry:
                if nb_id in self._pending_cleanups:
                    errs = self._retry_pending_cleanups_locked(target_nb_id=nb_id)
                    if errs:
                        raise RuntimeError(
                            f"Notebook '{nb_id}' directory cleanup failed ({'; '.join(errs)}); retry DELETE to complete cleanup."
                        )
                    return {"notebook_id": nb_id, "deleted": True}
                raise KeyError(f"Notebook '{nb_id}' not found.")
            ws = self._workspaces.pop(nb_id, None)
            if ws is not None:
                ws.engine.close()
            nb_dir = self.notebooks_root / nb_id
            staged_dir: Optional[Path] = None
            if nb_dir.is_dir() and _is_within_dir(nb_dir, self.notebooks_root):
                self._staging_root.mkdir(parents=True, exist_ok=True)
                staged_dir = self._staging_root / f"{nb_id}_{uuid.uuid4().hex[:8]}"
                nb_dir.rename(staged_dir)
            candidate = dict(self._registry)
            candidate.pop(nb_id, None)
            candidate_cleanups = {k: list(v) for k, v in self._pending_cleanups.items()}
            if staged_dir is not None:
                candidate_cleanups.setdefault(nb_id, []).append(str(staged_dir))
            try:
                self._save_registry(candidate, candidate_cleanups)
            except Exception:
                if staged_dir is not None and staged_dir.exists() and not nb_dir.exists():
                    try:
                        staged_dir.rename(nb_dir)
                    except OSError:
                        pass
                raise
            self._registry = candidate
            self._pending_cleanups = candidate_cleanups
            if nb_id in self._pending_cleanups:
                errs = self._retry_pending_cleanups_locked(target_nb_id=nb_id)
                if errs:
                    logger.warning("Notebook '%s' unregistered, but staged directory cleanup failed: %s", nb_id, errs)
                    raise RuntimeError(
                        f"Notebook '{nb_id}' was unregistered, but directory cleanup failed ({'; '.join(errs)}); retry DELETE to complete cleanup."
                    )
            return {"notebook_id": nb_id, "deleted": True}

    def get_workspace(self, notebook_id: Optional[str] = None) -> NotebookWorkspace:
        nb_id = validate_notebook_id(notebook_id)
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            self._sync_cached_workspaces_locked()
            if nb_id not in self._registry:
                raise KeyError(f"Notebook '{nb_id}' not found.")
            meta = self._registry[nb_id]
            root_dir, raw_dir, md_dir, cg_path, lr_dir = self._dirs_for(nb_id)

            if nb_id == DEFAULT_NOTEBOOK_ID and self._default_engine_getter is not None:
                cg, eng = self._default_engine_getter()
                return NotebookWorkspace(
                    notebook_id=nb_id,
                    title=meta["title"],
                    root_dir=root_dir,
                    raw_pdf_dir=raw_dir,
                    parsed_md_dir=md_dir,
                    citation_graph_path=cg_path,
                    lightrag_working_dir=lr_dir,
                    citation_graph=cg,
                    engine=eng,
                    created_at=meta["created_at"],
                    updated_at=meta["updated_at"],
                )

            if nb_id in self._workspaces:
                return self._workspaces[nb_id]

            raw_dir.mkdir(parents=True, exist_ok=True)
            md_dir.mkdir(parents=True, exist_ok=True)
            cg_path.parent.mkdir(parents=True, exist_ok=True)
            lr_dir.mkdir(parents=True, exist_ok=True)

            embedder, reranker = self._get_shared_embedder_and_reranker()
            cg = CitationGraphStore(graph_path=cg_path)
            fetcher = ArxivFetcher(download_dir=raw_dir)
            parser = AcademicPDFParser(output_dir=md_dir)
            engine = LightRAGEngine(
                working_dir=lr_dir,
                embedder=embedder,
                reranker=reranker,
                citation_graph=cg,
                fetcher=fetcher,
                parser=parser,
                workspace=f"nb_{nb_id}",
            )
            ws = NotebookWorkspace(
                notebook_id=nb_id,
                title=meta["title"],
                root_dir=root_dir,
                raw_pdf_dir=raw_dir,
                parsed_md_dir=md_dir,
                citation_graph_path=cg_path,
                lightrag_working_dir=lr_dir,
                citation_graph=cg,
                engine=engine,
                created_at=meta["created_at"],
                updated_at=meta["updated_at"],
            )
            self._workspaces[nb_id] = ws
            return ws

    def reload_all(self) -> None:
        with self._lock, self._registry_file_lock():
            self._load_registry_locked()
            self._sync_cached_workspaces_locked()
            if self._pending_cleanups:
                self._retry_pending_cleanups_locked()
            for ws in self._workspaces.values():
                ws.citation_graph.load()
                ws.engine.reload_storage()

    def close_all(self) -> None:
        with self._lock:
            for ws in self._workspaces.values():
                ws.engine.close()
            self._workspaces.clear()
