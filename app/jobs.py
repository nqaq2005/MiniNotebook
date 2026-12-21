"""Background job runner and access-log filter for long-running ingest/upload tasks."""

import logging
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional

from fastapi import HTTPException

logger = logging.getLogger(__name__)


class _JobPollAccessFilter(logging.Filter):
    """Hide repetitive 200 OK polling lines for GET /api/jobs/... from uvicorn.access."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            if '"GET /api/jobs/' in msg and ' 200' in msg:
                return False
        except Exception:  # noqa: S110  # never log inside a logging.Filter (would recurse)
            pass
        return True


class _BackgroundJobManager:
    """Thread-safe in-memory job runner for long-running ingest/upload tasks (avoids proxy timeouts like Cloudflare HTTP 524)."""

    MAX_HISTORY = 200
    MAX_PENDING = 20

    def __init__(self, max_workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._sync_cond = threading.Condition(self._lock)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._futures: Dict[str, Future[Any]] = {}
        self._cancel_cleanups: Dict[str, Callable[[], None]] = {}
        self._deleting_notebooks: Dict[str, str] = {}
        self._active_sync_ops: Dict[str, int] = {}
        self._accepting: bool = True
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="mininotebook-job")

    @contextmanager
    def track_sync_op(self, notebook_id: str) -> Iterator[None]:
        with self._lock:
            if not self._accepting:
                raise HTTPException(status_code=503, detail="Server is shutting down; not accepting requests.")
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is being deleted.")
            self._active_sync_ops[notebook_id] = self._active_sync_ops.get(notebook_id, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                rem = max(0, self._active_sync_ops.get(notebook_id, 0) - 1)
                if rem == 0:
                    self._active_sync_ops.pop(notebook_id, None)
                else:
                    self._active_sync_ops[notebook_id] = rem
                self._sync_cond.notify_all()

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self.MAX_HISTORY:
            return
        finished = sorted(
            (jid for jid, j in self._jobs.items() if j["status"] in ("completed", "failed")),
            key=lambda jid: self._jobs[jid]["updated_at"],
        )
        for jid in finished[: max(0, len(self._jobs) - self.MAX_HISTORY)]:
            self._jobs.pop(jid, None)
            self._futures.pop(jid, None)
            self._cancel_cleanups.pop(jid, None)

    def reserve_or_reject(self, notebook_id: str = "default") -> None:
        with self._lock:
            if not self._accepting:
                raise HTTPException(status_code=503, detail="Server is shutting down; not accepting new jobs.")
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is being deleted.")
            active_count = sum(1 for j in self._jobs.values() if j["status"] in ("queued", "running"))
            if active_count >= self.MAX_PENDING:
                raise HTTPException(status_code=429, detail="Too many pending background jobs; please retry shortly.")

    def submit(
        self,
        kind: str,
        stage: str,
        fn: Callable[[], Dict[str, Any]],
        notebook_id: str = "default",
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:16]
        now = time.time()
        record: Dict[str, Any] = {
            "job_id": job_id,
            "kind": kind,
            "notebook_id": notebook_id,
            "status": "queued",
            "stage": stage,
            "created_at": now,
            "updated_at": now,
            "result": None,
            "error": None,
            "status_code": None,
        }
        cancelled_before_start = False

        def _worker() -> None:
            with self._lock:
                if (
                    cancelled_before_start
                    or not self._accepting
                    or notebook_id in self._deleting_notebooks
                    or job_id not in self._jobs
                    or self._jobs[job_id].get("status") == "failed"
                ):
                    if job_id in self._jobs:
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["stage"] = "cancelled"
                        self._jobs[job_id]["error"] = "Cancelled before execution."
                        self._jobs[job_id]["status_code"] = 499
                        self._jobs[job_id]["updated_at"] = time.time()
                    cleanup = self._cancel_cleanups.pop(job_id, None)
                    if cleanup is not None:
                        try:
                            cleanup()
                        except Exception as exc:
                            logger.warning("Job %s cancel cleanup failed: %s", job_id, exc)
                    return
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["updated_at"] = time.time()
            try:
                res = fn()
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["stage"] = "completed"
                    self._jobs[job_id]["result"] = res
                    self._jobs[job_id]["updated_at"] = time.time()
            except HTTPException as exc:
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc.detail)
                    self._jobs[job_id]["status_code"] = exc.status_code
                    self._jobs[job_id]["updated_at"] = time.time()
            except ImportError as exc:
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = f"Thiếu thư viện Graph-RAG ({exc}). Cài đặt: pip install lightrag-hku raganything numpy"
                    self._jobs[job_id]["status_code"] = 503
                    self._jobs[job_id]["updated_at"] = time.time()
            except ValueError as exc:
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["status_code"] = 400
                    self._jobs[job_id]["updated_at"] = time.time()
            except Exception as exc:
                logger.exception("Background job %s (%s) failed", job_id, kind)
                with self._lock:
                    self._cancel_cleanups.pop(job_id, None)
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)
                    self._jobs[job_id]["status_code"] = 500
                    self._jobs[job_id]["updated_at"] = time.time()

        with self._lock:
            if not self._accepting:
                raise HTTPException(status_code=503, detail="Server is shutting down; not accepting new jobs.")
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is being deleted.")
            active_count = sum(1 for j in self._jobs.values() if j["status"] in ("queued", "running"))
            if active_count >= self.MAX_PENDING:
                raise HTTPException(status_code=429, detail="Too many pending background jobs; please retry shortly.")
            self._jobs[job_id] = record
            if on_cancel is not None:
                self._cancel_cleanups[job_id] = on_cancel
            self._prune_locked()
            snapshot = dict(record)
            try:
                fut = self._executor.submit(_worker)
            except Exception:
                cancelled_before_start = True
                self._jobs.pop(job_id, None)
                self._futures.pop(job_id, None)
                self._cancel_cleanups.pop(job_id, None)
                raise
            self._futures[job_id] = fut
        return snapshot

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            out = dict(rec)
        end_t = out["updated_at"] if out["status"] in ("completed", "failed") else time.time()
        out["elapsed_seconds"] = round(max(0.0, end_t - out["created_at"]), 1)
        return out

    def list_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)[:limit]
            items = [dict(j) for j in ordered]
        now = time.time()
        for it in items:
            end_t = it["updated_at"] if it["status"] in ("completed", "failed") else now
            it["elapsed_seconds"] = round(max(0.0, end_t - it["created_at"]), 1)
        return items

    def begin_notebook_delete(self, notebook_id: str, timeout: float = 15.0) -> str:
        deadline = time.monotonic() + max(0.1, float(timeout))
        token = uuid.uuid4().hex
        with self._lock:
            if notebook_id in self._deleting_notebooks:
                raise HTTPException(status_code=409, detail=f"Notebook '{notebook_id}' is already being deleted.")
            self._deleting_notebooks[notebook_id] = token
            to_wait: List[Future[Any]] = []
            for jid, job in self._jobs.items():
                if job.get("notebook_id") != notebook_id:
                    continue
                fut = self._futures.get(jid)
                if fut is None:
                    continue
                if fut.cancel():
                    job["status"] = "failed"
                    job["stage"] = "cancelled"
                    job["error"] = f"Notebook '{notebook_id}' was deleted."
                    job["status_code"] = 409
                    job["updated_at"] = time.time()
                    cleanup = self._cancel_cleanups.pop(jid, None)
                    if cleanup is not None:
                        try:
                            cleanup()
                        except Exception as exc:
                            logger.warning("Job %s cancel cleanup failed during delete of notebook '%s': %s", jid, notebook_id, exc)
                elif not fut.done():
                    to_wait.append(fut)
        if to_wait:
            futures_wait(to_wait, timeout=max(0.05, deadline - time.monotonic()))
        with self._lock:
            while self._active_sync_ops.get(notebook_id, 0) > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._sync_cond.wait(timeout=rem)
            still_running = any(not f.done() for f in to_wait) or self._active_sync_ops.get(notebook_id, 0) > 0
            if still_running:
                if self._deleting_notebooks.get(notebook_id) == token:
                    self._deleting_notebooks.pop(notebook_id, None)
                raise HTTPException(
                    status_code=409,
                    detail=f"Notebook '{notebook_id}' still has active jobs running; please retry deletion shortly.",
                )
        return token

    def end_notebook_delete(self, notebook_id: str, token: Optional[str] = None) -> None:
        with self._lock:
            if token is None or self._deleting_notebooks.get(notebook_id) == token:
                self._deleting_notebooks.pop(notebook_id, None)

    def shutdown(self, timeout: float = 15.0) -> None:
        with self._lock:
            self._accepting = False
            to_wait: List[Future[Any]] = []
            for jid, fut in list(self._futures.items()):
                if fut.cancel():
                    job = self._jobs.get(jid)
                    if job is not None and job.get("status") == "queued":
                        job["status"] = "failed"
                        job["stage"] = "cancelled"
                        job["error"] = "Cancelled during server shutdown."
                        job["status_code"] = 503
                        job["updated_at"] = time.time()
                    cleanup = self._cancel_cleanups.pop(jid, None)
                    if cleanup is not None:
                        try:
                            cleanup()
                        except Exception as exc:
                            logger.warning("Job %s cancel cleanup failed during shutdown: %s", jid, exc)
                elif not fut.done():
                    to_wait.append(fut)
        if to_wait:
            futures_wait(to_wait, timeout=timeout)
        self._executor.shutdown(wait=False, cancel_futures=True)

