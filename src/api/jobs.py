"""Thread-safe single-worker background job manager for Phase P13 OCR/HTR tasks."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import threading
from typing import Any, Callable
import uuid

from src.api.exceptions import ApiNotFoundError, MirasApiError

LOGGER = logging.getLogger("miras_ocr.api.jobs")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    """Mutable status record for an asynchronous recognition or batch pipeline job."""

    job_id: str
    job_type: str
    status: str  # "queued" | "running" | "succeeded" | "failed"
    document_id: str | None
    page_id: str | None
    profile_id: str | None
    progress_message: str
    created_at_utc: str
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize job record cleanly to JSON-compatible dict."""
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "status": self.status,
            "document_id": self.document_id,
            "page_id": self.page_id,
            "profile_id": self.profile_id,
            "progress_message": self.progress_message,
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "result": self.result,
            "error": self.error,
            "error_type": self.error_type,
        }


class JobManager:
    """Serializes long-running CRNN inference jobs on a single background worker thread."""

    def __init__(self, *, max_retained_jobs: int = 200) -> None:
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="miras-ocr-worker")
        self._jobs: dict[str, JobRecord] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._max_retained = max(10, int(max_retained_jobs))

    def submit(
        self,
        *,
        job_type: str,
        document_id: str | None,
        page_id: str | None,
        profile_id: str | None,
        fn: Callable[[Callable[[str], None]], dict[str, Any]],
    ) -> JobRecord:
        """Enqueue a job and return its initial ``queued`` snapshot."""
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        rec = JobRecord(
            job_id=job_id,
            job_type=job_type,
            status="queued",
            document_id=document_id,
            page_id=page_id,
            profile_id=profile_id,
            progress_message="Queued for local execution.",
            created_at_utc=_utc_now_iso(),
        )
        with self._lock:
            self._jobs[job_id] = rec
            self._prune_old_jobs()

        def _update_progress(msg: str) -> None:
            with self._lock:
                rec.progress_message = str(msg)

        def _runner() -> dict[str, Any]:
            with self._lock:
                rec.status = "running"
                rec.started_at_utc = _utc_now_iso()
                rec.progress_message = "Running..."
            try:
                output = fn(_update_progress)
            except MirasApiError as exc:
                with self._lock:
                    rec.status = "failed"
                    rec.finished_at_utc = _utc_now_iso()
                    rec.error = str(exc)
                    rec.error_type = type(exc).__name__
                    rec.progress_message = "Failed."
                raise
            except Exception as exc:  # pragma: no cover - defensive guard
                LOGGER.exception("Unhandled error in background job %s", job_id)
                with self._lock:
                    rec.status = "failed"
                    rec.finished_at_utc = _utc_now_iso()
                    rec.error = f"Job execution failed: {type(exc).__name__}."
                    rec.error_type = type(exc).__name__
                    rec.progress_message = "Failed."
                raise
            with self._lock:
                rec.status = "succeeded"
                rec.finished_at_utc = _utc_now_iso()
                rec.result = output
                rec.progress_message = "Completed."
            return output

        future = self._executor.submit(_runner)
        with self._lock:
            self._futures[job_id] = future
            return JobRecord(**rec.__dict__)

    def _prune_old_jobs(self) -> None:
        if len(self._jobs) <= self._max_retained:
            return
        terminal = [
            j
            for j in sorted(self._jobs.values(), key=lambda x: x.created_at_utc)
            if j.status in ("succeeded", "failed")
        ]
        while len(self._jobs) > self._max_retained and terminal:
            victim = terminal.pop(0)
            self._jobs.pop(victim.job_id, None)
            self._futures.pop(victim.job_id, None)

    def get(self, job_id: str) -> dict[str, Any]:
        """Return serialized job status dictionary or raise ``ApiNotFoundError``."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise ApiNotFoundError(f"Job '{job_id}' not found.")
            return rec.to_dict()

    def list_jobs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent jobs ordered newest first."""
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda x: x.created_at_utc, reverse=True)
            return [j.to_dict() for j in items[: max(1, int(limit))]]

    def wait_for(self, job_id: str, *, timeout: float = 30.0) -> dict[str, Any]:
        """Block until ``job_id`` finishes (helper for ``?sync=true`` and tests)."""
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            try:
                fut.result(timeout=timeout)
            except Exception:
                pass
        return self.get(job_id)

    def shutdown(self) -> None:
        """Cleanly shut down the worker pool."""
        self._executor.shutdown(wait=True, cancel_futures=False)
