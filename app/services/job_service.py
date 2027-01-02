"""Sequential background job queue manager for local CPU FASHN VTON inference."""

import asyncio
from datetime import datetime, timezone
import logging
import threading
from typing import Any, Callable, Coroutine, Dict, Optional

from app.core.config import get_settings
from app.core.database import db_manager

logger = logging.getLogger("app.jobs")


class TryOnJobQueue:
    """Single-worker sequential asyncio queue with per-job cancellation events."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task[Any]] = None
        self._active_jobs: int = 0
        self._active_job_id: Optional[str] = None
        self._cancel_events: Dict[str, threading.Event] = {}
        self._processor: Optional[Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]] = None

    def set_processor(self, processor: Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._processor = processor

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="tryon-job-worker")
            logger.info("Started sequential try-on job worker (max_concurrent=1)")

    async def stop(self) -> None:
        for ev in self._cancel_events.values():
            ev.set()
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            logger.info("Stopped sequential try-on job worker")

    async def enqueue(self, job_payload: Dict[str, Any]) -> None:
        job_id = job_payload["job_id"]
        self._cancel_events[job_id] = threading.Event()
        await self._queue.put(job_payload)

    def get_cancel_event(self, job_id: str) -> Optional[threading.Event]:
        return self._cancel_events.get(job_id)

    def is_cancelled(self, job_id: str) -> bool:
        ev = self._cancel_events.get(job_id)
        return bool(ev and ev.is_set())

    def request_cancel(self, job_id: str) -> bool:
        ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()
            return True
        return False

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def active_jobs(self) -> int:
        return self._active_jobs

    async def _worker_loop(self) -> None:
        while True:
            job_payload = await self._queue.get()
            job_id = job_payload["job_id"]

            if self.is_cancelled(job_id):
                self._mark_job_cancelled(job_id, "Try-on job cancelled before processing started.")
                self._cancel_events.pop(job_id, None)
                self._queue.task_done()
                continue

            settings = get_settings()
            timeout = max(30, int(settings.INFERENCE_TIMEOUT_SECONDS))
            self._active_jobs = 1
            self._active_job_id = job_id
            try:
                if self._processor is None:
                    raise RuntimeError("Try-on processor is not initialized")
                await asyncio.wait_for(self._processor(job_payload), timeout=timeout)
            except asyncio.TimeoutError:
                # Signal inner CPU diffusion loop to stop cleanly at next step
                self.request_cancel(job_id)
                logger.error("Try-on job %s timed out after %ss", job_id, timeout)
                self._mark_job_failed(
                    job_id,
                    (
                        f"CPU inference timed out after {timeout} seconds. "
                        "Use Fast Preview (10 steps) or increase INFERENCE_TIMEOUT_SECONDS in backend/.env."
                    ),
                    error_code="timeout",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unhandled error in try-on worker for job %s: %s", job_id, exc)
                self._mark_job_failed(job_id, str(exc), error_code="inference_error")
            finally:
                self._active_jobs = 0
                self._active_job_id = None
                self._cancel_events.pop(job_id, None)
                self._queue.task_done()

    @staticmethod
    def _mark_job_cancelled(job_id: str, message: str = "Cancelled by user.") -> None:
        if not db_manager.connected or db_manager.db is None:
            return
        now = datetime.now(timezone.utc)
        db_manager.db["tryon_jobs"].update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "Cancelled",
                    "stage_message": message,
                    "cancelled": True,
                    "updated_at": now,
                    "completed_at": now,
                }
            },
        )

    @staticmethod
    def _mark_job_failed(job_id: str, error_message: str, error_code: str = "inference_error") -> None:
        if not db_manager.connected or db_manager.db is None:
            return
        now = datetime.now(timezone.utc)
        db_manager.db["tryon_jobs"].update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "status": "Failed",
                    "stage_message": "Generation timed out" if error_code == "timeout" else "Generation failed",
                    "error": error_message,
                    "error_code": error_code,
                    "updated_at": now,
                    "completed_at": now,
                }
            },
        )


tryon_job_queue = TryOnJobQueue()
