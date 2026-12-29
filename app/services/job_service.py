"""Sequential background job queue manager for FASHN VTON inference."""

import asyncio
from datetime import datetime, timezone
import logging
from typing import Any, Callable, Coroutine, Dict, Optional

from app.core.config import get_settings
from app.core.database import db_manager

logger = logging.getLogger("app.jobs")


class TryOnJobQueue:
    """Sequential asyncio job queue to prevent concurrent GPU memory exhaustion."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task[Any]] = None
        self._active_jobs: int = 0
        self._processor: Optional[Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]] = None

    def set_processor(self, processor: Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._processor = processor

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="tryon-job-worker")
            logger.info("Started sequential try-on job worker")

    async def stop(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            logger.info("Stopped sequential try-on job worker")

    async def enqueue(self, job_payload: Dict[str, Any]) -> None:
        await self._queue.put(job_payload)

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def active_jobs(self) -> int:
        return self._active_jobs

    async def _worker_loop(self) -> None:
        settings = get_settings()
        timeout = max(30, settings.INFERENCE_TIMEOUT_SECONDS)

        while True:
            job_payload = await self._queue.get()
            job_id = job_payload["job_id"]
            self._active_jobs = 1
            try:
                if self._processor is None:
                    raise RuntimeError("Try-on processor is not initialized")
                await asyncio.wait_for(self._processor(job_payload), timeout=timeout)
            except asyncio.TimeoutError:
                logger.error("Try-on job %s timed out after %ss", job_id, timeout)
                self._mark_job_failed(
                    job_id,
                    f"Inference timed out after {timeout} seconds. Please retry with Fast Preview (20 steps).",
                    error_code="timeout",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unhandled error in try-on worker for job %s: %s", job_id, exc)
                self._mark_job_failed(job_id, str(exc), error_code="inference_error")
            finally:
                self._active_jobs = 0
                self._queue.task_done()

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
                    "progress_percent": 0,
                    "error": error_message,
                    "error_code": error_code,
                    "updated_at": now,
                    "completed_at": now,
                }
            },
        )


tryon_job_queue = TryOnJobQueue()
