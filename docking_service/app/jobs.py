from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Literal

from .config import Settings
from .errors import (
    CapacityExceededError,
    DockingServiceError,
    IdempotencyConflictError,
    JobNotFoundError,
)
from .schemas import BatchDockingData, BatchDockingRequest, JobStatusResponse
from .service import DockingOrchestrator

logger = logging.getLogger(__name__)

JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]


@dataclass
class _JobRecord:
    job_id: str
    payload_hash: str
    idempotency_key: str | None
    status: JobState
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: BatchDockingData | None = None
    error: str | None = None
    error_code: str | None = None
    task: asyncio.Task[None] | None = None
    slot_released: bool = False


class JobManager:
    """In-memory bounded job manager (requires single uvicorn worker) with TTL, idempotency, and cancel."""

    def __init__(
        self,
        settings: Settings,
        orchestrator: DockingOrchestrator,
        *,
        max_retained_jobs: int = 256,
    ) -> None:
        if max_retained_jobs < 1:
            raise ValueError("max_retained_jobs must be positive")
        self.max_retained_jobs = max_retained_jobs
        self._settings = settings
        self._orchestrator = orchestrator
        self._jobs: dict[str, _JobRecord] = {}
        self._idempotency_index: dict[str, str] = {}
        self._in_flight: int = 0

    @property
    def active_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == "running")

    @property
    def queued_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == "queued")

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def acquire_sync_slot(self) -> None:
        if self._in_flight >= self._settings.max_queue_size:
            raise CapacityExceededError(
                f"Docking service queue is full ({self._in_flight}/{self._settings.max_queue_size}). Retry later.",
            )
        self._in_flight += 1

    def release_sync_slot(self) -> None:
        self._in_flight = max(0, self._in_flight - 1)

    def prune_expired(self) -> None:
        now = time.time()
        finished = sorted(
            (
                (rec.finished_at, jid)
                for jid, rec in self._jobs.items()
                if rec.finished_at is not None
            ),
            key=lambda pair: pair[0],
        )
        for i, (timestamp, jid) in enumerate(finished):
            if (
                i >= len(finished) - self.max_retained_jobs
                and now - timestamp <= self._settings.job_ttl_seconds
            ):
                break
            rec = self._jobs.pop(jid, None)
            if rec and rec.idempotency_key:
                if self._idempotency_index.get(rec.idempotency_key) == jid:
                    self._idempotency_index.pop(rec.idempotency_key, None)

    @staticmethod
    def _payload_hash(request: BatchDockingRequest) -> str:
        data = request.model_dump(mode="json", exclude={"idempotency_key"})
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def submit_batch_job(self, request: BatchDockingRequest) -> _JobRecord:
        self.prune_expired()
        p_hash = self._payload_hash(request)

        if request.idempotency_key:
            existing_id = self._idempotency_index.get(request.idempotency_key)
            if existing_id is not None and existing_id in self._jobs:
                existing = self._jobs[existing_id]
                if existing.payload_hash != p_hash:
                    raise IdempotencyConflictError(
                        f"idempotency_key '{request.idempotency_key}' was already used with a different payload",
                    )
                return existing

        if self._in_flight >= self._settings.max_queue_size:
            raise CapacityExceededError(
                f"Docking service queue is full ({self._in_flight}/{self._settings.max_queue_size}). Retry later.",
            )

        job_id = uuid.uuid4().hex
        rec = _JobRecord(
            job_id=job_id,
            payload_hash=p_hash,
            idempotency_key=request.idempotency_key,
            status="queued",
            created_at=time.time(),
        )
        self._jobs[job_id] = rec
        if request.idempotency_key:
            self._idempotency_index[request.idempotency_key] = job_id

        self._in_flight += 1
        rec.task = asyncio.create_task(
            self._run_job(rec, request), name=f"dock-job-{job_id[:8]}"
        )
        rec.task.add_done_callback(lambda t, r=rec: self._finalize_job_task(r, t))
        return rec

    def _finalize_job_task(self, rec: _JobRecord, task: asyncio.Task[None]) -> None:
        """Idempotently release queue slot and finalize state even if cancelled before _run_job enters."""
        if not rec.slot_released:
            rec.slot_released = True
            self._in_flight = max(0, self._in_flight - 1)
        if rec.finished_at is None:
            rec.finished_at = time.time()
        self.prune_expired()
        if task.cancelled():
            if rec.status in ("queued", "running"):
                rec.status = "cancelled"
                rec.error = "Job cancelled"
                rec.error_code = "job_cancelled"
            return
        exc = task.exception()
        if exc is not None and rec.status in ("queued", "running"):
            rec.status = "failed"
            rec.error = str(exc)
            rec.error_code = "docking_internal_error"

    async def _run_job(self, rec: _JobRecord, request: BatchDockingRequest) -> None:
        rec.status = "running"
        rec.started_at = time.time()
        try:
            data = await self._orchestrator.dock_batch(request)
            rec.result = data
            if data.succeeded > 0:
                rec.status = "succeeded"
            else:
                rec.status = "failed"
                rec.error = "All ligands in batch failed"
                rec.error_code = "batch_all_failed"
        except asyncio.CancelledError:
            rec.status = "cancelled"
            rec.error = "Job cancelled"
            rec.error_code = "job_cancelled"
            raise
        except DockingServiceError as exc:
            rec.status = "failed"
            rec.error = exc.message
            rec.error_code = exc.error_code
        except Exception as exc:
            logger.exception("Unhandled error in docking job %s", rec.job_id)
            rec.status = "failed"
            rec.error = str(exc)
            rec.error_code = "docking_internal_error"
        finally:
            rec.finished_at = time.time()
            if not rec.slot_released:
                rec.slot_released = True
                self._in_flight = max(0, self._in_flight - 1)

    def get_job(self, job_id: str) -> JobStatusResponse:
        self.prune_expired()
        rec = self._jobs.get(job_id)
        if rec is None:
            raise JobNotFoundError(f"Docking job '{job_id}' not found")
        return self._to_response(rec)

    async def cancel_job(self, job_id: str) -> JobStatusResponse:
        self.prune_expired()
        rec = self._jobs.get(job_id)
        if rec is None:
            raise JobNotFoundError(f"Docking job '{job_id}' not found")
        if rec.task is not None and not rec.task.done():
            rec.task.cancel()
            try:
                await asyncio.shield(rec.task)
            except asyncio.CancelledError:
                caller = asyncio.current_task()
                if (caller is not None and caller.cancelling()) or not rec.task.done():
                    raise
            except Exception:
                pass
        if rec.task is not None and rec.task.done():
            self._finalize_job_task(rec, rec.task)
        return self._to_response(rec)

    async def shutdown(self) -> None:
        running = [
            rec.task
            for rec in self._jobs.values()
            if rec.task is not None and not rec.task.done()
        ]
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)

    @staticmethod
    def _to_response(rec: _JobRecord) -> JobStatusResponse:
        return JobStatusResponse(
            job_id=rec.job_id,
            status=rec.status,
            created_at=rec.created_at,
            started_at=rec.started_at,
            finished_at=rec.finished_at,
            result=rec.result,
            error=rec.error,
            error_code=rec.error_code,
        )
