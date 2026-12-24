from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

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


JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
MAX_JOB_BYTES = 32 * 1024 * 1024


class _StoredJob(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    job_id: str
    payload_hash: str
    idempotency_key: str | None
    finished_at: float
    last_accessed_at: float
    response: JobStatusResponse


@dataclass
class _JobRecord:
    job_id: str
    payload_hash: str
    idempotency_key: str | None
    status: JobState
    created_at: float
    total: int
    updated_at: float
    last_accessed_at: float
    stage: str = "queued"
    completed: int = 0
    succeeded: int = 0
    failed: int = 0
    disk_only: bool = False
    cancel_requested: bool = False
    started_at: float | None = None
    finished_at: float | None = None
    result: BatchDockingData | None = None
    error: str | None = None
    error_code: str | None = None
    task: asyncio.Task[None] | None = None
    slot_released: bool = False


class JobManager:
    """Single-process bounded job manager (requires single uvicorn worker) with TTL, idempotency, and cancel."""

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
        self._sync_in_flight = 0
        self._async_in_flight = 0
        self._directory = settings.cache_dir / "jobs"
        for job_id in self._disk_ids():
            try:
                self._load(job_id, metadata_only=True)
            except JobNotFoundError:
                logger.warning("Ignoring unreadable docking job %s", job_id)
        self.prune_expired()

    def _path(self, job_id: str) -> Path:
        if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
            raise JobNotFoundError("Invalid docking job ID")
        return self._directory / f"{job_id}.json"

    def _disk_ids(self) -> list[str]:
        try:
            return [
                p.stem
                for p in self._directory.glob("*.json")
                if JOB_ID_RE.fullmatch(p.stem)
            ]
        except OSError:
            logger.exception("Could not list docking jobs")
            return []

    def _read(self, job_id: str) -> _StoredJob:
        path = self._path(job_id)
        try:
            if path.is_symlink() or path.stat().st_size > MAX_JOB_BYTES:
                raise ValueError("Invalid job file")
            with path.open("rb") as stream:
                raw = stream.read(MAX_JOB_BYTES + 1)
            if len(raw) > MAX_JOB_BYTES:
                raise ValueError("Oversized job")
            stored = _StoredJob.model_validate_json(raw)
            response = stored.response
            if (
                stored.job_id != job_id
                or response.job_id != job_id
                or response.status in ("queued", "running")
                or response.finished_at != stored.finished_at
            ):
                raise ValueError("Inconsistent terminal job")
            # A poll touches mtime instead of rewriting a potentially 32 MiB response.
            stored.last_accessed_at = max(stored.last_accessed_at, path.stat().st_mtime)
            return stored
        except (OSError, ValueError) as exc:
            raise JobNotFoundError(f"Docking job '{job_id}' not found") from exc

    def _load(self, job_id: str, *, metadata_only: bool = False) -> _JobRecord:
        stored = self._read(job_id)
        r = stored.response
        rec = _JobRecord(
            job_id=job_id,
            payload_hash=stored.payload_hash,
            idempotency_key=stored.idempotency_key,
            status=r.status,
            created_at=r.created_at,
            started_at=r.started_at,
            finished_at=stored.finished_at,
            last_accessed_at=stored.last_accessed_at,
            updated_at=r.updated_at or stored.finished_at,
            total=r.total,
            completed=r.completed,
            succeeded=r.succeeded,
            failed=r.failed,
            stage=r.stage,
            error=r.error,
            error_code=r.error_code,
            slot_released=True,
            disk_only=metadata_only,
            result=None if metadata_only else r.result,
        )
        self._jobs[job_id] = rec
        if rec.idempotency_key:
            prev_id = self._idempotency_index.get(rec.idempotency_key)
            prev_rec = self._jobs.get(prev_id) if prev_id else None
            if prev_rec is None or (rec.finished_at or 0.0) >= (
                prev_rec.finished_at or 0.0
            ):
                self._idempotency_index[rec.idempotency_key] = job_id
        return rec

    def _write(self, stored: _StoredJob) -> None:
        path = self._path(stored.job_id)
        blob = stored.model_dump_json(
            exclude={
                "response": {"result": {"results": {"__all__": {"visualization"}}}}
            }
        ).encode()
        if len(blob) > MAX_JOB_BYTES:
            logger.warning("Docking job %s exceeds persistence limit", stored.job_id)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(blob)
                f.close()
                os.utime(tmp, (stored.last_accessed_at, stored.last_accessed_at))
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    def _expired(self, finished: float, accessed: float) -> bool:
        ttl = self._settings.job_ttl_seconds
        return time.time() >= min(finished + 2 * ttl, max(finished, accessed) + ttl)

    def _unlink(self, job_id: str) -> None:
        try:
            self._path(job_id).unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove expired docking job %s", job_id)

    async def prune_expired_disk(self) -> None:
        self.prune_expired()
        # Indexed files are handled by prune_expired. Sweep orphan files off-loop.
        for job_id in await asyncio.to_thread(self._disk_ids):
            if job_id in self._jobs:
                continue
            try:
                stored = await asyncio.to_thread(self._read, job_id)
            except JobNotFoundError:
                continue
            if job_id not in self._jobs and self._expired(
                stored.finished_at, stored.last_accessed_at
            ):
                self._unlink(job_id)

    @property
    def active_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == "running")

    @property
    def queued_jobs(self) -> int:
        return sum(1 for j in self._jobs.values() if j.status == "queued")

    @property
    def in_flight(self) -> int:
        return self.sync_in_flight + self.async_in_flight

    @property
    def sync_in_flight(self) -> int:
        return self._sync_in_flight

    @property
    def async_in_flight(self) -> int:
        return self._async_in_flight

    def acquire_sync_slot(self) -> None:
        if self.sync_in_flight >= self._settings.max_queue_size:
            raise CapacityExceededError(
                "Synchronous docking queue is full. Retry later."
            )
        self._sync_in_flight += 1

    def release_sync_slot(self) -> None:
        self._sync_in_flight = max(0, self._sync_in_flight - 1)

    def prune_expired(self) -> None:
        finished = sorted(
            (r.finished_at, order, jid)
            for order, (jid, r) in enumerate(self._jobs.items())
            if r.status not in ("queued", "running")
            and r.finished_at is not None
            and (r.task is None or r.task.done())
        )
        retained = 0
        for timestamp, _, jid in reversed(finished):
            rec = self._jobs[jid]
            if retained < self.max_retained_jobs and not self._expired(
                timestamp, rec.last_accessed_at
            ):
                retained += 1
                continue
            del self._jobs[jid]
            if (
                rec.idempotency_key
                and self._idempotency_index.get(rec.idempotency_key) == jid
            ):
                del self._idempotency_index[rec.idempotency_key]
            self._unlink(jid)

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

        if self._async_in_flight >= self._settings.max_async_queue_size:
            raise CapacityExceededError(
                f"Docking service queue is full ({self._async_in_flight}/{self._settings.max_async_queue_size}). Retry later.",
            )

        created = time.time()
        job_id = uuid.uuid4().hex
        rec = _JobRecord(
            job_id=job_id,
            payload_hash=p_hash,
            idempotency_key=request.idempotency_key,
            status="queued",
            created_at=created,
            total=len(request.smiles_list),
            stage="queued",
            updated_at=created,
            last_accessed_at=created,
        )
        self._jobs[job_id] = rec
        if request.idempotency_key:
            self._idempotency_index[request.idempotency_key] = job_id

        self._async_in_flight += 1
        rec.task = asyncio.create_task(
            self._run_job(rec, request), name=f"dock-job-{job_id[:8]}"
        )
        rec.task.add_done_callback(lambda t, r=rec: self._finalize_job_task(r, t))
        return rec

    def _finalize_job_task(self, rec: _JobRecord, task: asyncio.Task[None]) -> None:
        """Idempotently release queue slot and finalize state even if cancelled before _run_job enters."""
        if not rec.slot_released:
            rec.slot_released = True
            self._async_in_flight = max(0, self._async_in_flight - 1)
        if rec.finished_at is None:
            rec.finished_at = rec.updated_at = time.time()
            rec.status = "cancelled" if task.cancelled() else "failed"
            rec.stage = rec.status
            rec.error = "Job cancelled" if task.cancelled() else str(task.exception())
            rec.error_code = (
                "job_cancelled" if task.cancelled() else "docking_internal_error"
            )
        self.prune_expired()

    async def _run_job(self, rec: _JobRecord, request: BatchDockingRequest) -> None:
        def progress(update: dict[str, Any]) -> None:
            rec.stage = update["stage"]
            rec.completed = update["completed"]
            rec.succeeded = update["succeeded"]
            rec.failed = update["failed"]
            rec.updated_at = time.time()

        cfg = self._settings
        async_budget = min(
            cfg.max_async_job_timeout_seconds,
            cfg.async_job_base_timeout_seconds
            + len(request.smiles_list) * cfg.async_per_ligand_timeout_seconds,
        )
        try:
            if rec.cancel_requested:
                raise asyncio.CancelledError
            rec.status = "running"
            rec.stage = "running"
            rec.started_at = rec.updated_at = time.time()
            data = await self._orchestrator.dock_batch(
                request,
                timeout_seconds=async_budget,
                progress_callback=progress,
                is_async_job=True,
            )
            rec.completed = data.total
            rec.succeeded = data.succeeded
            rec.failed = data.failed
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
            rec.stage = rec.status
            rec.finished_at = rec.updated_at = rec.last_accessed_at = time.time()
            stored = _StoredJob(
                job_id=rec.job_id,
                payload_hash=rec.payload_hash,
                idempotency_key=rec.idempotency_key,
                finished_at=rec.finished_at,
                last_accessed_at=rec.last_accessed_at,
                response=self._to_response(rec),
            )
            try:
                await asyncio.to_thread(self._write, stored)
            except (OSError, ValueError):
                logger.exception("Could not persist docking job %s", rec.job_id)

    def _lookup(self, job_id: str) -> _JobRecord:
        self._path(job_id)
        self.prune_expired()
        rec = self._jobs.get(job_id)
        if rec is None or rec.disk_only:
            rec = self._load(job_id)
            self.prune_expired()
            if job_id not in self._jobs:
                raise JobNotFoundError("Expired docking job")
        return rec

    def get_job(self, job_id: str) -> JobStatusResponse:
        rec = self._lookup(job_id)
        rec.last_accessed_at = time.time()
        if rec.finished_at is not None:
            try:
                path = self._path(job_id)
                if not path.is_symlink():
                    os.utime(path, (rec.last_accessed_at, rec.last_accessed_at))
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Could not refresh job %s", job_id)
        return self._to_response(rec)

    @staticmethod
    def _cancel(rec: _JobRecord) -> None:
        if rec.status == "queued":
            rec.cancel_requested = True
        elif rec.status == "running" and rec.task and not rec.task.cancelling():
            rec.task.cancel()

    async def cancel_job(self, job_id: str) -> JobStatusResponse:
        rec = self._lookup(job_id)
        if rec.task is not None and not rec.task.done():
            self._cancel(rec)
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
        for rec in self._jobs.values():
            self._cancel(rec)
        if running:
            await asyncio.gather(*running, return_exceptions=True)

    @staticmethod
    def _to_response(rec: _JobRecord) -> JobStatusResponse:
        return JobStatusResponse(
            job_id=rec.job_id,
            status=rec.status,
            total=rec.total,
            completed=rec.completed,
            succeeded=rec.succeeded,
            failed=rec.failed,
            stage=rec.stage,
            updated_at=rec.updated_at,
            created_at=rec.created_at,
            started_at=rec.started_at,
            finished_at=rec.finished_at,
            result=rec.result,
            error=rec.error,
            error_code=rec.error_code,
        )
