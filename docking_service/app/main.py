from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from typing import Annotated, Any, TypeVar

from fastapi import Body, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import __version__
from .config import Settings, get_settings
from .errors import DockingServiceError, InputValidationError
from .jobs import JobManager
from .receptor_search import ReceptorSearchService
from .schemas import (
    ApiEnvelope,
    BatchDockingRequest,
    DockingBody,
    DockingRequest,
    HealthResponse,
    JobStatusResponse,
    JobSubmissionResponse,
    ReceptorSearchRequest,
    validate_receptor_id,
)
from .service import DockingOrchestrator

logger = logging.getLogger(__name__)
T = TypeVar("T")


async def _run_with_disconnect_cancel(
    request: Request, coro: Coroutine[Any, Any, T]
) -> T:
    """Run docking coroutine while monitoring client disconnect to cancel and kill subprocesses."""
    work_task: asyncio.Task[T] = asyncio.create_task(coro)

    async def _watch_disconnect() -> None:
        while not work_task.done():
            try:
                disconnected = await request.is_disconnected()
            except Exception as exc:
                logger.debug("Disconnect watcher stopped: %s", exc)
                return
            if disconnected:
                logger.warning(
                    "Client disconnected mid-request; cancelling active docking task"
                )
                work_task.cancel()
                return
            await asyncio.sleep(0.25)

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        return await work_task
    finally:
        watcher.cancel()
        try:
            await watcher
        except (asyncio.CancelledError, Exception):
            pass
        if not work_task.done():
            work_task.cancel()
            while not work_task.done():
                try:
                    await asyncio.shield(work_task)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    break


def _merge_legacy_and_body(
    smiles_q: str | None,
    pdb_id_q: str | None,
    body: DockingBody | None,
) -> DockingRequest:
    """Support legacy `?smiles=...&pdb_id=...` query calls, JSON body, or non-conflicting hybrid."""
    if (
        smiles_q is not None
        and body is not None
        and body.smiles is not None
        and smiles_q.strip() != body.smiles.strip()
    ):
        raise InputValidationError(
            "Conflicting 'smiles' values in query string and JSON body",
            error_code="conflicting_parameters",
        )
    if pdb_id_q is not None and body is not None and body.pdb_id is not None:
        try:
            clean_q = validate_receptor_id(pdb_id_q)
        except ValueError as exc:
            raise InputValidationError(str(exc), error_code="invalid_pdb_id") from exc
        if clean_q != body.pdb_id:
            raise InputValidationError(
                "Conflicting 'pdb_id' values in query string and JSON body",
                error_code="conflicting_parameters",
            )

    smiles = (
        smiles_q
        if smiles_q is not None
        else (body.smiles if body is not None else None)
    )
    pdb_id = (
        pdb_id_q
        if pdb_id_q is not None
        else (body.pdb_id if body is not None else None)
    )

    if not smiles or not pdb_id:
        raise InputValidationError(
            "Both 'smiles' and 'pdb_id' are required (via query params or JSON body)",
            error_code="missing_required_fields",
        )

    base_kwargs: dict[str, Any] = (
        body.model_dump(exclude={"smiles", "pdb_id"}) if body is not None else {}
    )
    try:
        return DockingRequest(smiles=smiles, pdb_id=pdb_id, **base_kwargs)
    except Exception as exc:
        raise InputValidationError(str(exc), error_code="invalid_request") from exc


def create_app(
    settings: Settings | None = None,
    *,
    orchestrator: DockingOrchestrator | None = None,
    search_service: ReceptorSearchService | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))

    orch = orchestrator or DockingOrchestrator(cfg)
    search = search_service or ReceptorSearchService(cfg)
    job_manager = JobManager(cfg, orch)

    async def prune_jobs() -> None:
        while True:
            await job_manager.prune_expired_disk()
            await asyncio.sleep(min(60.0, max(1.0, cfg.job_ttl_seconds / 2)))

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        orch.cleanup_orphaned_workdirs()
        await orch.router.startup_probe()
        cleanup = asyncio.create_task(prune_jobs(), name="prune-docking-jobs")
        try:
            yield
        finally:
            try:
                cleanup.cancel()
                await asyncio.gather(cleanup, return_exceptions=True)
                await job_manager.shutdown()
            finally:
                try:
                    await orch.aclose()
                finally:
                    await search.aclose()

    app = FastAPI(
        title="Standalone Molecular Docking Service",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.search_service = search
    app.state.settings = cfg
    app.state.orchestrator = orch
    app.state.job_manager = job_manager

    @app.exception_handler(DockingServiceError)
    async def _handle_docking_error(
        _request: Request, exc: DockingServiceError
    ) -> JSONResponse:
        envelope = ApiEnvelope(
            success=False,
            message=exc.message,
            data=None,
            error=exc.message,
            error_code=exc.error_code,
        )
        return JSONResponse(
            status_code=exc.status_code, content=envelope.model_dump(mode="json")
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        msg = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        envelope = ApiEnvelope(
            success=False,
            message="Request validation failed",
            data=None,
            error=msg,
            error_code="validation_error",
        )
        return JSONResponse(status_code=422, content=envelope.model_dump(mode="json"))

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {"service": "docking_service", "version": __version__}

    @app.get("/health", response_model=HealthResponse)
    async def health() -> JSONResponse:
        caps = orch.router.capabilities
        engines: list[str] = []
        if caps.gpu_available:
            engines.append("unidock")
        if caps.cpu_available:
            engines.append("vina")
        status = "ok" if engines else "unhealthy"
        payload = {
            "status": status,
            "version": __version__,
            "available_engines": engines,
            "gpu_available": caps.gpu_available,
            "gpu_name": caps.gpu_name,
            "gpu_version": caps.gpu_version,
            "gpu_error": caps.gpu_error,
            "cpu_available": caps.cpu_available,
            "cpu_version": caps.cpu_version,
            "active_jobs": job_manager.active_jobs,
            "queued_jobs": job_manager.queued_jobs,
            "in_flight": job_manager.in_flight,
            "sync_in_flight": job_manager.sync_in_flight,
            "async_in_flight": job_manager.async_in_flight,
            "max_async_queue_size": cfg.max_async_queue_size,
            "max_queue_size": cfg.max_queue_size,
        }
        return JSONResponse(status_code=200 if engines else 503, content=payload)

    @app.post("/receptors/search")
    async def search_receptors(body: ReceptorSearchRequest) -> ApiEnvelope:
        result = await search.search(body)
        return ApiEnvelope(
            success=True,
            message="Search completed",
            data=result.model_dump(mode="json"),
        )

    @app.get("/receptors/search")
    async def search_query(
        params: Annotated[ReceptorSearchRequest, Query()],
    ) -> ApiEnvelope:
        return await search_receptors(params)

    @app.get("/receptors/{receptor_id:path}")
    async def receptor_info(receptor_id: str) -> ApiEnvelope:
        try:
            clean = validate_receptor_id(receptor_id)
        except ValueError as exc:
            raise InputValidationError(str(exc), error_code="invalid_pdb_id") from exc
        result = await search.get_receptor_info(clean)
        return ApiEnvelope(
            success=True, message="Receptor found", data=result.model_dump(mode="json")
        )

    @app.get("/capabilities")
    async def capabilities() -> dict[str, Any]:
        caps = orch.router.capabilities
        return {
            "service_version": __version__,
            "default_backend": cfg.default_backend,
            "receptor_search": True,
            "supported_receptor_sources": ["rcsb", "alphafold"],
            "engines": {
                "unidock": {
                    "available": caps.gpu_available,
                    "version": caps.gpu_version,
                    "gpu": caps.gpu_name,
                    "error": caps.gpu_error,
                },
                "vina": {
                    "available": caps.cpu_available,
                    "version": caps.cpu_version,
                    "error": caps.cpu_error,
                },
            },
            "pocket_modes": [
                "auto",
                "explicit_box",
                "residues",
                "cocrystal_ligand",
                "fpocket",
                "blind",
            ],
            "scoring_functions": ["vina", "vinardo"],
            "limits": {
                "max_sync_batch_size": cfg.max_sync_batch_size,
                "max_async_batch_size": cfg.max_async_batch_size,
                "max_box_size_angstrom": cfg.max_box_size_angstrom,
                "gpu_max_grid_points": cfg.gpu_max_grid_points,
                "gpu_max_ligand_atoms": cfg.gpu_max_ligand_atoms,
                "gpu_max_ligand_torsions": cfg.gpu_max_ligand_torsions,
                "job_timeout_seconds": cfg.job_timeout_seconds,
                "max_async_queue_size": cfg.max_async_queue_size,
                "per_ligand_cpu_timeout_seconds": cfg.per_ligand_cpu_timeout_seconds,
                "gpu_wave_size": cfg.gpu_wave_size,
                "max_async_job_timeout_seconds": cfg.max_async_job_timeout_seconds,
                "async_queue_wait_timeout_seconds": cfg.async_queue_wait_timeout_seconds,
            },
        }

    @app.post("/docking/")
    async def docking_single(
        request: Request,
        smiles: Annotated[
            str | None,
            Query(description="Ligand SMILES (legacy query mode)"),
        ] = None,
        pdb_id: Annotated[
            str | None,
            Query(description="RCSB PDB or AlphaFold DB ID (legacy query mode)"),
        ] = None,
        body: Annotated[DockingBody | None, Body()] = None,
    ) -> JSONResponse:
        dock_req = _merge_legacy_and_body(smiles, pdb_id, body)
        job_manager.acquire_sync_slot()
        try:
            data = await _run_with_disconnect_cancel(
                request, orch.dock_single(dock_req)
            )
        finally:
            job_manager.release_sync_slot()

        envelope = ApiEnvelope(
            success=True,
            message="Docking completed successfully",
            data=data.model_dump(mode="json"),
            error=None,
            error_code=None,
        )
        return JSONResponse(status_code=200, content=envelope.model_dump(mode="json"))

    @app.post("/docking/batch")
    async def docking_batch(
        request: Request,
        batch_req: BatchDockingRequest,
    ) -> JSONResponse:
        if len(batch_req.smiles_list) > cfg.max_sync_batch_size:
            raise InputValidationError(
                f"Sync batch limit is {cfg.max_sync_batch_size} ligands (got {len(batch_req.smiles_list)}). "
                "Use POST /docking/jobs for larger batches.",
                error_code="batch_size_exceeded",
            )
        job_manager.acquire_sync_slot()
        try:
            data = await _run_with_disconnect_cancel(
                request, orch.dock_batch(batch_req)
            )
        finally:
            job_manager.release_sync_slot()

        envelope = ApiEnvelope(
            success=data.succeeded > 0,
            message=f"Batch docking completed: {data.succeeded}/{data.total} succeeded",
            data=data.model_dump(mode="json"),
            error=None if data.succeeded > 0 else "All ligands in batch failed",
            error_code=None if data.succeeded > 0 else "batch_all_failed",
        )
        return JSONResponse(status_code=200, content=envelope.model_dump(mode="json"))

    @app.post("/docking/jobs", status_code=202)
    async def submit_job(batch_req: BatchDockingRequest) -> JSONResponse:
        if len(batch_req.smiles_list) > cfg.max_async_batch_size:
            raise InputValidationError(
                f"Async batch limit is {cfg.max_async_batch_size} ligands (got {len(batch_req.smiles_list)})",
                error_code="batch_size_exceeded",
            )
        rec = job_manager.submit_batch_job(batch_req)
        payload = JobSubmissionResponse(
            job_id=rec.job_id,
            status=rec.status,
            idempotency_key=rec.idempotency_key,
        )
        return JSONResponse(status_code=202, content=payload.model_dump(mode="json"))

    @app.get("/docking/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job(job_id: str) -> JobStatusResponse:
        return job_manager.get_job(job_id)

    @app.delete("/docking/jobs/{job_id}", response_model=JobStatusResponse)
    async def cancel_job(job_id: str) -> JobStatusResponse:
        return await job_manager.cancel_job(job_id)

    return app


app = create_app()
