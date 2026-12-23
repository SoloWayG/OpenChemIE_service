from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import Settings
from ..errors import (
    EngineRuntimeError,
    EngineTimeoutError,
    EngineUnavailableError,
    InputValidationError,
)
from ..schemas import BackendChoice, PocketInfo
from .base import (
    EngineBatchResult,
    EngineLigandResult,
    EngineRunOptions,
    LigandInputItem,
)
from .unidock_gpu import (
    UniDockGpuEngine,
    gpu_incompatibility,
    ligand_gpu_incompatibility,
    pocket_gpu_incompatibility,
)
from .vina_cpu import VinaCpuEngine

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouterCapabilities:
    gpu_available: bool
    gpu_version: str
    gpu_name: str | None
    gpu_error: str | None
    cpu_available: bool
    cpu_version: str
    cpu_error: str | None


@dataclass(frozen=True)
class RoutedDockingResult:
    batch_result: EngineBatchResult
    fallback_reason: str | None
    queue_wait_ms: float


class EngineRouter:
    """Routes docking workloads between Uni-Dock GPU and Vina CPU with strict limits & fallback."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.gpu_engine = UniDockGpuEngine(settings)
        self.cpu_engine = VinaCpuEngine(settings)
        self._gpu_sem = asyncio.Semaphore(settings.gpu_concurrency)
        self._cpu_sem = asyncio.Semaphore(settings.cpu_concurrency)
        self.capabilities = RouterCapabilities(
            gpu_available=False,
            gpu_version="unprobed",
            gpu_name=None,
            gpu_error="startup probe not yet executed",
            cpu_available=False,
            cpu_version="unprobed",
            cpu_error="startup probe not yet executed",
        )

    async def startup_probe(self) -> RouterCapabilities:
        cpu_ok, cpu_ver, cpu_err = await self.cpu_engine.probe()
        gpu_ok, gpu_ver, gpu_err = await self.gpu_engine.probe()
        self.capabilities = RouterCapabilities(
            gpu_available=gpu_ok,
            gpu_version=gpu_ver,
            gpu_name=self.gpu_engine.gpu_name,
            gpu_error=gpu_err,
            cpu_available=cpu_ok,
            cpu_version=cpu_ver,
            cpu_error=cpu_err,
        )
        logger.info(
            "Engine probe complete: GPU(unidock)=%s (%s, %s) | CPU(vina)=%s (%s)",
            gpu_ok,
            gpu_ver,
            gpu_err or "ok",
            cpu_ok,
            cpu_ver,
        )
        return self.capabilities

    def _check_gpu_compatibility(
        self,
        *,
        pocket: PocketInfo,
        ligands: list[LigandInputItem],
    ) -> str | None:
        return gpu_incompatibility(self._settings, pocket, ligands)

    async def execute(
        self,
        *,
        backend: BackendChoice,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        work_dir: Path,
        options: EngineRunOptions,
        deadline_monotonic: float,
    ) -> RoutedDockingResult:
        if backend == "gpu":
            gpu_incompat = self._check_gpu_compatibility(pocket=pocket, ligands=ligands)
            if not self.capabilities.gpu_available:
                raise EngineUnavailableError(
                    f"GPU docking requested but Uni-Dock GPU is unavailable: {self.capabilities.gpu_error}",
                    error_code="gpu_unavailable",
                )
            if gpu_incompat is not None:
                raise InputValidationError(
                    f"Workload incompatible with strict GPU backend: {gpu_incompat}",
                    error_code="gpu_limit_exceeded",
                )
            return await self._run_on_gpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=ligands,
                pocket=pocket,
                out_dir=work_dir / "gpu_out",
                options=options,
                deadline_monotonic=deadline_monotonic,
            )

        if backend == "cpu":
            if not self.capabilities.cpu_available:
                raise EngineUnavailableError(
                    f"CPU docking requested but AutoDock Vina is unavailable: {self.capabilities.cpu_error}",
                    error_code="cpu_unavailable",
                )
            return await self._run_on_cpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=ligands,
                pocket=pocket,
                out_dir=work_dir / "cpu_out",
                options=options,
                deadline_monotonic=deadline_monotonic,
                fallback_reason=None,
            )

        # backend == "auto"
        if not self.capabilities.gpu_available:
            if not self.capabilities.cpu_available:
                raise EngineUnavailableError(
                    "Neither GPU (Uni-Dock) nor CPU (Vina) docking engine is available",
                    error_code="no_engine_available",
                )
            return await self._run_on_cpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=ligands,
                pocket=pocket,
                out_dir=work_dir / "cpu_out",
                options=options,
                deadline_monotonic=deadline_monotonic,
                fallback_reason=f"gpu_unavailable: {self.capabilities.gpu_error or 'not ready'}",
            )

        gpu_incompat = pocket_gpu_incompatibility(self._settings, pocket)
        gpu_ligands: list[LigandInputItem] = []
        cpu_ligands: list[LigandInputItem] = []
        if gpu_incompat is None:
            for lig in ligands:
                reason = ligand_gpu_incompatibility(self._settings, lig)
                if reason is None:
                    gpu_ligands.append(lig)
                else:
                    cpu_ligands.append(lig)
                    gpu_incompat = gpu_incompat or reason

        if gpu_incompat and not self.capabilities.cpu_available:
            raise InputValidationError(
                f"Workload exceeds GPU limits ({gpu_incompat}) and CPU Vina is unavailable",
                error_code="gpu_limit_exceeded",
            )
        if gpu_incompat and not gpu_ligands:
            return await self._run_on_cpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=ligands,
                pocket=pocket,
                out_dir=work_dir / "cpu_out",
                options=options,
                deadline_monotonic=deadline_monotonic,
                fallback_reason=gpu_incompat,
            )

        try:
            primary = await self._run_on_gpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=gpu_ligands,
                pocket=pocket,
                out_dir=work_dir / "gpu_out",
                options=options,
                deadline_monotonic=deadline_monotonic,
            )
        except EngineRuntimeError as exc:
            # Controlled fallback ONLY on GPU runtime crash (never on timeout or input error)
            remaining = deadline_monotonic - time.monotonic()
            if not self.capabilities.cpu_available or remaining < 5.0:
                raise
            logger.warning(
                "Uni-Dock GPU runtime error (%s); falling back to CPU Vina (%.1fs remaining)",
                exc,
                remaining,
            )
            primary = await self._run_on_cpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=gpu_ligands,
                pocket=pocket,
                out_dir=work_dir / "cpu_fallback_out",
                options=options,
                deadline_monotonic=deadline_monotonic,
                fallback_reason=f"gpu_runtime_error: {exc.message[:200]}",
            )

        if not cpu_ligands:
            return primary

        first = primary.batch_result
        split = f"split_gpu_cpu: {len(cpu_ligands)}/{len(ligands)} ligand(s) exceeded GPU limits ({gpu_incompat})"
        if primary.fallback_reason:
            split += f"; {primary.fallback_reason}"
        # Keep a fixed minimum cleanup headroom so subprocess reap and response
        # assembly finish before the outer request deadline discards GPU poses.
        tail_deadline = deadline_monotonic - 1.5
        tail_dir = work_dir / "cpu_split_out"
        started = time.monotonic()
        try:
            tail = await self._run_on_cpu(
                receptor_pdbqt=receptor_pdbqt,
                ligands=cpu_ligands,
                pocket=pocket,
                out_dir=tail_dir,
                options=options,
                deadline_monotonic=tail_deadline,
                fallback_reason=None,
            )
        except (EngineTimeoutError, EngineRuntimeError) as exc:
            recovered = VinaCpuEngine.recover_completed(cpu_ligands, tail_dir)
            if not recovered and not any(
                item.parsed is not None for item in first.outcomes.values()
            ):
                raise
            wait_ms = exc.details.get("queue_wait_ms", 0.0)
            for lig in cpu_ligands:
                if lig.index not in recovered:
                    recovered[lig.index] = EngineLigandResult(
                        index=lig.index,
                        stem=lig.stem,
                        error=str(exc),
                        error_code=exc.error_code,
                    )
            warning = f"CPU split batch failed ({exc.error_code}): {exc}"
            tail = RoutedDockingResult(
                EngineBatchResult(
                    "vina",
                    self.capabilities.cpu_version,
                    None,
                    None,
                    recovered,
                    warnings=[warning],
                    elapsed_ms=max(0.0, (time.monotonic() - started) * 1000 - wait_ms),
                ),
                None,
                wait_ms,
            )

        cpu = tail.batch_result
        mixed = first.engine_name == "unidock"
        merged = replace(
            first,
            engine_name="unidock+vina" if mixed else "vina",
            engine_version=f"unidock {first.engine_version}; vina {cpu.engine_version}"
            if mixed
            else cpu.engine_version,
            outcomes=dict(sorted((first.outcomes | cpu.outcomes).items())),
            elapsed_ms=first.elapsed_ms + cpu.elapsed_ms,
            warnings=first.warnings + cpu.warnings,
        )
        return RoutedDockingResult(
            merged, split, primary.queue_wait_ms + tail.queue_wait_ms
        )

    def _remaining_timeout(self, deadline_monotonic: float) -> float:
        remaining = deadline_monotonic - time.monotonic()
        if remaining <= 0.5:
            raise EngineTimeoutError(
                "Request deadline exceeded while waiting for docking slot"
            )
        return remaining

    async def _run_on_gpu(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
        deadline_monotonic: float,
    ) -> RoutedDockingResult:
        t_wait = time.perf_counter_ns()
        wait_budget = self._remaining_timeout(deadline_monotonic)
        acquired = False
        try:
            try:
                async with asyncio.timeout(wait_budget):
                    await self._gpu_sem.acquire()
                    acquired = True
            except TimeoutError as exc:
                raise EngineTimeoutError(
                    "Timed out waiting for GPU docking slot"
                ) from exc
            queue_wait_ms = (time.perf_counter_ns() - t_wait) / 1_000_000.0
            exec_timeout = min(
                options.timeout_seconds, self._remaining_timeout(deadline_monotonic)
            )
            run_opts = EngineRunOptions(
                scoring=options.scoring,
                num_modes=options.num_modes,
                energy_range=options.energy_range,
                seed=options.seed,
                search_mode=options.search_mode,
                exhaustiveness=options.exhaustiveness,
                timeout_seconds=exec_timeout,
            )
            batch_res = await self.gpu_engine.dock_batch(
                receptor_pdbqt=receptor_pdbqt,
                ligands=ligands,
                pocket=pocket,
                out_dir=out_dir,
                options=run_opts,
            )
            return RoutedDockingResult(
                batch_result=batch_res,
                fallback_reason=None,
                queue_wait_ms=queue_wait_ms,
            )
        finally:
            if acquired:
                self._gpu_sem.release()

    async def _run_on_cpu(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
        deadline_monotonic: float,
        fallback_reason: str | None,
    ) -> RoutedDockingResult:
        t_wait = time.perf_counter_ns()
        wait_budget = self._remaining_timeout(deadline_monotonic)
        queue_wait_ms = None
        acquired = False
        try:
            try:
                async with asyncio.timeout(wait_budget):
                    await self._cpu_sem.acquire()
                    acquired = True
            except TimeoutError as exc:
                raise EngineTimeoutError(
                    "Timed out waiting for CPU docking slot"
                ) from exc
            queue_wait_ms = (time.perf_counter_ns() - t_wait) / 1_000_000.0
            exec_timeout = min(
                options.timeout_seconds, self._remaining_timeout(deadline_monotonic)
            )
            run_opts = EngineRunOptions(
                scoring=options.scoring,
                num_modes=options.num_modes,
                energy_range=options.energy_range,
                seed=options.seed,
                search_mode=options.search_mode,
                exhaustiveness=options.exhaustiveness,
                timeout_seconds=exec_timeout,
            )
            batch_res = await self.cpu_engine.dock_batch(
                receptor_pdbqt=receptor_pdbqt,
                ligands=ligands,
                pocket=pocket,
                out_dir=out_dir,
                options=run_opts,
            )
            return RoutedDockingResult(
                batch_result=batch_res,
                fallback_reason=fallback_reason,
                queue_wait_ms=queue_wait_ms,
            )
        except (EngineTimeoutError, EngineRuntimeError) as exc:
            exc.details["queue_wait_ms"] = (
                queue_wait_ms
                if queue_wait_ms is not None
                else (time.perf_counter_ns() - t_wait) / 1_000_000.0
            )
            raise
        finally:
            if acquired:
                self._cpu_sem.release()
