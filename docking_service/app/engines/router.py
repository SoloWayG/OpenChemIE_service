from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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


@dataclass
class _Execution:
    receptor: Path
    pocket: PocketInfo
    options: EngineRunOptions
    deadline: float
    multi: bool
    on_queue_wait: Callable[[float], None] | None
    on_queue_start: Callable[[], None] | None
    on_finalized: Callable[[int, bool], None] | None
    waited: float = 0.0
    elapsed_ms: float = 0.0
    outcomes: dict[int, EngineLigandResult] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    gpu: EngineBatchResult | None = None
    cpu: EngineBatchResult | None = None
    timeout: EngineTimeoutError | None = None
    failure: EngineRuntimeError | None = None
    successes: int = 0

    @property
    def remaining(self) -> float:
        # Leave cleanup time once there are poses to preserve.
        reserve = (
            min(0.5, self.options.timeout_seconds * 0.1) if self.successes else 0.0
        )
        return self.deadline - time.monotonic() - reserve

    def record(self, item: EngineLigandResult) -> None:
        self.outcomes[item.index] = item
        self.successes += int(item.parsed is not None)
        if self.on_finalized:
            self.on_finalized(item.index, item.parsed is not None)

    def fail(
        self, items: list[LigandInputItem], exc: EngineTimeoutError | EngineRuntimeError
    ) -> None:
        if isinstance(exc, EngineTimeoutError):
            self.timeout = exc
        else:
            self.failure = exc
        self.warnings.append(f"{len(items)} ligand(s) failed ({exc.error_code}): {exc}")
        for item in items:
            self.record(
                EngineLigandResult(
                    item.index, item.stem, error=str(exc), error_code=exc.error_code
                )
            )

    def result(self, reason: str | None) -> RoutedDockingResult:
        first = self.gpu or self.cpu
        if not self.successes or first is None:
            raise self.timeout or self.failure or EngineRuntimeError("No valid poses")
        mixed = self.gpu is not None and self.cpu is not None
        merged = replace(
            first,
            engine_name="unidock+vina" if mixed else first.engine_name,
            engine_version=f"unidock {first.engine_version}; vina {self.cpu.engine_version}"
            if mixed and self.cpu
            else first.engine_version,
            outcomes=dict(sorted(self.outcomes.items())),
            warnings=self.warnings,
            elapsed_ms=self.elapsed_ms,
        )
        return RoutedDockingResult(merged, reason, self.waited * 1000)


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
        on_queue_wait: Callable[[float], None] | None = None,
        on_queue_start: Callable[[], None] | None = None,
        on_finalized: Callable[[int, bool], None] | None = None,
    ) -> RoutedDockingResult:
        caps = self.capabilities
        run = _Execution(
            receptor_pdbqt,
            pocket,
            options,
            deadline_monotonic,
            len(ligands) > 1,
            on_queue_wait,
            on_queue_start,
            on_finalized,
        )
        # The engine budget may be tighter than the enclosing request.
        if run.multi:
            run.deadline = min(
                deadline_monotonic, time.monotonic() + options.timeout_seconds
            )
        reason: str | None = None
        gpu: list[LigandInputItem] = []
        cpu: list[LigandInputItem] = []
        if backend == "gpu":
            if not caps.gpu_available:
                raise EngineUnavailableError(
                    f"GPU docking requested but Uni-Dock GPU is unavailable: {caps.gpu_error}",
                    error_code="gpu_unavailable",
                )
            incompat = self._check_gpu_compatibility(pocket=pocket, ligands=ligands)
            if incompat:
                raise InputValidationError(
                    f"Workload incompatible with strict GPU backend: {incompat}",
                    error_code="gpu_limit_exceeded",
                )
            gpu = ligands
        elif backend == "cpu" or not caps.gpu_available:
            if not caps.cpu_available:
                if backend == "cpu":
                    raise EngineUnavailableError(
                        f"CPU docking requested but AutoDock Vina is unavailable: {caps.cpu_error}",
                        error_code="cpu_unavailable",
                    )
                raise EngineUnavailableError(
                    "Neither GPU (Uni-Dock) nor CPU (Vina) docking engine is available",
                    error_code="no_engine_available",
                )
            if backend == "auto":
                reason = f"gpu_unavailable: {caps.gpu_error or 'not ready'}"
            cpu = ligands
        else:
            reason = pocket_gpu_incompatibility(self._settings, pocket)
            if reason:
                cpu = ligands
            else:
                for lig in ligands:
                    incompat = ligand_gpu_incompatibility(self._settings, lig)
                    if incompat:
                        reason = reason or incompat
                        cpu.append(lig)
                    else:
                        gpu.append(lig)
            if cpu and not caps.cpu_available:
                raise InputValidationError(
                    f"Workload exceeds GPU limits ({reason}) and CPU Vina is unavailable",
                    error_code="gpu_limit_exceeded",
                )
            if cpu and gpu:
                reason = f"split_gpu_cpu: {len(cpu)}/{len(ligands)} ligand(s) exceeded GPU limits ({reason})"

        size = self._settings.gpu_wave_size
        crashes = 0
        reported_fallback = False
        for offset in range(0, len(gpu), size):
            wave = gpu[offset : offset + size]
            try:
                await self._run_wave(run, wave, work_dir / "gpu_out", gpu=True)
                crashes = 0
            except EngineTimeoutError as exc:
                run.fail(gpu[offset:] + cpu, exc)
                return run.result(reason)
            except EngineRuntimeError as exc:
                if (
                    backend == "gpu"
                    or not caps.cpu_available
                    or run.deadline - time.monotonic() < 5.0
                ):
                    run.fail(gpu[offset:] + cpu, exc)
                    return run.result(reason)
                if not reported_fallback:
                    reported_fallback = True
                    reason = (
                        f"{reason}; " if reason else ""
                    ) + f"gpu_runtime_error: {exc.message[:200]}"
                crashes += 1
                await self._run_cpu_waves(
                    run,
                    gpu[offset:] if crashes >= 2 else wave,
                    work_dir / "cpu_fallback_out",
                )
                if crashes >= 2:
                    break
        if cpu:
            if gpu:
                gpu_deadline = run.deadline
                deadline_monotonic += run.waited if on_queue_wait else 0
                run.deadline = min(gpu_deadline - 1.5, deadline_monotonic - 1.5)
            await self._run_cpu_waves(
                run, cpu, work_dir / ("cpu_split_out" if gpu else "cpu_out")
            )
        return run.result(reason)

    async def _run_cpu_waves(
        self, run: _Execution, ligands: list[LigandInputItem], out_dir: Path
    ) -> None:
        for i, lig in enumerate(ligands):
            try:
                await self._run_wave(run, [lig], out_dir, gpu=False)
            except (EngineTimeoutError, EngineRuntimeError) as exc:
                if run.cpu is None:
                    run.cpu = EngineBatchResult(
                        "vina", self.capabilities.cpu_version, None, None, {}
                    )
                if isinstance(exc, EngineTimeoutError) and (
                    run.remaining <= 0 or exc.details.get("queue_exhausted")
                ):
                    run.fail(ligands[i:], exc)
                    break
                if isinstance(exc, EngineRuntimeError):
                    exc = EngineRuntimeError(
                        str(exc), error_code="vina_runtime_error", details=exc.details
                    )
                run.fail([lig], exc)

    async def _run_wave(
        self, run: _Execution, items: list[LigandInputItem], out_dir: Path, *, gpu: bool
    ) -> None:
        sem = self._gpu_sem if gpu else self._cpu_sem
        engine = self.gpu_engine if gpu else self.cpu_engine
        remaining = run.remaining
        if remaining <= 0:
            raise EngineTimeoutError("Docking deadline exceeded")
        wait_budget = (
            self._settings.async_queue_wait_timeout_seconds - run.waited
            if run.on_queue_wait
            else remaining
        )
        start = time.monotonic()
        acquired = False
        try:
            if run.on_queue_start:
                run.on_queue_start()
            try:
                async with asyncio.timeout(wait_budget):
                    await sem.acquire()
                    acquired = True
            except TimeoutError as exc:
                raise EngineTimeoutError(
                    f"Timed out waiting for {'GPU' if gpu else 'CPU'} docking slot",
                    details={"queue_exhausted": True},
                ) from exc
            finally:
                waited = time.monotonic() - start
                run.waited += waited
                if run.on_queue_wait:
                    run.deadline += min(waited, max(0.0, wait_budget))
                    run.on_queue_wait(waited)
            budget = min(run.options.timeout_seconds, run.remaining)
            if not gpu and run.multi:
                budget = min(budget, self._settings.per_ligand_cpu_timeout_seconds)
            if budget <= 0 or (run.on_queue_wait and waited > wait_budget):
                raise EngineTimeoutError(
                    "Docking deadline exceeded", details={"queue_exhausted": True}
                )
            started = time.monotonic()
            try:
                async with asyncio.timeout(budget):
                    result = await engine.dock_batch(
                        receptor_pdbqt=run.receptor,
                        ligands=items,
                        pocket=run.pocket,
                        out_dir=out_dir,
                        options=replace(run.options, timeout_seconds=budget),
                    )
            except TimeoutError as exc:
                run.elapsed_ms += (time.monotonic() - started) * 1000
                raise EngineTimeoutError("Docking wave timed out") from exc
            except OSError as exc:
                run.elapsed_ms += (time.monotonic() - started) * 1000
                raise EngineRuntimeError(
                    str(exc),
                    error_code="unidock_runtime_error" if gpu else "vina_runtime_error",
                ) from exc
            except (EngineRuntimeError, EngineTimeoutError):
                run.elapsed_ms += (time.monotonic() - started) * 1000
                raise
        finally:
            if acquired:
                sem.release()
        if gpu:
            run.gpu = result
        else:
            run.cpu = result
        run.elapsed_ms += result.elapsed_ms
        run.warnings.extend(result.warnings)
        for lig in items:
            outcome = result.outcomes.get(lig.index)
            if outcome is None or (not gpu and outcome.parsed is None):
                if outcome and outcome.error_code == "engine_timeout":
                    run.fail([lig], EngineTimeoutError(outcome.error or "Vina timeout"))
                else:
                    run.fail(
                        [lig],
                        EngineRuntimeError(
                            (outcome.error if outcome else None) or "No valid pose",
                            error_code="engine_missing_pose"
                            if gpu
                            else "vina_runtime_error",
                        ),
                    )
            else:
                run.record(outcome)
