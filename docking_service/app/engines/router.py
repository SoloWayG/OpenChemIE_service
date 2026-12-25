from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable
from contextlib import asynccontextmanager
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


async def _cancel_and_drain(tasks: Iterable[asyncio.Task[object]]) -> None:
    tasks = tuple(tasks)
    if not tasks:
        return
    for task in tasks:
        task.cancel()
    drain = asyncio.gather(*tasks, return_exceptions=True)
    cancelled = False
    while not drain.done():
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def _parallel(jobs: Iterable[Coroutine[object, object, None]]) -> None:
    tasks = [asyncio.create_task(job) for job in jobs]
    try:
        pending = set(tasks)
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
    except BaseException:
        await _cancel_and_drain(tasks)
        raise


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

    queue_limit: float = 0.0
    initial_budget: float = field(init=False)
    active_waiters: int = 0
    active_runners: int = 0
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    queue_exhausted: bool = False
    stall_start: float | None = None
    stall_timer: asyncio.Task[None] | None = None

    def __post_init__(self) -> None:
        if self.multi:
            self.deadline = min(
                self.deadline, time.monotonic() + self.options.timeout_seconds
            )
        self.initial_budget = max(0.0, self.deadline - time.monotonic())

    @property
    def remaining(self) -> float:
        reserve = min(1.5, self.initial_budget * 0.25) if self.multi else 0.0
        return self.deadline - time.monotonic() - reserve

    def maybe_enter_stall(self) -> None:
        if (
            self.stall_start is not None
            or not self.active_waiters
            or self.active_runners
            or self.stop_event.is_set()
        ):
            return
        if self.remaining <= 0:
            self.stop_event.set()
            return
        self.stall_start = time.monotonic()
        allowance = max(
            0.0,
            self.queue_limit - self.waited
            if self.on_queue_wait is not None
            else self.remaining,
        )
        if self.on_queue_start:
            self.on_queue_start()
        self.stall_timer = asyncio.create_task(
            self._stall_timer(allowance), name="docking-stall"
        )

    async def _stall_timer(self, allowance: float) -> None:
        assert self.stall_start is not None
        expires = self.stall_start + allowance
        await asyncio.sleep(allowance)
        # Event loops can wake one clock tick early, especially on Windows.
        while (left := expires - time.monotonic()) > 0:
            await asyncio.sleep(left)
        self.queue_exhausted = True
        self.stop_event.set()
        self.exit_stall()

    def exit_stall(self) -> None:
        if self.stall_start is None:
            return
        delta = time.monotonic() - self.stall_start
        self.stall_start = None
        if (
            self.stall_timer is not None
            and self.stall_timer is not asyncio.current_task()
        ):
            self.stall_timer.cancel()
        if self.on_queue_wait is None:
            self.waited += delta
        else:
            credited = min(delta, max(0.0, self.queue_limit - self.waited))
            self.waited += credited
            self.deadline += credited
            self.on_queue_wait(credited)

    def stopped(self, gpu: bool) -> EngineTimeoutError:
        if self.queue_exhausted:
            return EngineTimeoutError(
                f"Timed out waiting for {'GPU' if gpu else 'CPU'} docking slot",
                details={"queue_exhausted": True},
            )
        return EngineTimeoutError("Docking deadline exceeded")

    def record(self, item: EngineLigandResult) -> None:
        if item.index in self.outcomes:
            return
        self.outcomes[item.index] = item
        self.successes += int(item.parsed is not None)
        if self.on_finalized:
            self.on_finalized(item.index, item.parsed is not None)

    def fail(
        self, items: list[LigandInputItem], exc: EngineTimeoutError | EngineRuntimeError
    ) -> None:
        pending = [item for item in items if item.index not in self.outcomes]
        if not pending:
            return
        if isinstance(exc, EngineTimeoutError):
            self.timeout = exc
        else:
            self.failure = exc
        self.warnings.append(
            f"{len(pending)} ligand(s) failed ({exc.error_code}): {exc}"
        )
        for item in pending:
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
            queue_limit=self._settings.async_queue_wait_timeout_seconds,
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

        async def _run_gpu_branch() -> None:
            nonlocal reason
            size = self._settings.gpu_wave_size
            crashes = 0
            reported_fallback = False
            reported_partial_fallback = False
            defer_failures = backend == "auto" and caps.cpu_available
            for offset in range(0, len(gpu), size):
                wave = gpu[offset : offset + size]
                try:
                    deferred = await self._run_wave(
                        run,
                        wave,
                        work_dir / "gpu_out",
                        gpu=True,
                        defer_failures=defer_failures,
                    )
                    crashes = 0
                except EngineTimeoutError as exc:
                    run.fail(gpu[offset:], exc)
                    return
                except EngineRuntimeError as exc:
                    if (
                        backend == "gpu"
                        or not caps.cpu_available
                        or run.deadline - time.monotonic() < 5.0
                    ):
                        run.fail(gpu[offset:], exc)
                        return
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
                    continue

                if deferred:
                    if (
                        backend == "auto"
                        and caps.cpu_available
                        and run.deadline - time.monotonic() >= 5.0
                        and not run.stop_event.is_set()
                    ):
                        if not reported_partial_fallback:
                            reported_partial_fallback = True
                            reason = (
                                f"{reason}; " if reason else ""
                            ) + "gpu_partial_fallback"
                        await self._run_cpu_waves(
                            run,
                            [lig for lig, _ in deferred],
                            work_dir / "cpu_fallback_out",
                        )
                    else:
                        for lig, outcome in deferred:
                            run.fail(
                                [lig],
                                EngineRuntimeError(
                                    (outcome.error if outcome else None)
                                    or "No valid pose",
                                    error_code=(
                                        (outcome.error_code if outcome else None)
                                        or "engine_missing_pose"
                                    ),
                                ),
                            )

        try:
            if gpu and cpu:
                await _parallel(
                    (
                        _run_gpu_branch(),
                        self._run_cpu_waves(run, cpu, work_dir / "cpu_split_out"),
                    )
                )
            elif gpu:
                await _run_gpu_branch()
            elif cpu:
                await self._run_cpu_waves(run, cpu, work_dir / "cpu_out")
            return run.result(reason)
        finally:
            if run.stall_timer is not None:
                await _cancel_and_drain([run.stall_timer])

    async def _run_cpu_waves(
        self, run: _Execution, ligands: list[LigandInputItem], out_dir: Path
    ) -> None:
        workers = min(len(ligands), self._settings.cpu_concurrency)
        queue: asyncio.Queue[LigandInputItem] = asyncio.Queue()
        for item in ligands:
            queue.put_nowait(item)
        stop_exc: EngineTimeoutError | None = None

        async def worker() -> None:
            nonlocal stop_exc
            while not queue.empty() and not run.stop_event.is_set():
                lig = queue.get_nowait()
                try:
                    await self._run_wave(run, [lig], out_dir, gpu=False)
                except EngineRuntimeError as exc:
                    run.fail(
                        [lig],
                        EngineRuntimeError(
                            str(exc),
                            error_code="vina_runtime_error",
                            details=exc.details,
                        ),
                    )
                except EngineTimeoutError as exc:
                    run.fail([lig], exc)
                    if run.remaining <= 0 or exc.details.get("queue_exhausted"):
                        stop_exc = exc
                        run.stop_event.set()
                        return

        if workers == 1:
            await worker()
        else:
            await _parallel(worker() for _ in range(workers))
        if run.cpu is None:
            run.cpu = EngineBatchResult(
                "vina", self.capabilities.cpu_version, None, None, {}
            )
        if run.stop_event.is_set():
            pending = [lig for lig in ligands if lig.index not in run.outcomes]
            run.fail(pending, stop_exc or run.stopped(False))

    @asynccontextmanager
    async def _slot(
        self, run: _Execution, sem: asyncio.Semaphore, gpu: bool
    ) -> AsyncIterator[None]:
        run.active_waiters += 1
        acquired = running = False
        acq = stop = None
        try:
            if run.stop_event.is_set():
                raise run.stopped(gpu)
            # Only an ongoing stall can still restore compute time.
            if run.stall_start is None and run.remaining <= 0:
                run.stop_event.set()
                raise run.stopped(gpu)
            if not sem.locked():
                await sem.acquire()
                acquired = True
            else:
                run.maybe_enter_stall()
                acq = asyncio.create_task(sem.acquire(), name="docking-acquire")
                stop = asyncio.create_task(run.stop_event.wait(), name="docking-stop")
                await asyncio.wait({acq, stop}, return_when=asyncio.FIRST_COMPLETED)
            if run.stop_event.is_set():
                raise run.stopped(gpu)
            # Credit a completed pure stall before evaluating the compute deadline.
            run.exit_stall()
            if run.remaining <= 0:
                run.stop_event.set()
                raise run.stopped(gpu)
            run.active_waiters -= 1
            run.active_runners += 1
            running = True
            if acq is not None and stop is not None:
                acquired = acq.result()
                acq = None
                await _cancel_and_drain([stop])
            yield
        finally:
            # Even a cancelled waiter may already own the permit on this tick.
            if acq is not None and acq.done() and not acq.cancelled():
                acquired = acq.result()
            if acquired:
                sem.release()
            if running:
                run.active_runners -= 1
                run.maybe_enter_stall()
            else:
                run.active_waiters -= 1
                if not run.active_waiters:
                    run.exit_stall()
            if acq is not None and stop is not None:
                await _cancel_and_drain([acq, stop])

    async def _run_wave(
        self,
        run: _Execution,
        items: list[LigandInputItem],
        out_dir: Path,
        *,
        gpu: bool,
        defer_failures: bool = False,
    ) -> list[tuple[LigandInputItem, EngineLigandResult | None]]:
        sem = self._gpu_sem if gpu else self._cpu_sem
        engine = self.gpu_engine if gpu else self.cpu_engine
        async with self._slot(run, sem, gpu):
            budget = min(run.options.timeout_seconds, run.remaining)
            if not gpu and run.multi:
                budget = min(budget, self._settings.per_ligand_cpu_timeout_seconds)
            if budget <= 0:
                run.stop_event.set()
                raise run.stopped(gpu)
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
        if gpu:
            run.gpu = result
        else:
            run.cpu = result
        run.elapsed_ms += result.elapsed_ms
        run.warnings.extend(result.warnings)
        deferred: list[tuple[LigandInputItem, EngineLigandResult | None]] = []
        for lig in items:
            outcome = result.outcomes.get(lig.index)
            if outcome is None or outcome.parsed is None:
                if defer_failures:
                    deferred.append((lig, outcome))
                elif outcome and outcome.error_code == "engine_timeout":
                    run.fail([lig], EngineTimeoutError(outcome.error or "Vina timeout"))
                else:
                    run.fail(
                        [lig],
                        EngineRuntimeError(
                            (outcome.error if outcome else None) or "No valid pose",
                            error_code=(
                                (outcome.error_code if outcome else None)
                                or (
                                    "engine_missing_pose"
                                    if gpu
                                    else "vina_runtime_error"
                                )
                            ),
                        ),
                    )
            else:
                run.record(outcome)
        return deferred
