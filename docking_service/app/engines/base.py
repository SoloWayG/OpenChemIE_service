from __future__ import annotations

import asyncio
import logging
import os
import signal
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import EngineTimeoutError
from ..pdbqt_parser import ParsedDockingOutput
from ..schemas import PocketInfo, ScoringChoice, SearchModeChoice

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float


@dataclass(frozen=True)
class LigandInputItem:
    index: int
    stem: str
    pdbqt_path: Path
    atom_count: int
    torsion_count: int


@dataclass(frozen=True)
class EngineRunOptions:
    scoring: ScoringChoice
    num_modes: int
    energy_range: float
    seed: int
    search_mode: SearchModeChoice | None = None
    exhaustiveness: int | None = None
    timeout_seconds: float = 180.0


@dataclass(frozen=True)
class EngineLigandResult:
    index: int
    stem: str
    parsed: ParsedDockingOutput | None = None
    error: str | None = None


@dataclass(frozen=True)
class EngineBatchResult:
    engine_name: str
    engine_version: str
    effective_search_mode: SearchModeChoice | None
    effective_exhaustiveness: int | None
    outcomes: dict[int, EngineLigandResult]
    warnings: list[str] = field(default_factory=list)


def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except Exception as exc:
            logger.warning(
                "os.killpg(%s) failed (%s); falling back to proc.kill()", proc.pid, exc
            )
    try:
        proc.kill()
    except ProcessLookupError:
        pass


async def _terminate_and_reap(
    proc: asyncio.subprocess.Process, *, reap_timeout: float = 5.0
) -> None:
    """Kill process tree and perform a bounded, cancellation-resilient reap."""
    import time

    _kill_process_tree(proc)
    deadline = time.monotonic() + reap_timeout
    wait_task: asyncio.Task[int] | None = None
    try:
        while proc.returncode is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                logger.error(
                    "Subprocess pid=%s did not exit within %.1fs after SIGKILL",
                    proc.pid,
                    reap_timeout,
                )
                return
            if wait_task is None:
                wait_task = asyncio.create_task(proc.wait())
            try:
                await asyncio.wait_for(asyncio.shield(wait_task), timeout=remaining)
                return
            except asyncio.CancelledError:
                # Shield reap from nested cancellation so TemporaryDirectory is not removed under live child
                continue
            except TimeoutError:
                logger.error(
                    "Subprocess pid=%s did not exit within %.1fs after SIGKILL",
                    proc.pid,
                    reap_timeout,
                )
                return
            except Exception:
                return
    finally:
        if wait_task is not None and not wait_task.done():
            wait_task.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.feed_eof()
            except Exception:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.feed_eof()
            except Exception:
                pass


async def run_subprocess_with_cleanup(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    env: dict[str, str] | None = None,
) -> SubprocessResult:
    """Execute a subprocess in its own process group and guarantee kill+reap on timeout or cancel."""
    import time

    t0 = time.perf_counter_ns()
    kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "env": env,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True

    proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)  # type: ignore[arg-type]
    try:
        async with asyncio.timeout(max(0.1, timeout_seconds)):
            stdout_b, stderr_b = await proc.communicate()
    except TimeoutError as exc:
        await _terminate_and_reap(proc)
        raise EngineTimeoutError(
            f"Subprocess '{cmd[0]}' exceeded timeout of {timeout_seconds:.1f}s and was terminated",
            details={"binary": cmd[0], "timeout_seconds": timeout_seconds},
        ) from exc
    except asyncio.CancelledError:
        await _terminate_and_reap(proc)
        raise

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return SubprocessResult(
        returncode=int(proc.returncode if proc.returncode is not None else -1),
        stdout=stdout_b.decode("utf-8", errors="replace"),
        stderr=stderr_b.decode("utf-8", errors="replace"),
        elapsed_ms=elapsed_ms,
    )


class DockingEngine(ABC):
    name: str
    is_gpu: bool

    @abstractmethod
    async def probe(self) -> tuple[bool, str, str | None]:
        """Return (available, version_string, detail_or_error)."""
        raise NotImplementedError

    @abstractmethod
    async def dock_batch(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
    ) -> EngineBatchResult:
        raise NotImplementedError
