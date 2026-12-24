from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from ..config import Settings
from ..errors import EngineRuntimeError, EngineTimeoutError
from ..pdbqt_parser import parse_docked_pdbqt
from ..schemas import PocketInfo
from .base import (
    DockingEngine,
    EngineBatchResult,
    EngineLigandResult,
    EngineRunOptions,
    LigandInputItem,
    run_subprocess_with_cleanup,
)

logger = logging.getLogger(__name__)

_SEARCH_MODE_TO_CPU_EXHAUSTIVENESS = {
    "fast": 4,
    "balance": 8,
    "detail": 16,
}

_VERSION_RE = re.compile(
    r"AutoDock\s+Vina\s+v?([0-9]+\.[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE
)


class VinaCpuEngine(DockingEngine):
    """AutoDock Vina 1.2.7 CPU engine adapter (single --ligand/--out and batch --batch/--dir)."""

    name = "vina"
    is_gpu = False

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._version = "unknown"

    @property
    def version(self) -> str:
        return self._version

    async def probe(self) -> tuple[bool, str, str | None]:
        binary = shutil.which(self._settings.vina_bin)
        if binary is None:
            return (
                False,
                "unavailable",
                f"Binary '{self._settings.vina_bin}' not found on PATH",
            )
        try:
            with tempfile.TemporaryDirectory(prefix="vina_probe_") as tmp:
                res = await run_subprocess_with_cleanup(
                    [binary, "--version"],
                    cwd=Path(tmp),
                    timeout_seconds=10.0,
                )
            combined = f"{res.stdout}\n{res.stderr}".strip()
            m = _VERSION_RE.search(combined)
            self._version = (
                m.group(1)
                if m
                else (combined.splitlines()[0][:64] if combined else "unknown")
            )
            if res.returncode == 0:
                return True, self._version, None
            return (
                False,
                self._version,
                f"vina --version exited with {res.returncode}: {combined[:200]}",
            )
        except Exception as exc:
            return False, "unavailable", str(exc)

    def build_command(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
    ) -> tuple[list[str], int, dict[int, Path]]:
        if not ligands:
            raise ValueError("ligands must not be empty")

        if options.exhaustiveness is not None:
            exhaustiveness = options.exhaustiveness
        elif options.search_mode is not None:
            exhaustiveness = _SEARCH_MODE_TO_CPU_EXHAUSTIVENESS[options.search_mode]
        else:
            exhaustiveness = 8

        cmd = [
            self._settings.vina_bin,
            "--receptor",
            str(receptor_pdbqt.resolve()),
            "--scoring",
            options.scoring,
            "--center_x",
            f"{pocket.center[0]:.3f}",
            "--center_y",
            f"{pocket.center[1]:.3f}",
            "--center_z",
            f"{pocket.center[2]:.3f}",
            "--size_x",
            f"{pocket.size[0]:.3f}",
            "--size_y",
            f"{pocket.size[1]:.3f}",
            "--size_z",
            f"{pocket.size[2]:.3f}",
            "--spacing",
            f"{self._settings.default_spacing:.4f}",
            "--exhaustiveness",
            str(exhaustiveness),
            "--num_modes",
            str(options.num_modes),
            "--energy_range",
            f"{options.energy_range:g}",
            "--seed",
            str(options.seed),
            "--cpu",
            str(self._settings.cpu_threads_per_job),
            "--verbosity",
            "1",
        ]

        expected_outputs: dict[int, Path] = {}
        if len(ligands) == 1:
            lig = ligands[0]
            out_file = out_dir / f"{lig.stem}_out.pdbqt"
            cmd.extend(
                [
                    "--ligand",
                    str(lig.pdbqt_path.resolve()),
                    "--out",
                    str(out_file.resolve()),
                ]
            )
            expected_outputs[lig.index] = out_file
        else:
            cmd.append("--batch")
            for lig in ligands:
                cmd.append(str(lig.pdbqt_path.resolve()))
                expected_outputs[lig.index] = out_dir / f"{lig.stem}_out.pdbqt"
            cmd.extend(["--dir", str(out_dir.resolve())])

        return cmd, exhaustiveness, expected_outputs

    async def dock_batch(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
    ) -> EngineBatchResult:
        if not ligands:
            raise ValueError("ligands must not be empty")
        deadline = time.monotonic() + options.timeout_seconds
        outcomes: dict[int, EngineLigandResult] = {}
        elapsed = 0.0
        result: EngineBatchResult | None = None
        timeout: EngineTimeoutError | None = None
        failure: EngineRuntimeError | None = None
        for lig in ligands:
            started = time.monotonic()
            budget = (
                options.timeout_seconds
                if len(ligands) == 1
                else min(
                    self._settings.per_ligand_cpu_timeout_seconds, deadline - started
                )
            )
            try:
                if budget <= 0:
                    raise EngineTimeoutError("Vina batch deadline exceeded")
                result = await self.dock_single_ligand(
                    receptor_pdbqt=receptor_pdbqt,
                    ligand=lig,
                    pocket=pocket,
                    out_dir=out_dir,
                    options=replace(options, timeout_seconds=budget),
                )
            except (EngineTimeoutError, EngineRuntimeError) as exc:
                elapsed += (time.monotonic() - started) * 1000
                if isinstance(exc, EngineTimeoutError):
                    timeout = exc
                else:
                    failure = exc
                outcomes[lig.index] = EngineLigandResult(
                    lig.index, lig.stem, error=str(exc), error_code=exc.error_code
                )
            else:
                elapsed += result.elapsed_ms
                outcomes.update(result.outcomes)
        if result is None:
            raise timeout or failure or EngineRuntimeError("No Vina poses")
        return replace(result, outcomes=outcomes, elapsed_ms=elapsed)

    async def dock_single_ligand(
        self,
        *,
        receptor_pdbqt: Path,
        ligand: LigandInputItem,
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
    ) -> EngineBatchResult:
        ligands = [ligand]
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd, exhaustiveness, expected_outputs = self.build_command(
            receptor_pdbqt=receptor_pdbqt,
            ligands=ligands,
            pocket=pocket,
            out_dir=out_dir,
            options=options,
        )
        res = await run_subprocess_with_cleanup(
            cmd,
            cwd=out_dir,
            timeout_seconds=options.timeout_seconds,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()[:500]
            raise EngineRuntimeError(
                f"AutoDock Vina failed with exit code {res.returncode}: {detail}",
                error_code="vina_runtime_error",
                details={"returncode": res.returncode, "stderr": detail},
            )

        try:
            parsed = parse_docked_pdbqt(
                expected_outputs[ligand.index].read_text(
                    encoding="utf-8", errors="replace"
                )
            )
        except (OSError, EngineRuntimeError) as exc:
            raise EngineRuntimeError(
                f"Invalid Vina output for '{ligand.stem}': {exc}",
                error_code="vina_runtime_error",
            ) from exc
        outcomes = {ligand.index: EngineLigandResult(ligand.index, ligand.stem, parsed)}
        return EngineBatchResult(
            engine_name=self.name,
            engine_version=self._version,
            effective_search_mode=None,
            effective_exhaustiveness=exhaustiveness,
            outcomes=outcomes,
            elapsed_ms=res.elapsed_ms,
        )
