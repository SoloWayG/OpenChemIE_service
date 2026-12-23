from __future__ import annotations

import logging
import math
import re
import shutil
import tempfile
from pathlib import Path

from ..config import Settings
from ..errors import EngineRuntimeError
from ..pdbqt_parser import parse_docked_pdbqt
from ..pocket import compute_grid_points, rounded_box
from ..schemas import PocketInfo, SearchModeChoice
from .base import (
    DockingEngine,
    EngineBatchResult,
    EngineLigandResult,
    EngineRunOptions,
    LigandInputItem,
    run_subprocess_with_cleanup,
)

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"Uni-Dock\s+v?([0-9]+\.[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)

# Minimal valid rigid receptor & ethanol ligand PDBQT fixture for real GPU kernel self-test
_SELF_TEST_RECEPTOR_PDBQT = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 N 
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00     0.000 C 
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00     0.000 C 
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00     0.000 OA
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.216  1.00  0.00     0.000 C 
ATOM      6  N   GLY A   2       3.325   1.550   0.000  1.00  0.00     0.000 N 
ATOM      7  CA  GLY A   2       4.000   2.840   0.000  1.00  0.00     0.000 C 
ATOM      8  C   GLY A   2       5.510   2.680   0.000  1.00  0.00     0.000 C 
ATOM      9  O   GLY A   2       6.050   1.580   0.000  1.00  0.00     0.000 OA
TER
"""

_SELF_TEST_LIGAND_PDBQT = """\
ROOT
ATOM      1  C1  UNL     1       5.000   5.000   5.000  1.00  0.00     0.000 C 
ATOM      2  C2  UNL     1       6.520   5.000   5.000  1.00  0.00     0.000 C 
ATOM      3  O1  UNL     1       7.000   6.330   5.000  1.00  0.00     0.000 OA
ATOM      4  H1  UNL     1       7.960   6.330   5.000  1.00  0.00     0.000 HD
ENDROOT
TORSDOF 0
"""


def pocket_gpu_incompatibility(settings: Settings, pocket: PocketInfo) -> str | None:
    grid = compute_grid_points(rounded_box(pocket.size), settings.default_spacing)
    if grid > settings.gpu_max_grid_points:
        return (
            f"box_exceeds_gpu_grid_limit: {grid} grid points > "
            f"Uni-Dock 1.2.0 max {settings.gpu_max_grid_points} (81^3)"
        )
    return None


def ligand_gpu_incompatibility(settings: Settings, lig: LigandInputItem) -> str | None:
    if lig.atom_count > settings.gpu_max_ligand_atoms:
        return f"ligand_exceeds_gpu_atom_limit: {lig.atom_count} > {settings.gpu_max_ligand_atoms}"
    if lig.torsion_count > settings.gpu_max_ligand_torsions:
        return f"ligand_exceeds_gpu_torsion_limit: {lig.torsion_count} > {settings.gpu_max_ligand_torsions}"
    return None


def gpu_incompatibility(
    settings: Settings, pocket: PocketInfo, ligands: list[LigandInputItem]
) -> str | None:
    """Return incompatibility reason if workload exceeds Uni-Dock 1.2.0 GPU hard limits."""
    if reason := pocket_gpu_incompatibility(settings, pocket):
        return reason
    for lig in ligands:
        if reason := ligand_gpu_incompatibility(settings, lig):
            return reason
    return None


class UniDockGpuEngine(DockingEngine):
    """Uni-Dock 1.2.0 CUDA GPU engine adapter.

    CRITICAL: Always invokes `--gpu_batch <lig...> --dir <out_dir>` even for a single ligand,
    because `--ligand` in Uni-Dock 1.2.0 falls back to the CPU code path (`main.cpp:901`).
    """

    name = "unidock"
    is_gpu = True

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._version = "unknown"
        self._gpu_name: str | None = None

    @property
    def version(self) -> str:
        return self._version

    @property
    def gpu_name(self) -> str | None:
        return self._gpu_name

    async def _detect_gpu_name(self) -> str | None:
        nvsmi = shutil.which("nvidia-smi")
        if nvsmi is None:
            return None
        try:
            with tempfile.TemporaryDirectory(prefix="nvsmi_") as tmp:
                res = await run_subprocess_with_cleanup(
                    [nvsmi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    cwd=Path(tmp),
                    timeout_seconds=5.0,
                )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip().splitlines()[0]
        except Exception:
            return None
        return None

    async def probe(self) -> tuple[bool, str, str | None]:
        binary = shutil.which(self._settings.unidock_bin)
        if binary is None:
            return (
                False,
                "unavailable",
                f"Binary '{self._settings.unidock_bin}' not found on PATH",
            )

        self._gpu_name = await self._detect_gpu_name()
        try:
            with tempfile.TemporaryDirectory(prefix="unidock_ver_") as tmp:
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
                else (combined.splitlines()[0][:64] if combined else "1.2.0")
            )
            if res.returncode != 0:
                return (
                    False,
                    self._version,
                    f"unidock --version exited {res.returncode}: {combined[:200]}",
                )
        except Exception as exc:
            return False, "unavailable", str(exc)

        if not self._settings.run_gpu_self_test:
            return True, self._version, None

        # Real minimal CUDA kernel self-test (NOT --score_only, which bypasses GPU search!)
        try:
            with tempfile.TemporaryDirectory(prefix="unidock_selftest_") as tmp:
                tmp_path = Path(tmp)
                rec_path = tmp_path / "rec.pdbqt"
                lig_path = tmp_path / "selftest_lig.pdbqt"
                out_dir = tmp_path / "out"
                out_dir.mkdir()
                rec_path.write_text(_SELF_TEST_RECEPTOR_PDBQT, encoding="utf-8")
                lig_path.write_text(_SELF_TEST_LIGAND_PDBQT, encoding="utf-8")

                spacing = self._settings.default_spacing
                limit = self._settings.gpu_max_grid_points
                intervals = min(78, math.floor(math.cbrt(limit)) - 1)
                dim = max(4.0, min(14.0, math.floor(intervals * spacing * 1000) / 1000))
                size = (dim, dim, dim)
                points = compute_grid_points(size, spacing)
                if points > limit:
                    raise EngineRuntimeError("GPU grid limit too small for self-test")
                pocket = PocketInfo(
                    source="explicit_box",
                    center=(3.0, 2.0, 2.0),
                    size=size,
                    grid_points=points,
                )
                opts = EngineRunOptions(
                    scoring="vina",
                    num_modes=1,
                    energy_range=3.0,
                    seed=42,
                    exhaustiveness=8,
                    timeout_seconds=self._settings.gpu_self_test_timeout_seconds,
                )
                result = await self.dock_batch(
                    receptor_pdbqt=rec_path,
                    ligands=[
                        LigandInputItem(
                            index=0,
                            stem="selftest_lig",
                            pdbqt_path=lig_path,
                            atom_count=4,
                            torsion_count=0,
                        )
                    ],
                    pocket=pocket,
                    out_dir=out_dir,
                    options=opts,
                )
                outcome = result.outcomes.get(0)
                if outcome is None or outcome.parsed is None:
                    err = outcome.error if outcome else "missing self-test output"
                    return (
                        False,
                        self._version,
                        f"GPU self-test produced no valid pose: {err}",
                    )
                return True, self._version, None
        except Exception as exc:
            return False, self._version, f"GPU self-test failed: {exc}"

    def build_command(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
    ) -> tuple[list[str], SearchModeChoice | None, int | None, dict[int, Path]]:
        if not ligands:
            raise ValueError("ligands must not be empty")

        reason = gpu_incompatibility(self._settings, pocket, ligands)
        if reason:
            raise EngineRuntimeError(reason)
        cmd = [
            self._settings.unidock_bin,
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
            "--num_modes",
            str(options.num_modes),
            "--energy_range",
            f"{options.energy_range:g}",
            "--seed",
            str(options.seed),
            "--verbosity",
            "1",
        ]

        # Never pass both --search_mode and --exhaustiveness (search_mode overwrites exhaustiveness)
        effective_search_mode: SearchModeChoice | None = None
        effective_exhaustiveness: int | None = None
        if options.exhaustiveness is not None:
            effective_exhaustiveness = options.exhaustiveness
            cmd.extend(["--exhaustiveness", str(options.exhaustiveness)])
        else:
            effective_search_mode = options.search_mode or "balance"
            cmd.extend(["--search_mode", effective_search_mode])

        cmd.append("--gpu_batch")
        expected_outputs: dict[int, Path] = {}
        for lig in ligands:
            cmd.append(str(lig.pdbqt_path.resolve()))
            expected_outputs[lig.index] = out_dir / f"{lig.stem}_out.pdbqt"

        cmd.extend(["--dir", str(out_dir.resolve())])
        return cmd, effective_search_mode, effective_exhaustiveness, expected_outputs

    async def dock_batch(
        self,
        *,
        receptor_pdbqt: Path,
        ligands: list[LigandInputItem],
        pocket: PocketInfo,
        out_dir: Path,
        options: EngineRunOptions,
    ) -> EngineBatchResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd, eff_mode, eff_exh, expected_outputs = self.build_command(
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
            detail = (res.stderr or res.stdout).strip()[:600]
            raise EngineRuntimeError(
                f"Uni-Dock GPU failed with exit code {res.returncode}: {detail}",
                error_code="unidock_runtime_error",
                details={"returncode": res.returncode, "stderr": detail},
            )

        outcomes: dict[int, EngineLigandResult] = {}
        for lig in ligands:
            out_file = expected_outputs[lig.index]
            if not out_file.is_file() or out_file.stat().st_size == 0:
                outcomes[lig.index] = EngineLigandResult(
                    index=lig.index,
                    stem=lig.stem,
                    error=f"Uni-Dock exited 0 but produced no output PDBQT for ligand '{lig.stem}'",
                )
                continue
            try:
                parsed = parse_docked_pdbqt(
                    out_file.read_text(encoding="utf-8", errors="replace")
                )
                outcomes[lig.index] = EngineLigandResult(
                    index=lig.index, stem=lig.stem, parsed=parsed
                )
            except Exception as exc:
                outcomes[lig.index] = EngineLigandResult(
                    index=lig.index,
                    stem=lig.stem,
                    error=f"Failed to parse Uni-Dock output for '{lig.stem}': {exc}",
                )

        if ligands and not any(item.parsed is not None for item in outcomes.values()):
            raise EngineRuntimeError(
                "Uni-Dock produced no valid poses", error_code="gpu_empty_output"
            )
        return EngineBatchResult(
            engine_name=self.name,
            engine_version=self._version,
            effective_search_mode=eff_mode,
            effective_exhaustiveness=eff_exh,
            outcomes=outcomes,
            gpu_name=self.gpu_name,
            elapsed_ms=res.elapsed_ms,
        )
