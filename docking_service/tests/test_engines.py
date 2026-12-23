from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.config import Settings
from app.engines.base import (
    EngineBatchResult,
    EngineLigandResult,
    EngineRunOptions,
    LigandInputItem,
)
from app.engines.router import EngineRouter, RouterCapabilities
from app.engines.unidock_gpu import UniDockGpuEngine
from app.engines.vina_cpu import VinaCpuEngine
from app.errors import EngineRuntimeError, EngineTimeoutError, InputValidationError
from app.pdbqt_parser import ParsedDockingOutput
from app.schemas import PocketInfo, PoseResult


def _sample_ligand(
    tmp_path: Path, idx: int = 0, atoms: int = 20, tors: int = 5
) -> LigandInputItem:
    p = tmp_path / f"lig_{idx:06d}.pdbqt"
    p.write_text(
        "ROOT\nATOM      1  C1  UNL     1       1.000   2.000   3.000\nENDROOT\nTORSDOF 0\n",
        encoding="utf-8",
    )
    return LigandInputItem(
        index=idx,
        stem=f"lig_{idx:06d}",
        pdbqt_path=p,
        atom_count=atoms,
        torsion_count=tors,
    )


def _ok_result(engine_name: str, idx: int = 0) -> EngineBatchResult:
    parsed = ParsedDockingOutput(
        poses=[PoseResult(mode=1, affinity=-8.5, rmsd_low=0.0, rmsd_high=0.0)],
        affinity_map={"1": {"affinity": -8.5, "rmsd_low": 0.0, "rmsd_high": 0.0}},
        raw_pdbqt="MODEL 1\nREMARK VINA RESULT: -8.5 0 0\nATOM      1  C1  UNL     1       1.000   2.000   3.000\nENDMDL\n",
    )
    return EngineBatchResult(
        engine_name=engine_name,
        engine_version="test",
        effective_search_mode="balance" if engine_name == "unidock" else None,
        effective_exhaustiveness=None if engine_name == "unidock" else 8,
        outcomes={
            idx: EngineLigandResult(index=idx, stem=f"lig_{idx:06d}", parsed=parsed)
        },
    )


def test_unidock_always_uses_gpu_batch_even_for_single_ligand(
    tmp_path: Path, tmp_settings: Settings
) -> None:
    eng = UniDockGpuEngine(tmp_settings)
    lig = _sample_ligand(tmp_path, 0)
    pocket = PocketInfo(
        source="explicit_box",
        center=(1.0, 2.0, 3.0),
        size=(22.0, 22.0, 22.0),
        grid_points=60**3,
    )
    cmd, mode, exh, expected = eng.build_command(
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[lig],
        pocket=pocket,
        out_dir=tmp_path / "out",
        options=EngineRunOptions(
            scoring="vina", num_modes=9, energy_range=3.0, seed=42
        ),
    )
    assert "--gpu_batch" in cmd
    assert "--ligand" not in cmd
    assert "--dir" in cmd
    assert "--search_mode" in cmd and "--exhaustiveness" not in cmd
    assert mode == "balance" and exh is None
    assert expected[0].name == "lig_000000_out.pdbqt"


def test_vina_command_omits_log_and_switches_single_vs_batch(
    tmp_path: Path, tmp_settings: Settings
) -> None:
    eng = VinaCpuEngine(tmp_settings)
    pocket = PocketInfo(
        source="explicit_box",
        center=(1.0, 2.0, 3.0),
        size=(22.0, 22.0, 22.0),
        grid_points=60**3,
    )

    cmd_single, exh, _ = eng.build_command(
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[_sample_ligand(tmp_path, 0)],
        pocket=pocket,
        out_dir=tmp_path / "out",
        options=EngineRunOptions(
            scoring="vina", num_modes=9, energy_range=3.0, seed=42
        ),
    )
    assert "--log" not in cmd_single
    assert "--ligand" in cmd_single and "--out" in cmd_single
    assert exh == 8

    cmd_batch, _, expected = eng.build_command(
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[_sample_ligand(tmp_path, 0), _sample_ligand(tmp_path, 1)],
        pocket=pocket,
        out_dir=tmp_path / "out",
        options=EngineRunOptions(
            scoring="vinardo", num_modes=5, energy_range=3.0, seed=7, search_mode="fast"
        ),
    )
    assert (
        "--batch" in cmd_batch and "--dir" in cmd_batch and "--ligand" not in cmd_batch
    )
    assert len(expected) == 2


@pytest.mark.asyncio
async def test_router_grid_limit_and_controlled_fallback(
    tmp_path: Path, tmp_settings: Settings
) -> None:
    router = EngineRouter(tmp_settings)
    router.capabilities = RouterCapabilities(
        gpu_available=True,
        gpu_version="1.2.0",
        gpu_name="RTX 5080",
        gpu_error=None,
        cpu_available=True,
        cpu_version="1.2.7",
        cpu_error=None,
    )
    router.gpu_engine.dock_batch = AsyncMock(return_value=_ok_result("unidock"))  # type: ignore[method-assign]
    router.cpu_engine.dock_batch = AsyncMock(return_value=_ok_result("vina"))  # type: ignore[method-assign]

    lig = _sample_ligand(tmp_path, 0)
    opts = EngineRunOptions(
        scoring="vina", num_modes=5, energy_range=3.0, seed=42, timeout_seconds=20.0
    )
    big_pocket = PocketInfo(
        source="blind",
        center=(0.0, 0.0, 0.0),
        size=(40.0, 40.0, 40.0),
        grid_points=108**3,
    )

    # Strict GPU rejects oversized box with 422 InputValidationError (no silent shrink!)
    with pytest.raises(InputValidationError, match="grid"):
        await router.execute(
            backend="gpu",
            receptor_pdbqt=tmp_path / "rec.pdbqt",
            ligands=[lig],
            pocket=big_pocket,
            work_dir=tmp_path / "w1",
            options=opts,
            deadline_monotonic=time.monotonic() + 20.0,
        )

    # Auto routes oversized box cleanly to CPU Vina with explicit fallback_reason
    routed = await router.execute(
        backend="auto",
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[lig],
        pocket=big_pocket,
        work_dir=tmp_path / "w2",
        options=opts,
        deadline_monotonic=time.monotonic() + 20.0,
    )
    assert routed.batch_result.engine_name == "vina"
    assert (
        routed.fallback_reason
        and "box_exceeds_gpu_grid_limit" in routed.fallback_reason
    )

    # Runtime GPU crash triggers controlled fallback to CPU Vina in separate out_dir
    small_pocket = PocketInfo(
        source="explicit_box",
        center=(0.0, 0.0, 0.0),
        size=(22.0, 22.0, 22.0),
        grid_points=60**3,
    )
    router.gpu_engine.dock_batch = AsyncMock(
        side_effect=EngineRuntimeError("CUDA error 700")
    )  # type: ignore[method-assign]
    routed_fb = await router.execute(
        backend="auto",
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[lig],
        pocket=small_pocket,
        work_dir=tmp_path / "w3",
        options=opts,
        deadline_monotonic=time.monotonic() + 20.0,
    )
    assert routed_fb.batch_result.engine_name == "vina"
    assert (
        routed_fb.fallback_reason and "gpu_runtime_error" in routed_fb.fallback_reason
    )

    # GPU timeout must NOT trigger CPU fallback
    router.gpu_engine.dock_batch = AsyncMock(side_effect=EngineTimeoutError("timeout"))  # type: ignore[method-assign]
    with pytest.raises(EngineTimeoutError):
        await router.execute(
            backend="auto",
            receptor_pdbqt=tmp_path / "rec.pdbqt",
            ligands=[lig],
            pocket=small_pocket,
            work_dir=tmp_path / "w4",
            options=opts,
            deadline_monotonic=time.monotonic() + 20.0,
        )
