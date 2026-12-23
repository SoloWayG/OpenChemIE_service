from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Literal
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


@pytest.mark.parametrize("energy", [0.001, 3.0])
def test_energy_precision(
    tmp_settings: Settings, tmp_path: Path, energy: float
) -> None:
    for engine in (UniDockGpuEngine(tmp_settings), VinaCpuEngine(tmp_settings)):
        cmd = engine.build_command(
            receptor_pdbqt=tmp_path / "rec",
            ligands=[_sample_ligand(tmp_path)],
            pocket=PocketInfo(
                source="explicit_box",
                center=(0.0,) * 3,
                size=(20.0,) * 3,
                grid_points=60**3,
            ),
            out_dir=tmp_path,
            options=EngineRunOptions("vina", 5, energy, 42),
        )[0]
        assert float(cmd[cmd.index("--energy_range") + 1]) == energy


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [None, "", "bad", "valid"])
async def test_gpu_zero_or_partial(
    tmp_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output: str | None,
) -> None:
    router = EngineRouter(tmp_settings)
    router.capabilities = RouterCapabilities(
        gpu_available=True,
        gpu_version="1",
        gpu_name="GPU",
        gpu_error=None,
        cpu_available=True,
        cpu_version="1",
        cpu_error=None,
    )
    proc = AsyncMock()
    proc.return_value.returncode = 0
    monkeypatch.setattr("app.engines.unidock_gpu.run_subprocess_with_cleanup", proc)
    cpu = AsyncMock(return_value=_ok_result("vina"))
    monkeypatch.setattr(router.cpu_engine, "dock_batch", cpu)
    ligands = [_sample_ligand(tmp_path, i) for i in range(2)]
    if output is not None:
        out = tmp_path / "gpu_out"
        out.mkdir()
        (out / f"{ligands[0].stem}_out.pdbqt").write_text(
            "MODEL 1\nREMARK VINA RESULT: -8 0 0\nATOM      1  C1  UNL     1       1.000   2.000   3.000\nENDMDL\n"
            if output == "valid"
            else output
        )

    async def execute(backend: Literal["gpu", "auto"]) -> EngineBatchResult:
        return (
            await router.execute(
                backend=backend,
                receptor_pdbqt=tmp_path / "rec",
                ligands=ligands,
                pocket=PocketInfo(
                    source="explicit_box",
                    center=(0.0,) * 3,
                    size=(20.0,) * 3,
                    grid_points=60**3,
                ),
                work_dir=tmp_path,
                options=EngineRunOptions("vina", 5, 3.0, 42),
                deadline_monotonic=time.monotonic() + 10,
            )
        ).batch_result

    result = await execute("auto")
    if output == "valid":
        assert result.outcomes[0].parsed and result.outcomes[1].error
        cpu.assert_not_awaited()
    else:
        assert result.engine_name == "vina"
        with pytest.raises(EngineRuntimeError) as err:
            await execute("gpu")
        assert err.value.error_code == "gpu_empty_output"
        cpu.assert_awaited_once()


@pytest.mark.parametrize("count", [32, 33, 48, 49])
def test_branch_limit_reaches_gpu_guard(
    tmp_settings: Settings, tmp_path: Path, count: int
) -> None:
    from app.engines.unidock_gpu import gpu_incompatibility
    from app.pdbqt_parser import validate_input_ligand_pdbqt

    text = (
        "ROOT\nATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C\nENDROOT\n"
        + "BRANCH 1 2\nENDBRANCH 1 2\n" * count
        + "TORSDOF 0"
    )
    atoms, torsions = validate_input_ligand_pdbqt(text)
    pocket = PocketInfo(
        source="explicit_box", center=(0.0,) * 3, size=(20.0,) * 3, grid_points=60**3
    )
    reason = gpu_incompatibility(
        tmp_settings, pocket, [_sample_ligand(tmp_path, atoms=atoms, tors=torsions)]
    )
    assert bool(reason) == (count > tmp_settings.gpu_max_ligand_torsions)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "timeout",
        "runtime",
        "strict",
        "no_cpu",
        "fallback",
        "all_failed",
        "gpu_timeout",
        "cpu_only",
    ],
)
async def test_mixed_routing(tmp_settings, tmp_path, monkeypatch, case):
    assert tmp_settings.gpu_max_ligand_torsions == 32
    router = EngineRouter(tmp_settings)
    router.capabilities = RouterCapabilities(
        True, "1", "GPU", None, case != "no_cpu", "2", None
    )
    inputs = [_sample_ligand(tmp_path, i, tors=t) for i, t in enumerate([32, 35, 3, 7])]
    gpu_result = replace(_ok_result("unidock"), gpu_name="GPU", elapsed_ms=11.0)
    for i in (2, 3):
        gpu_result.outcomes.update(_ok_result("unidock", i).outcomes)
    gpu = AsyncMock(return_value=gpu_result)
    cpu = AsyncMock(return_value=replace(_ok_result("vina", 1), elapsed_ms=5.0))
    monkeypatch.setattr(router.gpu_engine, "dock_batch", gpu)
    monkeypatch.setattr(router.cpu_engine, "dock_batch", cpu)
    if case in ("timeout", "cpu_only"):
        cpu.side_effect = EngineTimeoutError("expired")
    elif case == "runtime":
        cpu.side_effect = EngineRuntimeError("crashed", error_code="vina_runtime_error")
    elif case in ("fallback", "all_failed"):
        gpu.side_effect = EngineRuntimeError("CUDA")
        fallback = replace(gpu_result, engine_name="vina", gpu_name=None)
        if case == "all_failed":
            fallback = replace(
                fallback,
                outcomes={
                    i: replace(item, parsed=None, error="missing")
                    for i, item in fallback.outcomes.items()
                },
            )
            cpu.side_effect = [fallback, EngineTimeoutError("expired")]
        else:
            cpu.side_effect = [fallback, _ok_result("vina", 1)]
    elif case == "gpu_timeout":
        gpu.side_effect = EngineTimeoutError("GPU timeout")
    call = router.execute(
        backend="gpu" if case == "strict" else "auto",
        receptor_pdbqt=tmp_path / "rec",
        ligands=[inputs[1]] if case == "cpu_only" else inputs,
        pocket=PocketInfo(
            source="explicit_box",
            center=(0.0,) * 3,
            size=(20.0,) * 3,
            grid_points=60**3,
        ),
        work_dir=tmp_path,
        options=EngineRunOptions("vina", 5, 3.0, 42),
        deadline_monotonic=time.monotonic() + 10,
    )
    if case in ("strict", "no_cpu"):
        with pytest.raises(InputValidationError) as err:
            await call
        assert err.value.error_code == "gpu_limit_exceeded"
        gpu.assert_not_awaited()
        cpu.assert_not_awaited()
        return
    if case == "all_failed":
        with pytest.raises(EngineTimeoutError):
            await call
        assert cpu.await_count == 2
        return
    if case in ("gpu_timeout", "cpu_only"):
        with pytest.raises(EngineTimeoutError):
            await call
        (cpu if case == "gpu_timeout" else gpu).assert_not_awaited()
        return
    routed = await call
    assert gpu.await_args.kwargs["ligands"] == [inputs[i] for i in (0, 2, 3)]
    assert cpu.await_args.kwargs["ligands"] == [inputs[1]]
    assert cpu.await_args.kwargs["out_dir"] == tmp_path / "cpu_split_out"
    assert (
        cpu.await_args.kwargs["options"].timeout_seconds
        < gpu.await_args.kwargs["options"].timeout_seconds
    )
    assert "split_gpu_cpu: 1/4" in routed.fallback_reason
    result = routed.batch_result
    assert list(result.outcomes) == [0, 1, 2, 3]
    if case == "fallback":
        assert (
            result.engine_name == "vina"
            and "gpu_runtime_error" in routed.fallback_reason
        )
        assert (
            cpu.await_args_list[0].kwargs["ligands"] == gpu.await_args.kwargs["ligands"]
        )
        return
    assert result.engine_name == "unidock+vina"
    assert result.gpu_name == "GPU"
    assert all(result.outcomes[i].parsed for i in (0, 2, 3))
    if case == "ok":
        assert result.elapsed_ms == 16.0
        assert result.outcomes[1].parsed
        assert result.engine_version == "unidock test; vina test"
    else:
        assert result.warnings
        assert result.outcomes[1].error_code == cpu.side_effect.error_code
