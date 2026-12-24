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
    cpu = AsyncMock(side_effect=[_ok_result("vina", i) for i in range(2)])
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
        assert [c.kwargs["ligands"] for c in cpu.await_args_list] == [
            [lig] for lig in ligands
        ]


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
async def test_mixed_routing(
    tmp_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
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
        if case == "all_failed":
            cpu.side_effect = [EngineRuntimeError("missing") for _ in range(3)] + [
                EngineTimeoutError("expired")
            ]
        else:
            cpu.side_effect = [_ok_result("vina", i) for i in (0, 2, 3, 1)]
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
        assert cpu.await_count == 4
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
        assert [c.kwargs["ligands"] for c in cpu.await_args_list] == [
            [inputs[i]] for i in (0, 2, 3, 1)
        ]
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


@pytest.mark.parametrize(
    "route", ["cpu", "unavailable", "grid", "torsion", "fallback", "split"]
)
@pytest.mark.parametrize("failure", ["partial", "timeout", "runtime"])
async def test_cpu_recovery_on_all_routes(
    tmp_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    failure: str,
) -> None:
    tmp_settings.per_ligand_cpu_timeout_seconds = 5
    router = EngineRouter(tmp_settings)
    router.capabilities = RouterCapabilities(
        route != "unavailable", "1", "GPU", None, True, "2", None
    )
    inputs = [
        _sample_ligand(
            tmp_path,
            i,
            tors=40 if route == "torsion" or (route == "split" and i > 0) else 2,
        )
        for i in range(4)
    ]
    gpu = AsyncMock(
        side_effect=EngineRuntimeError("CUDA") if route == "fallback" else None,
        return_value=_ok_result("unidock"),
    )
    monkeypatch.setattr(router.gpu_engine, "dock_batch", gpu)
    indices = range(1 if route == "split" else 0, 4)
    effects: list[EngineBatchResult | Exception] = []
    for i in indices:
        if failure == "partial" and i in (0, 3):
            effects.append(_ok_result("vina", i))
        elif i == 1 and failure != "runtime":
            effects.append(EngineTimeoutError("timeout"))
        else:
            effects.append(EngineRuntimeError("crash"))
    cpu = AsyncMock(side_effect=effects)
    monkeypatch.setattr(router.cpu_engine, "dock_batch", cpu)
    call = router.execute(
        backend="cpu" if route == "cpu" else "auto",
        ligands=inputs,
        receptor_pdbqt=tmp_path / "rec",
        work_dir=tmp_path,
        pocket=PocketInfo(
            source="explicit_box",
            center=(0.0,) * 3,
            size=((40.0 if route == "grid" else 20.0),) * 3,
            grid_points=55**3,
        ),
        options=EngineRunOptions("vina", 1, 3.0, 42),
        deadline_monotonic=time.monotonic() + 30,
    )
    if failure == "partial" or route == "split":
        result = (await call).batch_result
        assert result.outcomes[0].parsed
        assert result.outcomes[1].error_code == (
            "vina_runtime_error" if failure == "runtime" else "engine_timeout"
        )
        assert result.outcomes[2].error_code == "vina_runtime_error"
        assert bool(result.outcomes[3].parsed) == (failure == "partial")
    else:
        with pytest.raises(
            EngineTimeoutError if failure == "timeout" else EngineRuntimeError
        ):
            await call
    assert [c.kwargs["ligands"] for c in cpu.await_args_list] == [
        [inputs[i]] for i in indices
    ]
    assert all(c.kwargs["options"].timeout_seconds == 5 for c in cpu.await_args_list)


@pytest.mark.parametrize("case", ["two_cuda", "recover", "timeout", "short"])
async def test_gpu_wave_recovery(
    tmp_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    tmp_settings.gpu_wave_size = 1
    router = EngineRouter(tmp_settings)
    router.capabilities = RouterCapabilities(True, "1", "GPU", None, True, "2", None)
    inputs = [_sample_ligand(tmp_path, i) for i in range(4)]
    gpu = AsyncMock(
        side_effect=[
            _ok_result("unidock"),
            EngineTimeoutError("late")
            if case == "timeout"
            else EngineRuntimeError("CUDA"),
            EngineRuntimeError("CUDA")
            if case == "two_cuda"
            else _ok_result("unidock", 2),
            _ok_result("unidock", 3),
        ]
    )
    cpu = AsyncMock(side_effect=[_ok_result("vina", i) for i in (1, 2, 3)])
    monkeypatch.setattr(router.gpu_engine, "dock_batch", gpu)
    monkeypatch.setattr(router.cpu_engine, "dock_batch", cpu)
    result = (
        await router.execute(
            backend="auto",
            ligands=inputs,
            receptor_pdbqt=tmp_path / "rec",
            work_dir=tmp_path,
            pocket=PocketInfo(
                source="explicit_box",
                center=(0.0,) * 3,
                size=(20.0,) * 3,
                grid_points=55**3,
            ),
            options=EngineRunOptions("vina", 1, 3.0, 42),
            deadline_monotonic=time.monotonic() + (4 if case == "short" else 30),
        )
    ).batch_result
    assert result.outcomes[0].parsed and len(result.outcomes) == 4
    if case in ("short", "timeout"):
        assert gpu.await_count == 2 and not cpu.await_count
        assert all(result.outcomes[i].error for i in (1, 2, 3))
    else:
        assert gpu.await_count == (3 if case == "two_cuda" else 4)
        assert [c.kwargs["ligands"][0].index for c in cpu.await_args_list] == (
            [1, 2, 3] if case == "two_cuda" else [1]
        )
        assert result.engine_name == "unidock+vina"
        assert all(item.parsed for item in result.outcomes.values())


async def test_vina_per_ligand_direct(
    tmp_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.engines.base import SubprocessResult

    engine = VinaCpuEngine(tmp_settings)
    inputs = [_sample_ligand(tmp_path, i) for i in range(3)]
    budgets: list[float] = []

    async def run(
        cmd: list[str], *, cwd: Path, timeout_seconds: float
    ) -> SubprocessResult:
        budgets.append(timeout_seconds)
        if len(budgets) == 2:
            raise EngineTimeoutError("late")
        parsed = _ok_result("vina").outcomes[0].parsed
        assert parsed
        Path(cmd[cmd.index("--out") + 1]).write_text(parsed.raw_pdbqt)
        return SubprocessResult(0, "", "", 7.0)

    monkeypatch.setattr("app.engines.vina_cpu.run_subprocess_with_cleanup", run)
    for count in (3, 1):
        result = await engine.dock_batch(
            receptor_pdbqt=tmp_path / "rec",
            ligands=inputs[:count],
            out_dir=tmp_path,
            pocket=PocketInfo(
                source="explicit_box",
                center=(0.0,) * 3,
                size=(20.0,) * 3,
                grid_points=55**3,
            ),
            options=EngineRunOptions("vina", 1, 3.0, 42),
        )
        if count == 3:
            assert (
                result.elapsed_ms >= 14
                and result.outcomes[1].error_code == "engine_timeout"
            )
            assert result.outcomes[0].parsed and result.outcomes[2].parsed
    assert budgets == [120.0, 120.0, 120.0, 180.0]


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
async def test_waiting_single_runs_between_batch_waves(
    tmp_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["cpu", "gpu"],
) -> None:
    import asyncio
    from typing import Any

    from app.engines.router import RoutedDockingResult

    tmp_settings.gpu_wave_size = 1
    tmp_settings.gpu_concurrency = tmp_settings.cpu_concurrency = 1
    router = EngineRouter(tmp_settings)
    router.capabilities = RouterCapabilities(True, "1", "GPU", None, True, "2", None)
    inputs = [_sample_ligand(tmp_path, i) for i in range(3)]
    entered = asyncio.Event()
    release = asyncio.Event()
    order: list[int] = []

    async def dock(
        *, ligands: list[LigandInputItem], options: EngineRunOptions, **kwargs: Any
    ) -> EngineBatchResult:
        assert len(ligands) == 1
        i = ligands[0].index
        order.append(i)
        if i == 0:
            entered.set()
            await release.wait()
        if i == 2:
            assert options.timeout_seconds == 180.0
        return _ok_result("vina" if backend == "cpu" else "unidock", i)

    monkeypatch.setattr(
        router.cpu_engine if backend == "cpu" else router.gpu_engine, "dock_batch", dock
    )

    async def execute(items: list[LigandInputItem]) -> RoutedDockingResult:
        return await router.execute(
            backend=backend,
            ligands=items,
            receptor_pdbqt=tmp_path / "rec",
            work_dir=tmp_path,
            pocket=PocketInfo(
                source="explicit_box",
                center=(0.0,) * 3,
                size=(20.0,) * 3,
                grid_points=55**3,
            ),
            options=EngineRunOptions("vina", 1, 3.0, 42),
            deadline_monotonic=time.monotonic() + 200,
        )

    async with asyncio.timeout(3):
        batch = asyncio.create_task(execute(inputs[:2]))
        await entered.wait()
        single = asyncio.create_task(execute(inputs[2:]))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(batch, single)
    assert order == [0, 2, 1]
