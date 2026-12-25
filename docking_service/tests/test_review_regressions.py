from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import gemmi
import httpx
import pytest
from app import ligand_prep, receptor_prep, service
from app import pocket as pockets
from app.config import Settings
from app.engines import base
from app.engines.base import EngineRunOptions, LigandInputItem
from app.engines.router import EngineRouter, RoutedDockingResult, RouterCapabilities
from app.engines.unidock_gpu import UniDockGpuEngine
from app.engines.vina_cpu import VinaCpuEngine
from app.errors import (
    EngineRuntimeError,
    EngineTimeoutError,
    JobNotFoundError,
    LigandPrepError,
    ReceptorPrepError,
)
from app.jobs import JobManager
from app.ligand_prep import prepare_ligand_sync
from app.main import _run_with_disconnect_cancel, create_app
from app.pdbqt_parser import parse_docked_pdbqt
from app.rcsb import RawStructure, RCSBReceptorProvider
from app.receptor_prep import (
    PreparedReceptor,
    ReceptorCacheManager,
    _extract_structure_inventory,
    _load_cached_receptor,
)
from app.schemas import (
    BatchDockingData,
    BatchDockingRequest,
    BatchLigandOutcome,
    DockingMetadata,
    DockingRequest,
    PocketInfo,
    PocketSpec,
    ReceptorPrepOptions,
    TimingsMs,
)
from app.service import DockingOrchestrator
from benchmark_docking import _heavy_atom_rmsd_vs_crystal
from fastapi import Request
from pydantic import ValidationError
from rdkit import Chem


def _minimal_pdb_bytes() -> bytes:
    return (
        b"ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N\n"
        b"ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C\n"
        b"ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C\n"
        b"ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O\n"
        b"TER\nEND\n"
    )


@pytest.mark.asyncio
async def test_cancel_job_before_start_releases_slot_and_marks_cancelled(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        max_async_queue_size=1,
        run_gpu_self_test=False,
    )
    orch = DockingOrchestrator(cfg)
    orch.dock_batch = AsyncMock()  # type: ignore[method-assign]
    jm = JobManager(cfg, orch)

    req = BatchDockingRequest(
        pdb_id="1IEP", smiles_list=["CCO"], idempotency_key="early-cancel"
    )
    rec = jm.submit_batch_job(req)
    assert jm.in_flight == 1

    # Cancel immediately BEFORE event loop enters _run_job
    status = await jm.cancel_job(rec.job_id)
    assert status.status == "cancelled"
    assert status.error_code == "job_cancelled"
    assert status.finished_at is not None
    assert jm.in_flight == 0

    # Slot is genuinely free for another job
    req2 = BatchDockingRequest(pdb_id="1IEP", smiles_list=["CCC"])
    rec2 = jm.submit_batch_job(req2)
    await jm.cancel_job(rec2.job_id)
    assert jm.in_flight == 0


@pytest.mark.asyncio
async def test_async_batch_all_failed_sets_failed_status_preserving_results(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c", work_root=tmp_path / "w", run_gpu_self_test=False
    )
    orch = DockingOrchestrator(cfg)
    failed_batch = BatchDockingData(
        pdb_id="1IEP",
        total=1,
        succeeded=0,
        failed=1,
        results=[
            BatchLigandOutcome(
                index=0,
                smiles="INVALID",
                success=False,
                error="bad smiles",
                error_code="invalid_smiles",
            )
        ],
        metadata=DockingMetadata(
            engine_requested="cpu",
            engine_used="none",
            engine_version="none",
            scoring="vina",
            seed=42,
            pdb_id="1IEP",
            pocket=PocketInfo(
                source="explicit_box",
                center=(0.0, 0.0, 0.0),
                size=(20.0, 20.0, 20.0),
                grid_points=55**3,
            ),
            timings_ms=TimingsMs(total=1.0),
        ),
    )
    orch.dock_batch = AsyncMock(return_value=failed_batch)  # type: ignore[method-assign]
    jm = JobManager(cfg, orch)
    rec = jm.submit_batch_job(
        BatchDockingRequest(pdb_id="1IEP", smiles_list=["INVALID"])
    )
    assert rec.task is not None
    await rec.task

    st = jm.get_job(rec.job_id)
    assert st.status == "failed"
    assert st.error_code == "batch_all_failed"
    assert st.result is not None
    assert st.result.failed == 1


@pytest.mark.asyncio
async def test_rcsb_single_flight_survives_first_caller_disconnect(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c", work_root=tmp_path / "w", run_gpu_self_test=False
    )
    provider = RCSBReceptorProvider(cfg)
    download_calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def _fake_download(pdb_id: str) -> RawStructure:
        nonlocal download_calls
        download_calls += 1
        started.set()
        await release.wait()
        p = cfg.cache_dir / "raw_structures" / f"{pdb_id}.pdb"
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = _minimal_pdb_bytes()
        p.write_bytes(payload)
        return RawStructure(
            pdb_id=pdb_id,
            path=p,
            fmt="pdb",
            content_sha256=hashlib.sha256(payload).hexdigest(),
            cache_hit=False,
        )

    provider._download_and_cache = _fake_download  # type: ignore[method-assign]

    t1 = asyncio.create_task(provider.fetch_structure("1IEP"))
    await started.wait()
    t2 = asyncio.create_task(provider.fetch_structure("1IEP"))
    await asyncio.sleep(0)
    assert provider._inflight["1IEP"].waiters == 2
    # Disconnect caller 1 mid-download
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    assert download_calls == 1
    release.set()
    res = await t2
    assert res.pdb_id == "1IEP"
    assert download_calls == 1


def test_rcsb_evicts_corrupt_cached_html(tmp_path: Path) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c", work_root=tmp_path / "w", run_gpu_self_test=False
    )
    provider = RCSBReceptorProvider(cfg)
    bad = cfg.cache_dir / "raw_structures" / "1IEP.cif"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("<html><body>Proxy Error</body></html>", encoding="utf-8")

    assert provider._lookup_cached("1IEP") is None
    assert not bad.exists()


def test_receptor_cache_rejects_empty_or_mismatched_artifacts(tmp_path: Path) -> None:
    entry = tmp_path / "1IEP_deadbeef"
    entry.mkdir()
    (entry / "receptor.pdbqt").write_text("", encoding="utf-8")
    (entry / "clean_receptor.pdb").write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000\n", encoding="utf-8"
    )
    (entry / "meta.json").write_text(
        json.dumps(
            {
                "schema_version": "v2",
                "pdb_id": "1IEP",
                "receptor_hash": "deadbeef",
                "pdbqt_sha256": hashlib.sha256(b"").hexdigest(),
                "clean_pdb_sha256": "wrong",
                "cocrystal_ligands": [],
                "residue_coords": {},
                "protein_coords": [[0.0, 0.0, 0.0]],
                "prep_report": {},
            }
        ),
        encoding="utf-8",
    )
    assert (
        _load_cached_receptor(entry, expected_pdb_id="1IEP", expected_hash="deadbeef")
        is None
    )


def test_cofactor_not_selected_as_cocrystal_ligand_when_kept() -> None:
    pdb_lines = [
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
    ]
    # Add a 10-atom HEM cofactor and a 7-atom drug ligand DRG
    for i in range(10):
        pdb_lines.append(
            f"HETATM {10 + i:4d}  C{i:<2d} HEM A 500      {10.0 + i:7.3f}   0.000   0.000  1.00 20.00           C"
        )
    for i in range(7):
        pdb_lines.append(
            f"HETATM {30 + i:4d}  C{i:<2d} DRG A 600      {30.0 + i:7.3f}   0.000   0.000  1.00 20.00           C"
        )
    pdb_lines.append("END")
    st = gemmi.read_pdb_string("\n".join(pdb_lines))

    # Default keep_cofactors=True: HEM is retained in receptor, NOT listed as cocrystal ligand; DRG is selected
    _, ligs_keep, _, _, _, _ = _extract_structure_inventory(
        st, ReceptorPrepOptions(keep_cofactors=True)
    )
    assert [c.resname for c in ligs_keep] == ["DRG"]

    # keep_cofactors=False: HEM is stripped from receptor and available as cocrystal pocket candidate
    _, ligs_strip, _, _, _, _ = _extract_structure_inventory(
        st, ReceptorPrepOptions(keep_cofactors=False)
    )
    assert [c.resname for c in ligs_strip] == ["HEM", "DRG"]


def test_spacing_passed_to_engines_and_gpu_grid_limit_capped(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        Settings(
            cache_dir=tmp_path / "c",
            work_root=tmp_path / "w",
            gpu_max_grid_points=600_000,
        )

    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        default_spacing=0.5,
        run_gpu_self_test=False,
    )
    lig = LigandInputItem(
        index=0,
        stem="lig_000000",
        pdbqt_path=tmp_path / "lig.pdbqt",
        atom_count=10,
        torsion_count=2,
    )
    pocket = PocketInfo(
        source="explicit_box",
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        grid_points=41**3,
    )
    opts = EngineRunOptions(scoring="vina", num_modes=5, energy_range=3.0, seed=42)

    u_cmd, *_ = UniDockGpuEngine(cfg).build_command(
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[lig],
        pocket=pocket,
        out_dir=tmp_path / "o1",
        options=opts,
    )
    v_cmd, *_ = VinaCpuEngine(cfg).build_command(
        receptor_pdbqt=tmp_path / "rec.pdbqt",
        ligands=[lig],
        pocket=pocket,
        out_dir=tmp_path / "o2",
        options=opts,
    )
    assert "--spacing" in u_cmd and u_cmd[u_cmd.index("--spacing") + 1] == "0.5000"
    assert "--spacing" in v_cmd and v_cmd[v_cmd.index("--spacing") + 1] == "0.5000"


def test_pocket_spec_rejects_nan_and_inf() -> None:
    with pytest.raises(ValidationError):
        PocketSpec(
            mode="explicit_box", center=(0.0, 0.0, 0.0), size=(float("nan"), 20.0, 20.0)
        )
    with pytest.raises(ValidationError):
        PocketSpec(
            mode="explicit_box",
            center=(float("inf"), 0.0, 0.0),
            size=(20.0, 20.0, 20.0),
        )


def test_parse_docked_pdbqt_rejects_truncated_and_nan_coords() -> None:
    with pytest.raises(EngineRuntimeError):
        parse_docked_pdbqt(
            "MODEL 1\nREMARK VINA RESULT: -9.0 0.0 0.0\nATOM      1\nENDMDL\n"
        )
    with pytest.raises(EngineRuntimeError):
        parse_docked_pdbqt(
            "MODEL 1\nREMARK VINA RESULT: -9.0 0.0 0.0\n"
            "ATOM      1  C1  UNL     1         nan   2.000   3.000  1.00  0.00     0.000 C \n"
            "ENDMDL\n"
        )


def test_ligand_cache_does_not_leak_salt_warnings_and_warns_on_nondefault_ph(
    tmp_path: Path,
) -> None:
    salt = prepare_ligand_sync("CCO.[Na+]", seed=42, ph=7.4, cache_dir=tmp_path)
    assert any("disconnected fragments" in w for w in salt.warnings)

    pure = prepare_ligand_sync("CCO", seed=42, ph=7.4, cache_dir=tmp_path)
    assert pure.cache_hit is True
    assert not any("disconnected fragments" in w for w in pure.warnings)

    custom_ph = prepare_ligand_sync("CCO", seed=42, ph=5.0, cache_dir=tmp_path)
    assert custom_ph.cache_hit is True
    assert any("ph=5.00" in w for w in custom_ph.warnings)


@pytest.mark.asyncio
async def test_health_503_when_no_engines_and_hybrid_invalid_pdb_returns_422(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        default_backend="cpu",
        run_gpu_self_test=False,
    )
    orch = DockingOrchestrator(cfg)
    orch.router.capabilities = RouterCapabilities(
        False, "none", None, "no gpu", False, "none", "no cpu"
    )
    app = create_app(cfg, orchestrator=orch)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/health")
        assert h.status_code == 503
        assert h.json()["status"] == "unhealthy"

        r = await client.post(
            "/docking/",
            params={"pdb_id": "../../../etc"},
            json={"smiles": "CCO", "pdb_id": "1IEP"},
        )
        assert r.status_code == 422
        assert r.json()["error_code"] == "invalid_pdb_id"


@pytest.mark.asyncio
async def test_default_backend_honored_and_total_timeout_enforced(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        default_backend="cpu",
        job_timeout_seconds=5.0,
        run_gpu_self_test=False,
    )
    orch = DockingOrchestrator(cfg)

    async def _hang_fetch(_pdb_id: str, *, force_refresh: bool = False) -> RawStructure:
        await asyncio.sleep(5.0)
        raise AssertionError("unreachable")

    orch.provider.fetch_structure = _hang_fetch  # type: ignore[method-assign]
    with pytest.raises(EngineTimeoutError, match="exceeded total timeout"):
        await orch.dock_batch(
            BatchDockingRequest(pdb_id="1IEP", smiles_list=["CCO"]),
            timeout_seconds=0.15,
        )


@pytest.mark.asyncio
async def test_router_semaphore_released_and_timeout_does_not_leak_permit(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        gpu_concurrency=1,
        run_gpu_self_test=False,
    )
    router = EngineRouter(cfg)
    router.capabilities = RouterCapabilities(
        True, "1.2.0", "RTX 5080", None, True, "1.2.7", None
    )

    await router._gpu_sem.acquire()
    try:
        lig = LigandInputItem(
            index=0,
            stem="lig_000000",
            pdbqt_path=tmp_path / "lig.pdbqt",
            atom_count=10,
            torsion_count=2,
        )
        pocket = PocketInfo(
            source="explicit_box",
            center=(0.0, 0.0, 0.0),
            size=(20.0, 20.0, 20.0),
            grid_points=55**3,
        )
        opts = EngineRunOptions(
            scoring="vina", num_modes=1, energy_range=3.0, seed=42, timeout_seconds=1.0
        )
        with pytest.raises(EngineTimeoutError, match="GPU docking slot"):
            await router.execute(
                backend="gpu",
                receptor_pdbqt=tmp_path / "rec.pdbqt",
                ligands=[lig],
                pocket=pocket,
                work_dir=tmp_path / "w_sem",
                options=opts,
                deadline_monotonic=time.monotonic() + 0.6,
            )
    finally:
        router._gpu_sem.release()

    # Permit must be intact (value == 1)
    assert router._gpu_sem._value == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_broken_disconnect_probe(cancel: bool) -> None:
    request = Mock(spec=Request)
    request.is_disconnected = AsyncMock(side_effect=RuntimeError("receive failed"))
    finished = asyncio.Event()
    release = asyncio.Event()

    async def work() -> int:
        try:
            await release.wait()
            return 42
        finally:
            finished.set()

    task = asyncio.create_task(_run_with_disconnect_cancel(request, work()))
    async with asyncio.timeout(2):
        while not request.is_disconnected.await_count:
            await asyncio.sleep(0)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            assert await task == 42
    assert finished.is_set()


@pytest.mark.asyncio
async def test_cancel_during_timeout_reap(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = Mock(spec=asyncio.subprocess.Process, returncode=None)
    monkeypatch.setattr(base, "_kill_process_tree", Mock())
    started = asyncio.Event()
    release = asyncio.Event()

    async def wait() -> int:
        started.set()
        await release.wait()
        proc.returncode = -9
        return -9

    proc.wait = wait

    async def timeout(_: BatchDockingRequest, **kwargs: object) -> BatchDockingData:
        await base._terminate_and_reap(proc)
        raise EngineTimeoutError("timeout")

    orch = DockingOrchestrator(tmp_settings)
    monkeypatch.setattr(orch, "dock_batch", timeout)
    jm = JobManager(tmp_settings, orch)
    job = jm.submit_batch_job(BatchDockingRequest(pdb_id="1IEP", smiles_list=["CC"]))
    await asyncio.wait_for(started.wait(), 2)
    cancel = asyncio.create_task(jm.cancel_job(job.job_id))
    await asyncio.sleep(0)
    release.set()
    status = await cancel
    assert proc.returncode == -9
    assert (status.status, status.error_code) == ("cancelled", "job_cancelled")
    await orch.aclose()


def test_kill_group_after_parent_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = Mock(pid=77, returncode=0)
    os_mock = Mock()
    os_mock.name = "posix"
    monkeypatch.setattr(base, "os", os_mock)
    monkeypatch.setattr(base, "signal", Mock(SIGKILL=9))
    base._kill_process_tree(proc)
    os_mock.killpg.assert_called_once_with(77, 9)
    proc.kill.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [True, False])
@pytest.mark.parametrize("prepare", [True, False])
async def test_last_waiter_and_close(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch, close: bool, prepare: bool
) -> None:
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def worker(*args: object) -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)

    async def download(_: str) -> None:
        started.set()
        await asyncio.Event().wait()

    provider = RCSBReceptorProvider(tmp_settings)
    cache = ReceptorCacheManager(tmp_settings)
    monkeypatch.setattr(provider, "_download_and_cache", download)
    monkeypatch.setattr(receptor_prep, "_receptor_cache_key", lambda *_: "key")
    monkeypatch.setattr(receptor_prep, "_prepare_receptor_sync", worker)
    raw = RawStructure("1IEP", tmp_settings.cache_dir, "pdb", "hash", False)
    owner = cache if prepare else provider
    caller = asyncio.create_task(
        cache.prepare(raw, ReceptorPrepOptions())
        if prepare
        else provider.fetch_structure("1IEP")
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        task = next(iter(owner._inflight.values())).task
        if close:
            closing = asyncio.create_task(owner.aclose())
            await asyncio.sleep(0)
        else:
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
        assert task.cancelling() and not owner._inflight
        if prepare:
            assert not task.done()
    finally:
        release.set()
    if close:
        await closing
    else:
        await owner.aclose()
    assert task.cancelled()
    with pytest.raises(asyncio.CancelledError):
        await caller


def test_settings_limits() -> None:
    cfg = Settings(
        default_spacing=0.375049, cache_dir=Path("cache"), work_root=Path("work")
    )
    assert cfg.default_spacing == 0.375
    assert cfg.cache_dir == Path("cache").resolve() and cfg.work_root.is_absolute()
    with pytest.raises(ValidationError):
        Settings(gpu_max_ligand_atoms=301)
    with pytest.raises(ValidationError):
        Settings(gpu_max_ligand_torsions=49)
    with pytest.raises(ValidationError):
        Settings(default_spacing=float("nan"))


@pytest.mark.asyncio
async def test_grid_rounding_and_direct_guard(tmp_path: Path) -> None:
    cfg = Settings()
    spec = PocketSpec(mode="explicit_box", center=(0.0004,) * 3, size=(30.0004,) * 3)
    box = await pockets.resolve_pocket(Mock(), spec, cfg, timeout_seconds=1)
    assert box.grid_points == 81**3 and box.center == (0.0,) * 3
    box = box.model_copy(update={"size": (30.001,) * 3, "grid_points": 1})
    with pytest.raises(EngineRuntimeError, match="grid_limit"):
        UniDockGpuEngine(cfg).build_command(
            receptor_pdbqt=tmp_path / "rec",
            ligands=[LigandInputItem(0, "lig", tmp_path / "lig", 3, 1)],
            pocket=box,
            out_dir=tmp_path,
            options=EngineRunOptions("vina", 1, 3.0, 42),
        )


@pytest.mark.asyncio
async def test_fpocket_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(work_root=tmp_path, max_box_size_angstrom=12)
    path = tmp_path / "clean.pdb"
    path.write_bytes(_minimal_pdb_bytes())

    async def detect(
        cmd: list[str], *, cwd: Path, timeout_seconds: float
    ) -> base.SubprocessResult:
        out = cwd / "rec_out"
        (out / "pockets").mkdir(parents=True)
        (out / "rec_info.txt").write_bytes(b"Pocket 1 :\nScore : 1.0\n")
        (out / "pockets" / "pocket1_atm.pdb").write_bytes(path.read_bytes())
        return base.SubprocessResult(0, "", "", 1.0)

    monkeypatch.setattr(pockets.shutil, "which", lambda _: "fpocket")
    monkeypatch.setattr(pockets, "run_subprocess_with_cleanup", detect)
    box = await pockets._detect_pocket_fpocket(
        Mock(clean_pdb_path=path), cfg, padding=5, timeout_seconds=2
    )
    assert box and box.size == (12.0,) * 3


def test_lf_cache_writes(tmp_path: Path) -> None:
    for writer in (ligand_prep._atomic_write_text, receptor_prep._atomic_write_text):
        path = tmp_path / "cache"
        data = "ATOM\nEND\n"
        writer(path, data)
        assert (
            hashlib.sha256(path.read_bytes()).digest()
            == hashlib.sha256(data.encode()).digest()
        )


def test_canonical_ligand_and_singleflight(tmp_path: Path) -> None:
    first = prepare_ligand_sync("CCCO")
    assert first.pdbqt_text == prepare_ligand_sync("OCCC").pdbqt_text
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda s: prepare_ligand_sync(s, cache_dir=tmp_path),
                ["CCCO", "OCCC"] * 2,
            )
        )
    assert sum(not r.cache_hit for r in results) == 1
    assert all(r.pdbqt_text == first.pdbqt_text for r in results)


@pytest.mark.asyncio
async def test_smiles_item_length(tmp_settings: Settings) -> None:
    BatchDockingRequest(pdb_id="1IEP", smiles_list=["", "C" * 4096])
    transport = httpx.ASGITransport(app=create_app(tmp_settings))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for endpoint in ("/docking/batch", "/docking/jobs"):
            resp = await client.post(
                endpoint, json={"pdb_id": "1IEP", "smiles_list": ["C", "C" * 4097]}
            )
            assert resp.status_code == 422


_POSE = "MODEL 1\nREMARK VINA RESULT: -8 0 0\nATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C \nENDMDL\n"


@pytest.mark.parametrize("suffix", ["2.3e+", "0\nREMARK VINA RESULT: -7 0 0"])
def test_strict_result_line(suffix: str) -> None:
    with pytest.raises(EngineRuntimeError, match="Malformed|Duplicate"):
        parse_docked_pdbqt(_POSE.replace("-8 0 0", "-8 0 " + suffix))


def test_partial_rmsd_rejected() -> None:
    with pytest.raises(ValueError, match="Incomplete heavy-atom"):
        _heavy_atom_rmsd_vs_crystal(_POSE, Chem.MolFromSmiles("CC"))


def test_dropped_cofactor_removed_before_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protein = _minimal_pdb_bytes().decode()
    cof = "HETATM    5  FE  HEM A 500       1.000   2.000   3.000\n"
    clean = gemmi.read_pdb_string(
        cof + cof.replace("HETATM", "ATOM  ") + cof.replace("A 500", "B 500") + protein
    )
    monkeypatch.setattr(receptor_prep.gemmi, "read_structure", Mock())
    monkeypatch.setattr(
        receptor_prep,
        "_extract_structure_inventory",
        Mock(
            return_value=(
                clean,
                [],
                {},
                [],
                {"kept_cofactors": ["A:HEM:500", "B:HEM:500"]},
                [],
            )
        ),
    )
    monkeypatch.setattr(
        receptor_prep,
        "_convert_receptor_with_meeko",
        Mock(return_value=(cof.replace("A 500", "B 500") + protein, [])),
    )
    raw = RawStructure("1IEP", tmp_path / "raw.pdb", "pdb", "hash", False)
    rec = receptor_prep._prepare_receptor_sync(
        raw, ReceptorPrepOptions(run_pdbfixer=False), tmp_path, "key"
    )
    data = rec.clean_pdb_path.read_bytes()
    assert b"HEM A" not in data and b"HEM B" in data
    assert rec.prep_report["dropped_cofactors"] == ["A:HEM:500"]
    assert (
        json.loads((tmp_path / "meta.json").read_bytes())["clean_pdb_sha256"]
        == hashlib.sha256(data).hexdigest()
    )


@pytest.mark.asyncio
async def test_visualization_deadline(
    tmp_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch = DockingOrchestrator(tmp_settings)
    path = tmp_path / "rec.pdb"
    path.write_bytes(_minimal_pdb_bytes())
    rec = PreparedReceptor("1IEP", "key", path, path, [], {}, [], {}, False)
    monkeypatch.setattr(orch.provider, "fetch_structure", AsyncMock())
    monkeypatch.setattr(orch.receptor_cache, "prepare", AsyncMock(return_value=rec))
    monkeypatch.setattr(
        orch,
        "_prepare_single_ligand_async",
        AsyncMock(
            return_value=ligand_prep.PreparedLigand("C", "C", "text", 1, 0, False)
        ),
    )
    item = base.EngineLigandResult(0, "lig", parse_docked_pdbqt(_POSE))
    batch = base.EngineBatchResult("vina", "1", None, None, {0: item})
    monkeypatch.setattr(
        orch.router,
        "execute",
        AsyncMock(return_value=RoutedDockingResult(batch, None, 0.0)),
    )
    clock = Mock(wraps=time)
    clock.monotonic.return_value = 0.0
    monkeypatch.setattr(service, "time", clock)
    loop_thread = threading.get_ident()

    def render(pdb: str, pose: str) -> str:
        assert threading.get_ident() != loop_thread
        clock.monotonic.return_value = 11.0
        return "html"

    monkeypatch.setattr(service, "build_docking_visualization_b64", render)
    req = BatchDockingRequest(
        pdb_id="1IEP",
        smiles_list=["C"],
        include_visualization=True,
        pocket=PocketSpec(mode="explicit_box", center=(0.0,) * 3, size=(20.0,) * 3),
    )
    try:
        with pytest.raises(EngineTimeoutError):
            await orch.dock_batch(req, timeout_seconds=10.0)
    finally:
        await orch.aclose()


@pytest.mark.asyncio
async def test_probe_with_fine_spacing(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.engines import unidock_gpu

    cfg = Settings(default_spacing=0.0501, run_gpu_self_test=True)
    engine = UniDockGpuEngine(cfg)
    monkeypatch.setattr(unidock_gpu.shutil, "which", lambda _: "unidock")
    monkeypatch.setattr(engine, "_detect_gpu_name", AsyncMock(return_value="device"))
    monkeypatch.setattr(
        unidock_gpu,
        "run_subprocess_with_cleanup",
        AsyncMock(return_value=base.SubprocessResult(0, "1.2.0", "", 0.0)),
    )
    item = base.EngineLigandResult(0, "lig", parse_docked_pdbqt(_POSE))
    dock = AsyncMock(
        return_value=base.EngineBatchResult("unidock", "1", None, None, {0: item})
    )
    monkeypatch.setattr(engine, "dock_batch", dock)
    assert (await engine.probe())[0]
    box = dock.await_args.kwargs["pocket"]
    assert (
        box.grid_points
        == pockets.compute_grid_points(box.size, cfg.default_spacing)
        <= cfg.gpu_max_grid_points
    )


@pytest.mark.parametrize(
    ("prefix", "rebuilt", "removed"),
    [
        ("", {"A:298"}, "A:298"),
        ("Expected 2 paddings for (A:1, A:63)\n", {"A:298"}, "A:298"),
        ("", {"A:63"}, "A:63"),
        ("", {"A:63", "A:298"}, "A:298"),
        ("", None, "A:298"),
    ],
)
def test_meeko_padding_recovery(
    monkeypatch: pytest.MonkeyPatch, prefix: str, rebuilt: set[str] | None, removed: str
) -> None:
    import sys

    pdb = _minimal_pdb_bytes().decode()
    leu = "ATOM      5  CA  LEU A  63       1.000   2.000   3.000  1.00 20.00           C\n"
    tyr = "ATOM      6  CA  TYR A 298       2.000   2.000   3.000  1.00 20.00           C\n"
    pdb = pdb.replace("TER\n", leu + tyr + "TER\n")
    error = (
        prefix
        + "Expected 10 paddings for (A:63, A:298) with bonds [(15, 17), ...], but got 0"
    )
    meeko = Mock()
    monkeypatch.setitem(sys.modules, "meeko", meeko)
    build = meeko.Polymer.from_pdb_string
    build.side_effect = [RuntimeError("strict"), RuntimeError(error), object()]
    meeko.PDBQTWriterLegacy.write_string_from_polymer.return_value = "ATOM"
    _, skipped = receptor_prep._convert_receptor_with_meeko(
        pdb, [], rebuilt_residue_keys=rebuilt
    )
    assert skipped == [removed]
    assert build.call_args.args[0] == pdb.replace(
        tyr if removed == "A:298" else leu, ""
    )


@pytest.mark.parametrize(
    ("key", "columns"), [(":10", "   10 "), ("A:-1", "A  -1 "), ("A:100A", "A 100A")]
)
def test_meeko_padding_recovery_special_keys(
    monkeypatch: pytest.MonkeyPatch, key: str, columns: str
) -> None:
    import sys

    pdb = _minimal_pdb_bytes().decode()
    atom = (
        pdb.splitlines()[0]
        .replace("A   1 ", columns)
        .replace("ATOM      1", "ATOM      5")
    )
    meeko = Mock()
    monkeypatch.setitem(sys.modules, "meeko", meeko)
    build = meeko.Polymer.from_pdb_string
    build.side_effect = [
        RuntimeError("strict"),
        RuntimeError(f"Expected 2 paddings for ({key}, A:1)"),
        object(),
    ]
    meeko.PDBQTWriterLegacy.write_string_from_polymer.return_value = "ATOM"
    _, skipped = receptor_prep._convert_receptor_with_meeko(
        atom + "\n" + pdb, [], rebuilt_residue_keys={key}
    )
    assert skipped == [key]
    assert build.call_args.args[0] == pdb


def test_meeko_padding_recovery_exhausted_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    error = "Expected 10 paddings for (A:63, A:298)"
    rebuilt = {"A:298"}
    extract = receptor_prep._extract_bad_residue_key
    assert extract(error, {"A:298"}, rebuilt) == "A:63"
    assert extract(error, {"A:63", "A:298"}, rebuilt) is None

    pdb = _minimal_pdb_bytes().decode()
    atom = pdb.splitlines()[0]
    pair = [atom.replace("A   1", key) for key in ("A  63", "A 298")]
    meeko = Mock()
    monkeypatch.setitem(sys.modules, "meeko", meeko)
    build = meeko.Polymer.from_pdb_string
    build.side_effect = RuntimeError(error)
    with pytest.raises(ReceptorPrepError) as exc:
        receptor_prep._convert_receptor_with_meeko(
            "\n".join([*pair, pdb]), [], rebuilt_residue_keys=rebuilt
        )
    assert exc.value.error_code == "meeko_receptor_failed"
    assert build.call_count == 4
    assert build.call_args_list[2].args[0] == pair[0] + "\n" + pdb
    assert build.call_args.args[0] == pdb


def test_meeko_padding_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    meeko = Mock()
    monkeypatch.setitem(sys.modules, "meeko", meeko)
    build = meeko.Polymer.from_pdb_string
    atom = _minimal_pdb_bytes().decode().splitlines()[0]
    pdb = "\n".join(atom.replace("A   1", f"A{i:4}") for i in range(1, 13))
    build.side_effect = [RuntimeError("strict")] + [
        RuntimeError(f"Expected 2 paddings for (A:1, A:{i})") for i in range(2, 13)
    ]
    with pytest.raises(ReceptorPrepError) as error:
        receptor_prep._convert_receptor_with_meeko(pdb, [])
    assert error.value.error_code == "meeko_receptor_failed"
    assert build.call_count == 12


@pytest.mark.parametrize("rebuild", [True, False])
def test_pdbfixer_rebuilt_keys(monkeypatch: pytest.MonkeyPatch, rebuild: bool) -> None:
    import sys

    fixer = Mock(nonstandardResidues=[])
    first = Mock(id="298", insertionCode=" ")
    second = Mock(id="-2", insertionCode="B")
    first.chain.id = second.chain.id = "A"
    blank = Mock(id="10", insertionCode=" ")
    blank.chain.id = " "
    no_code = Mock(id=" 15 ", insertionCode=None)
    no_code.chain.id = " B "
    fixer.missingAtoms = {first: [1, 2], second: [3], blank: [4], no_code: [5]}
    monkeypatch.setitem(
        sys.modules, "pdbfixer", Mock(PDBFixer=Mock(return_value=fixer))
    )
    monkeypatch.setitem(sys.modules, "openmm.app", Mock())
    options = ReceptorPrepOptions()
    _, info = receptor_prep._run_pdbfixer_on_pdb_string(
        "", options, [], add_missing_atoms=rebuild
    )
    assert info["rebuilt_missing_atom_residues"] == (
        [":10", "A:-2B", "A:298", "B:15"] if rebuild else []
    )
    assert info["added_missing_heavy_atoms"] == (5 if rebuild else 0)
    assert info["pdbfixer_skipped_missing_atoms"] is not rebuild
    assert fixer.addMissingAtoms.call_count == int(rebuild)
    if not rebuild:
        assert fixer.missingAtoms == {}
    fixer.addMissingHydrogens.assert_called_once_with(pH=options.ph)


@pytest.mark.parametrize(
    "mode", ["disabled", "fallback", "no_atoms", "other_error", "both_fail", "success"]
)
def test_receptor_hydrogens_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    pdb = _minimal_pdb_bytes().decode()
    clean = gemmi.read_pdb_string(pdb)
    fallback = pdb.replace("1.458", "3.458")
    pdbqt = "REMARK converted\n" + fallback
    clean[0][0].name = "AA"
    monkeypatch.setattr(receptor_prep.gemmi, "read_structure", Mock())
    monkeypatch.setattr(
        receptor_prep,
        "_extract_structure_inventory",
        Mock(return_value=(clean, [], {}, [], {}, ["inventory"])),
    )
    calls = []
    count = 0 if mode == "no_atoms" else 3

    def fix(text, options, warnings, *, add_missing_atoms=True):
        calls.append((text, add_missing_atoms))
        warnings.append("first" if add_missing_atoms else "retry")
        added = count if add_missing_atoms else 0
        return (pdb.replace("1.458", "2.458") if added else fallback), {
            "added_missing_heavy_atoms": added,
            "rebuilt_missing_atom_residues": ["A:1"] if added else [],
            "pdbfixer_skipped_missing_atoms": not add_missing_atoms,
            "preserved_nonstandard": ["A:SEP:4"],
            "replaced_nonstandard": ["A:MSE:5->MET"],
        }

    code = "empty_receptor_pdbqt" if mode == "other_error" else "meeko_receptor_failed"

    def convert(text, warnings, **kwargs):
        if mode == "disabled":
            assert not kwargs
            raise ReceptorPrepError("failed", error_code=code)
        if len(calls) == 1:
            assert kwargs == ({"rebuilt_residue_keys": {"A:1"}} if count else {})
            if mode != "success":
                warnings.append("discard")
                raise ReceptorPrepError("failed", error_code=code)
        else:
            assert text == fallback and not kwargs
            if mode == "both_fail":
                raise RuntimeError("retry failed")
            return pdbqt, []
        return text, []

    monkeypatch.setattr(receptor_prep, "_run_pdbfixer_on_pdb_string", fix)
    monkeypatch.setattr(receptor_prep, "_convert_receptor_with_meeko", convert)
    raw = RawStructure("4PXZ", tmp_path / "raw.pdb", "pdb", "hash", False)
    options = ReceptorPrepOptions(run_pdbfixer=mode != "disabled")
    expected_calls = {"disabled": 0, "no_atoms": 1, "other_error": 1, "both_fail": 2}
    if mode in expected_calls:
        with pytest.raises(ReceptorPrepError) as error:
            receptor_prep._prepare_receptor_sync(raw, options, tmp_path, "key")
        assert error.value.error_code == code
        assert len(calls) == expected_calls[mode]
        assert not (tmp_path / "meta.json").exists()
        return

    rec = receptor_prep._prepare_receptor_sync(raw, options, tmp_path, "key")
    if mode == "success":
        assert len(calls) == 1
        assert rec.prep_report["rebuilt_missing_atom_residues"] == ["AA:1"]
        return
    assert calls == [(clean.make_pdb_string(), True), (clean.make_pdb_string(), False)]
    assert rec.prep_report["pdbfixer_skipped_missing_atoms"] is True
    assert rec.prep_report["added_missing_heavy_atoms"] == 0
    assert rec.prep_report["rebuilt_missing_atom_residues"] == []
    assert rec.prep_report["preserved_nonstandard"] == ["AA:SEP:4"]
    assert rec.prep_report["replaced_nonstandard"] == ["AA:MSE:5->MET"]
    assert len(rec.warnings) == 3
    assert "inventory" in rec.warnings and "retry" in rec.warnings
    assert any("hydrogens-only" in warning for warning in rec.warnings)
    data = rec.clean_pdb_path.read_bytes()
    assert data == fallback.encode()
    meta = json.loads((tmp_path / "meta.json").read_bytes())
    assert meta["clean_pdb_sha256"] == hashlib.sha256(data).hexdigest()
    assert rec.receptor_pdbqt_path.read_bytes() == pdbqt.encode()
    assert meta["pdbqt_sha256"] == hashlib.sha256(pdbqt.encode()).hexdigest()
    coords = [
        (0.0, 0.0, 0.0),
        (3.458, 0.0, 0.0),
        (2.009, 1.42, 0.0),
        (1.251, 2.39, 0.0),
    ]
    assert rec.residue_coords == {"AA:1": coords}
    assert rec.protein_coords == coords
    assert meta["protein_coords"] == [list(point) for point in coords]
    assert meta["residue_coords"] == {"AA:1": meta["protein_coords"]}
    assert meta["prep_report"] == rec.prep_report and meta["warnings"] == rec.warnings


def test_meeko_iterative_bad_residue_deletion_and_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    from app.errors import ReceptorPrepError

    good_pdb = _minimal_pdb_bytes().decode()
    bad_line_1 = "ATOM     10  NZ  LYS B 262       1.000   2.000   3.000  1.00 20.00           N\n"
    bad_line_2 = "ATOM     11  CA  SER A 100A      2.000   2.000   3.000  1.00 20.00           C\n"
    combined_pdb = good_pdb.replace("TER\n", bad_line_1 + bad_line_2 + "TER\n")

    seen_pdbs: list[str] = []

    class _FakePolymer:
        @staticmethod
        def from_pdb_string(
            pdb_string: str,
            *,
            default_altloc: str = "A",
            allow_bad_res: bool = False,
            forgive_extra_bonds: bool = False,
        ) -> object:
            seen_pdbs.append(pdb_string)
            if not allow_bad_res:
                raise RuntimeError("strict prep failed")
            if "LYS B 262" in pdb_string:
                raise RuntimeError(
                    "unable to build rdkit mol for residue LYS corresponding to key B:262"
                )
            if "SER A 100A" in pdb_string:
                raise RuntimeError(
                    "unable to build rdkit mol for residue SER corresponding to key A:100A"
                )
            return object()

    class _FakeWriter:
        @staticmethod
        def write_string_from_polymer(_polymer: object) -> tuple[str, bool, str]:
            return good_pdb, True, ""

    fake_meeko = types.SimpleNamespace(
        Polymer=_FakePolymer, PDBQTWriterLegacy=_FakeWriter, __version__="0.9.0"
    )
    monkeypatch.setitem(sys.modules, "meeko", fake_meeko)

    warnings: list[str] = []
    pdbqt, skipped = receptor_prep._convert_receptor_with_meeko(combined_pdb, warnings)
    assert "ATOM" in pdbqt
    assert skipped == ["B:262", "A:100A"]
    assert len(seen_pdbs) == 4
    assert "LYS B 262" not in seen_pdbs[2] and "SER A 100A" in seen_pdbs[2]
    assert "LYS B 262" not in seen_pdbs[3] and "SER A 100A" not in seen_pdbs[3]

    # Verify _prepare_receptor_sync strips skipped residues from clean_receptor.pdb and hashes match
    clean = gemmi.read_pdb_string(combined_pdb)
    monkeypatch.setattr(receptor_prep.gemmi, "read_structure", Mock())
    monkeypatch.setattr(
        receptor_prep,
        "_extract_structure_inventory",
        Mock(return_value=(clean, [], {}, [], {}, [])),
    )
    raw = RawStructure("2HZI", tmp_path / "raw.pdb", "pdb", "hash", False)
    rec = receptor_prep._prepare_receptor_sync(
        raw, ReceptorPrepOptions(run_pdbfixer=False), tmp_path, "key"
    )
    clean_bytes = rec.clean_pdb_path.read_bytes()
    assert b"LYS B 262" not in clean_bytes
    assert b"SER A 100A" not in clean_bytes
    assert b"ALA A   1" in clean_bytes
    assert rec.prep_report["skipped_bad_residues"] == ["B:262", "A:100A"]
    assert any("Skipped 2 malformed residue" in w for w in rec.warnings)
    assert (
        json.loads((tmp_path / "meta.json").read_bytes())["clean_pdb_sha256"]
        == hashlib.sha256(clean_bytes).hexdigest()
    )

    # Cap enforcement: >10 distinct failing residues must raise ReceptorPrepError
    many_bad_lines = "".join(
        f"ATOM   {100 + i:4d}  CA  LYS A{i:4d}       1.000   2.000   3.000  1.00 20.00           C\n"
        for i in range(1, 15)
    )
    many_bad_pdb = good_pdb.replace("TER\n", many_bad_lines + "TER\n")
    counter = 0

    class _TooManyBadPolymer:
        @staticmethod
        def from_pdb_string(*_args: object, **_kwargs: object) -> object:
            nonlocal counter
            counter += 1
            raise RuntimeError(
                f"unable to build rdkit mol for residue LYS corresponding to key A:{counter}"
            )

    monkeypatch.setitem(
        sys.modules,
        "meeko",
        types.SimpleNamespace(
            Polymer=_TooManyBadPolymer, PDBQTWriterLegacy=_FakeWriter
        ),
    )
    with pytest.raises(ReceptorPrepError) as exc_info:
        receptor_prep._convert_receptor_with_meeko(many_bad_pdb, [])
    assert exc_info.value.error_code == "meeko_receptor_failed"
    # 1 strict attempt + 11 fallback attempts (0..10 skipped keys -> stops before 11th)
    assert counter == 12


@pytest.mark.parametrize("name", ["TRP", "GLU", "ARG", "TYR", "PHE", "HIS"])
def test_free_amino_acid(name: str) -> None:
    atoms = "".join(
        f"HETATM{i:5}  C{i % 10}  {name} B 200       1.000   2.000   3.000  1.00 20.00           C\n"
        for i in range(5, 11)
    )
    st = gemmi.read_pdb_string(_minimal_pdb_bytes().decode().split("TER")[0] + atoms)
    clean, ligands, coords, protein, _, _ = _extract_structure_inventory(
        st, ReceptorPrepOptions()
    )
    assert [lig.resname for lig in ligands] == [name]
    assert (
        set(coords) == {"A:1"}
        and len(protein) == 4
        and name not in clean.make_pdb_string()
    )


def test_strip_links_and_terminators() -> None:
    atom = _minimal_pdb_bytes().decode().splitlines()[0]
    other = atom.replace(" A   1", "BA   1").replace("ATOM      1", "ATOM      2")
    text = "\n".join(
        [
            atom,
            "TER",
            "TER",
            other,
            "TER",
            "CONECT    1    2",
            "CONECT    2    1",
            "CONECT    1    3",
            "END",
        ]
    )
    assert receptor_prep._strip_pdb_residue_keys(text, {"BA:1"}) == "\n".join(
        [atom, "TER", "CONECT    1    3", "END"]
    )
    assert receptor_prep._strip_pdb_residue_keys(text, set()) == text


def test_chain_reconciliation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protein = _minimal_pdb_bytes().decode().split("TER")[0]
    cof = "HETATM    5  FE  HEM A 500       1.000   2.000   3.000  1.00 20.00          FE\n"
    st = gemmi.read_pdb_string(
        protein
        + cof
        + protein.replace(" A   1", " B   1")
        + cof.replace("A 500", "B 500")
    )
    st[0][0].name = "AA"
    st[0][1].name = "BA"
    path = tmp_path / "raw.cif"
    st.make_mmcif_document().write_file(str(path))

    def convert(pdb: str, _warnings: list[str]) -> tuple[str, list[str]]:
        names = [ch.name for ch in gemmi.read_pdb_string(pdb)[0]]
        assert len(set(names)) == 2 and all(len(n) == 1 for n in names)
        return receptor_prep._strip_pdb_residue_keys(
            pdb, {f"{names[1]}:1", f"{names[1]}:500"}
        ), [f"{names[1]}:1"]

    monkeypatch.setattr(receptor_prep, "_convert_receptor_with_meeko", convert)
    rec = receptor_prep._prepare_receptor_sync(
        RawStructure("1IEP", path, "cif", "sha", False),
        ReceptorPrepOptions(run_pdbfixer=False, keep_cofactors=True),
        tmp_path,
        "key",
    )
    assert rec.prep_report["kept_cofactors"] == ["AA:HEM:500"]
    assert rec.prep_report["dropped_cofactors"] == ["BA:HEM:500"]
    assert rec.prep_report["skipped_bad_residues"] == ["BA:1"]
    meta = json.loads((tmp_path / "meta.json").read_bytes())
    assert meta[
        "schema_version"
    ] == receptor_prep.RECEPTOR_CACHE_SCHEMA_VERSION and set(
        meta["residue_coords"]
    ) == {
        "AA:1",
        "AA:500",
    }
    assert len(meta["protein_coords"]) == len(rec.protein_coords) == 4


@pytest.mark.parametrize("group", ["&1", "o1", "a"])
def test_enhanced_stereo(group: str, monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = Mock()
    monkeypatch.setattr(ligand_prep, "_prepare_canonical", prepare)
    smiles = f"C[C@H](F)Cl |{group}:1|"
    if group == "a":
        prepare_ligand_sync(smiles)
        prepare.assert_called_once()
    else:
        with pytest.raises(LigandPrepError) as err:
            prepare_ligand_sync(smiles)
        assert err.value.error_code == "ambiguous_enhanced_stereo"
        prepare.assert_not_called()


@pytest.mark.parametrize("failed", [True, False])
def test_windows_tree(monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
    proc = Mock(pid=321, returncode=None)
    run = Mock(side_effect=OSError() if failed else None)
    monkeypatch.setattr(base, "os", Mock())
    base.os.name = "nt"
    monkeypatch.setattr(base.subprocess, "run", run)
    base._kill_process_tree(proc)
    assert run.call_args.args[0] == ["taskkill", "/PID", "321", "/T", "/F"]
    assert proc.kill.called == failed


@pytest.mark.asyncio
async def test_job_retention_and_keys(tmp_settings: Settings) -> None:
    manager = JobManager(tmp_settings, Mock(), max_retained_jobs=1)

    def request(key: str) -> BatchDockingRequest:
        return BatchDockingRequest(
            pdb_id="1IEP", smiles_list=["C"], idempotency_key=key
        )

    for blank in ("", "  "):
        with pytest.raises(ValidationError):
            request(blank)
    first = manager.submit_batch_job(request(" x "))
    assert manager.submit_batch_job(request("x")) is first
    await manager.cancel_job(first.job_id)
    second = manager.submit_batch_job(request("y"))
    await manager.cancel_job(second.job_id)
    with pytest.raises(JobNotFoundError):
        manager.get_job(first.job_id)
    assert manager.get_job(second.job_id).status == "cancelled"
    active = manager.submit_batch_job(request("x"))
    assert not (tmp_settings.cache_dir / "jobs" / f"{first.job_id}.json").exists()
    second.finished_at = second.last_accessed_at = 0
    manager.prune_expired()
    assert manager.get_job(active.job_id).status == "queued"
    assert not manager._idempotency_index.get("y")
    await manager.shutdown()


@pytest.mark.asyncio
async def test_caller_cancellation(tmp_settings: Settings) -> None:
    started, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def work(_: BatchDockingRequest, **kwargs: object) -> None:
        started.set()
        try:
            await asyncio.Future()
        finally:
            closing.set()
            await release.wait()

    manager = JobManager(tmp_settings, Mock(dock_batch=work))
    rec = manager.submit_batch_job(
        BatchDockingRequest(pdb_id="1IEP", smiles_list=["C"])
    )
    async with asyncio.timeout(3):
        await started.wait()
        caller = asyncio.create_task(manager.cancel_job(rec.job_id))
        await closing.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert rec.task and not rec.task.done()
        release.set()
        await asyncio.gather(rec.task, return_exceptions=True)
        assert manager.in_flight == 0


@pytest.mark.asyncio
async def test_periodic_cleanup(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(tmp_settings)
    monkeypatch.setattr(app.state.orchestrator.router, "startup_probe", AsyncMock())
    prune = Mock()
    monkeypatch.setattr(app.state.job_manager, "prune_expired", prune)
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0)
        prune.assert_called_once()
        task = next(
            t for t in asyncio.all_tasks() if t.get_name() == "prune-docking-jobs"
        )
    assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exists,hit,expected", [(False, False, 2), (True, False, 1), (True, True, 2)]
)
async def test_raw_retry(
    tmp_settings: Settings, tmp_path: Path, exists: bool, hit: bool, expected: int
) -> None:
    orch = DockingOrchestrator(tmp_settings)
    path = tmp_path / "raw.cif"
    if exists:
        path.touch()
    fetch = AsyncMock(return_value=RawStructure("1IEP", path, "cif", "sha", hit))
    orch.provider.fetch_structure = fetch
    orch.receptor_cache.prepare = AsyncMock(
        side_effect=ReceptorPrepError("bad", error_code="structure_parse_failed")
    )
    try:
        with pytest.raises(ReceptorPrepError):
            await orch.dock_batch(BatchDockingRequest(pdb_id="1IEP", smiles_list=["C"]))
        assert fetch.await_count == expected
        assert bool(fetch.await_args.kwargs.get("force_refresh")) == (expected == 2)
    finally:
        await orch.aclose()


@pytest.mark.asyncio
async def test_refresh_serialized_by_id(tmp_settings: Settings, tmp_path: Path) -> None:
    provider = RCSBReceptorProvider(tmp_settings)
    entered, release = asyncio.Event(), asyncio.Event()
    calls: list[str] = []

    async def download(key: str) -> RawStructure:
        calls.append(key)
        if len(calls) == 1:
            entered.set()
            await release.wait()
        return RawStructure(key, tmp_path / f"{key}.pdb", "pdb", "sha", False)

    provider._download_and_cache = download
    async with asyncio.timeout(5):
        first = asyncio.create_task(provider.fetch_structure("1IEP"))
        await entered.wait()
        refresh = asyncio.create_task(
            provider.fetch_structure("1iep", force_refresh=True)
        )
        await provider.fetch_structure("2ABC", force_refresh=True)
        assert calls == ["1IEP", "2ABC"]
        release.set()
        await asyncio.gather(first, refresh)
        assert calls == ["1IEP", "2ABC", "1IEP"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "single,seed", [(True, None), (False, None), (True, 7), (False, 7)]
)
async def test_seed_propagation(
    tmp_settings: Settings, tmp_path: Path, single: bool, seed: int | None
) -> None:
    cfg = Settings(
        cache_dir=tmp_settings.cache_dir,
        work_root=tmp_settings.work_root,
        default_seed=123,
    )
    orch = DockingOrchestrator(cfg)
    rec = PreparedReceptor("1IEP", "key", tmp_path, tmp_path, [], {}, [], {}, False)
    orch.provider.fetch_structure = AsyncMock()
    orch.receptor_cache.prepare = AsyncMock(return_value=rec)
    prep = AsyncMock(
        return_value=ligand_prep.PreparedLigand("C", "C", "text", 1, 0, False)
    )
    orch._prepare_single_ligand_async = prep
    item = base.EngineLigandResult(0, "lig", parse_docked_pdbqt(_POSE))
    batch = base.EngineBatchResult("vina", "1", None, None, {0: item})
    execute = AsyncMock(return_value=RoutedDockingResult(batch, None, 0.0))
    orch.router.execute = execute
    pocket = PocketSpec(mode="explicit_box", center=(0.0,) * 3, size=(20.0,) * 3)
    try:
        if single:
            result = await orch.dock_single(
                DockingRequest(
                    pdb_id="1IEP",
                    smiles="C",
                    pocket=pocket,
                    seed=seed,
                    include_visualization=False,
                )
            )
        else:
            result = await orch.dock_batch(
                BatchDockingRequest(
                    pdb_id="1IEP", smiles_list=["C"], pocket=pocket, seed=seed
                )
            )
        assert (
            result.metadata.seed
            == execute.await_args.kwargs["options"].seed
            == prep.await_args.kwargs["seed"]
            == (seed or 123)
        )
    finally:
        await orch.aclose()


@pytest.mark.parametrize(
    "length,names,explicit,extract",
    [
        (25, ["02J", "ALA", "VAL", "LEU", "PJE", "010"], False, True),
        (20, ["AAA"] + ["ALA"] * 14, False, True),
        (19, ["AAA"] + ["ALA"] * 5, False, False),
        (25, ["ALA"] * 6, False, False),
        (25, ["MSE", "TPO", "PTR", "SEP"], False, False),
        (25, ["PJE"] + ["ALA"] * 15, False, False),
        (25, ["PJE"] + ["ALA"] * 24, False, False),
        (25, ["02J", "ALA", "VAL", "LEU", "PJE", "010"], True, False),
    ],
)
def test_peptide_inventory(length, names, explicit, extract):
    st = gemmi.Structure()
    model = gemmi.Model("1")
    for label, seq in [("A", ["ALA"] * length), ("C", names)]:
        chain = gemmi.Chain(label)
        for i, name in enumerate(seq, 1):
            res = gemmi.Residue()
            res.name = name
            res.seqid = gemmi.SeqId(i, " ")
            res.entity_type = gemmi.EntityType.Polymer
            res.subchain = label
            for element, alt in [("C", "A"), ("C", "B"), ("H", "A")]:
                atom = gemmi.Atom()
                atom.name = element
                atom.element = gemmi.Element(element)
                atom.altloc = alt
                atom.pos = gemmi.Position(i, 0, 0 if alt == "A" else 1)
                res.add_atom(atom)
            chain.add_residue(res)
        model.add_chain(chain)
    st.add_model(model)
    clean, ligs, coords, protein, report, warnings = _extract_structure_inventory(
        st, ReceptorPrepOptions(chains=["A", "C"] if explicit else None)
    )
    if extract:
        assert [c.name for c in clean[0]] == ["A"]
        assert len(protein) == length and "C:1" not in coords
        (lig,) = ligs
        assert (lig.resname, lig.chain, lig.seq_id, lig.heavy_atom_count) == (
            "PEP_C",
            "C",
            f"1-{len(names)}",
            len(names),
        )
        assert lig.coords == [(i, 0, 0) for i in range(1, len(names) + 1)]
        unknown = "010,02J,PJE" if length == 25 else "AAA"
        assert report["extracted_peptide_ligands"] == [f"C:{len(names)}res:{unknown}"]
        assert any("co-crystal" in w for w in warnings)
    else:
        expected_names = ["MET" if n == "MSE" else n for n in names]
        assert [r.name for r in clean[0]["C"]] == expected_names
        assert not ligs and not report.get("extracted_peptide_ligands")


async def test_split_timeout_keeps_completed_poses_and_service_error(
    tmp_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    orch = DockingOrchestrator(tmp_settings)
    rec_path = tmp_path / "rec.pdb"
    rec = PreparedReceptor("1IEP", "key", rec_path, rec_path, [], {}, [], {}, False)
    monkeypatch.setattr(orch.provider, "fetch_structure", AsyncMock())
    monkeypatch.setattr(orch.receptor_cache, "prepare", AsyncMock(return_value=rec))
    monkeypatch.setattr(
        orch,
        "_prepare_single_ligand_async",
        AsyncMock(
            side_effect=[
                ligand_prep.PreparedLigand(smi, smi, "text", 1, tors, False)
                for smi, tors in [("C", 32), ("CC", 33), ("CCC", 35)]
            ]
        ),
    )
    orch.router.capabilities = RouterCapabilities(
        True, "1", "GPU", None, True, "2", None
    )
    pose = base.EngineLigandResult(0, "lig_000000", parse_docked_pdbqt(_POSE))
    gpu = base.EngineBatchResult(
        "unidock", "1", "balance", None, {0: pose}, gpu_name="GPU"
    )
    monkeypatch.setattr(
        orch.router.gpu_engine, "dock_batch", AsyncMock(return_value=gpu)
    )
    children = []
    spawn = asyncio.create_subprocess_exec

    async def record_child(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
        proc = await spawn(*args, **kwargs)
        children.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_child)

    async def stall(
        cmd: list[str], *, cwd: Path, timeout_seconds: float
    ) -> base.SubprocessResult:
        assert "--ligand" in cmd and 0 < timeout_seconds < 3
        target = Path(cmd[cmd.index("--out") + 1])
        if target.name == "lig_000001_out.pdbqt":
            target.write_text(_POSE)
            return base.SubprocessResult(0, "", "", 1.0)
        assert target.name == "lig_000002_out.pdbqt"
        script = (
            "from pathlib import Path; import time; "
            "Path('lig_000002_out.pdbqt').write_text('MODEL 1'); time.sleep(20)"
        )
        return await base.run_subprocess_with_cleanup(
            [sys.executable, "-c", script], cwd=cwd, timeout_seconds=timeout_seconds
        )

    monkeypatch.setattr("app.engines.vina_cpu.run_subprocess_with_cleanup", stall)
    req = BatchDockingRequest(
        pdb_id="1IEP",
        smiles_list=["C", "CC", "CCC"],
        backend="auto",
        pocket=PocketSpec(mode="explicit_box", center=(0.0,) * 3, size=(20.0,) * 3),
    )
    try:
        result = await orch.dock_batch(req, timeout_seconds=3)
    finally:
        await orch.aclose()
    assert len(children) == 1 and children[0].returncode is not None
    assert (result.succeeded, result.failed) == (2, 1)
    assert result.results[0].poses and result.results[1].poses
    assert result.results[2].error_code == "engine_timeout"
    assert result.metadata.engine_used == "unidock+vina"
    assert any("engine_timeout" in w for w in result.metadata.warnings)


@pytest.mark.parametrize(
    "scenario", ["queue", "queue_cap", "sync", "viz", "no_viz", "progress", "reap"]
)
async def test_batch_deadlines_and_progress(
    tmp_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    tmp_settings.prep_workers = 2
    tmp_settings.gpu_wave_size = 1
    tmp_settings.gpu_concurrency = 1
    tmp_settings.async_queue_wait_timeout_seconds = (
        0.1 if scenario == "queue_cap" else 1.0
    )
    orch = DockingOrchestrator(tmp_settings)
    rec_path = tmp_path / "clean.pdb"
    rec_path.write_text("PDB")
    rec = PreparedReceptor("1IEP", "key", rec_path, rec_path, [], {}, [], {}, False)
    monkeypatch.setattr(orch.provider, "fetch_structure", AsyncMock())
    monkeypatch.setattr(orch.receptor_cache, "prepare", AsyncMock(return_value=rec))
    orch.router.capabilities = RouterCapabilities(
        True, "1", "GPU", None, True, "2", None
    )
    active = peak = 0

    async def prep(smi: str, *, seed: int, ph: float) -> ligand_prep.PreparedLigand:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        if smi == "bad":
            raise LigandPrepError("bad")
        return ligand_prep.PreparedLigand(smi, smi, "text", 1, 0, False)

    monkeypatch.setattr(orch, "_prepare_single_ligand_async", prep)

    def pose(i: int, engine: str = "unidock") -> base.EngineBatchResult:
        return base.EngineBatchResult(
            engine,
            "1",
            None,
            None,
            {i: base.EngineLigandResult(i, str(i), parse_docked_pdbqt(_POSE))},
        )

    clock = Mock(wraps=time)
    clock.monotonic.return_value = time.monotonic()

    async def gpu(
        *, ligands: list[LigandInputItem], **kwargs: Any
    ) -> base.EngineBatchResult:
        idx = ligands[0].index
        if scenario == "reap" and idx == 1:
            try:
                await asyncio.sleep(5)
            finally:
                # Finish cleanup after the compute deadline, within the batch grace.
                await asyncio.sleep(0.105)
        if scenario == "progress" and idx == 1:
            raise EngineRuntimeError("CUDA")
        if scenario == "no_viz":
            clock.monotonic.return_value += 11.0
        return pose(idx)

    if scenario == "no_viz":
        monkeypatch.setattr(service, "time", clock)
    monkeypatch.setattr(orch.router.gpu_engine, "dock_batch", gpu)
    monkeypatch.setattr(
        orch.router.cpu_engine, "dock_batch", AsyncMock(return_value=pose(1, "vina"))
    )

    def render(*args: str) -> str:
        time.sleep(0.35)
        return "html"

    monkeypatch.setattr(service, "build_docking_visualization_b64", render)
    updates: list[dict[str, Any]] = []
    waiting = scenario in ("queue", "queue_cap", "sync", "reap")
    if waiting:
        await orch.router._gpu_sem.acquire()
        asyncio.get_running_loop().call_later(0.35, orch.router._gpu_sem.release)
    req = BatchDockingRequest(
        pdb_id="1IEP",
        smiles_list=["C", "CC", "bad", "CCC"]
        if scenario == "progress"
        else ["C", "CC"],
        include_visualization=scenario == "viz",
        pocket=PocketSpec(mode="explicit_box", center=(0.0,) * 3, size=(20.0,) * 3),
    )
    try:
        call = orch.dock_batch(
            req,
            timeout_seconds=0.22 if waiting or scenario == "viz" else 10.0,
            is_async_job=scenario not in ("sync", "no_viz"),
            progress_callback=updates.append,
        )
        if scenario in ("sync", "queue_cap"):
            with pytest.raises(EngineTimeoutError):
                await call
            return
        result = await call
        assert peak == 2
        if scenario in ("queue", "reap"):
            assert result.metadata.timings_ms.queue_wait > 220
        if scenario == "viz":
            assert any("skipped" in w for w in result.metadata.warnings)
            assert all(row.visualization is None for row in result.results)
        if scenario == "reap":
            assert (result.succeeded, result.failed) == (1, 1)
            assert result.results[0].poses
            assert result.results[1].error_code == "engine_timeout"
        elif scenario == "progress":
            assert result.metadata.engine_used == "unidock+vina"
            assert result.failed == 1 and result.succeeded == 3
        else:
            assert result.succeeded == 2
        completed = [u["completed"] for u in updates]
        assert completed == sorted(completed)
        assert set(completed) == set(range(result.total + 1))
        assert all(u["completed"] == u["succeeded"] + u["failed"] for u in updates)
        assert updates[-1]["succeeded"] == result.succeeded
    finally:
        await orch.aclose()


def test_supported_ions_and_gpcr_additives_and_mse_conversion() -> None:
    assert receptor_prep.SUPPORTED_IONS == frozenset(
        {"MG", "ZN", "CA", "FE", "MN", "CL"}
    )
    for excluded_ion in ("K", "NA", "CU"):
        assert excluded_ion not in receptor_prep.SUPPORTED_IONS
        assert excluded_ion in receptor_prep.SOLVENT_AND_BUFFER_RESNAMES

    # Build minimal PDB with MSE polymer residue, ZN (supported), NA/CU/K (excluded),
    # GPCR cholesterol CLR (excluded additive), and real drug CAU (co-crystal ligand).
    pdb_lines = [
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
        "HETATM    5  N   MSE A   2       3.300   1.500   0.000  1.00 20.00           N",
        "HETATM    6  CA  MSE A   2       4.000   2.800   0.000  1.00 20.00           C",
        "HETATM    7  SE  MSE A   2       5.500   2.800   0.000  1.00 20.00          SE",
        "HETATM    8 ZN   ZN  A 301      10.000   0.000   0.000  1.00 20.00          ZN",
        "HETATM    9 NA   NA  A 302      12.000   0.000   0.000  1.00 20.00          NA",
        "HETATM   10 CU   CU  A 303      14.000   0.000   0.000  1.00 20.00          CU",
        "HETATM   11  K   K   A 304      16.000   0.000   0.000  1.00 20.00           K",
    ]
    # 12-atom cholesterol CLR (must NOT hijack co-crystal pocket!)
    for i in range(12):
        pdb_lines.append(
            f"HETATM {20 + i:4d}  C{i:<2d} CLR A 401      {20.0 + i:7.3f}   0.000   0.000  1.00 20.00           C"
        )
    # 8-atom drug CAU (smaller than CLR, must still win!)
    for i in range(8):
        pdb_lines.append(
            f"HETATM {40 + i:4d}  C{i:<2d} CAU A 402      {40.0 + i:7.3f}   0.000   0.000  1.00 20.00           C"
        )
    # Free non-polymer MSE should still be dropped
    pdb_lines.append(
        "HETATM   60  SE  MSE B 900      80.000   0.000   0.000  1.00 20.00          SE"
    )
    pdb_lines.append("END")
    st = gemmi.read_pdb_string("\n".join(pdb_lines))
    st[0]["A"][1].entity_type = gemmi.EntityType.Polymer

    clean, ligs, _, _, report, _ = _extract_structure_inventory(
        st, ReceptorPrepOptions(run_pdbfixer=False)
    )
    assert [lig.resname for lig in ligs] == ["CAU"]
    assert report["kept_ions"] == ["A:ZN:301"]
    assert {"NA", "CU", "K", "CLR"}.issubset(set(report["removed_hetatms"]))

    met_res = clean[0]["A"][1]
    assert met_res.name == "MET"
    assert met_res.het_flag == "A"
    sd_atom = next(a for a in met_res if a.name.strip() == "SD")
    assert sd_atom.element == gemmi.Element("S")
    assert "MSE" not in clean.make_pdb_string()


def test_microheterogeneity_and_coherent_altloc_selection() -> None:
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")

    # Position 1: microheterogeneity ALA (occ 0.3, alt A) vs VAL (occ 0.7, alt B) -> VAL wins
    res_ala = gemmi.Residue()
    res_ala.name = "ALA"
    res_ala.seqid = gemmi.SeqId(1, " ")
    res_ala.entity_type = gemmi.EntityType.Polymer
    a1 = gemmi.Atom()
    a1.name, a1.element, a1.altloc, a1.occ = "CA", gemmi.Element("C"), "A", 0.3
    a1.pos = gemmi.Position(0, 0, 0)
    res_ala.add_atom(a1)
    chain.add_residue(res_ala)

    res_val = gemmi.Residue()
    res_val.name = "VAL"
    res_val.seqid = gemmi.SeqId(1, " ")
    res_val.entity_type = gemmi.EntityType.Polymer
    a2 = gemmi.Atom()
    a2.name, a2.element, a2.altloc, a2.occ = "CA", gemmi.Element("C"), "B", 0.7
    a2.pos = gemmi.Position(1, 0, 0)
    res_val.add_atom(a2)
    chain.add_residue(res_val)

    # Position 2: coherent per-residue altloc: B has higher mean occ (0.7 vs 0.3) even though
    # one atom CB has higher individual occ in A (0.55 vs 0.50); entire conformer B must win!
    res_arg = gemmi.Residue()
    res_arg.name = "ARG"
    res_arg.seqid = gemmi.SeqId(2, " ")
    res_arg.entity_type = gemmi.EntityType.Polymer
    for name, alt, occ, x in [
        ("CA", "\x00", 1.0, 2.0),
        ("CB", "A", 0.55, 10.0),
        ("CG", "A", 0.15, 11.0),
        ("CD", "A", 0.20, 12.0),
        ("CB", "B", 0.50, 20.0),
        ("CG", "B", 0.80, 21.0),
        ("CD", "B", 0.80, 22.0),
    ]:
        atom = gemmi.Atom()
        atom.name, atom.element, atom.altloc, atom.occ = (
            name,
            gemmi.Element("C"),
            alt,
            occ,
        )
        atom.pos = gemmi.Position(x, 0, 0)
        res_arg.add_atom(atom)
    chain.add_residue(res_arg)

    model.add_chain(chain)
    st.add_model(model)

    clean, _, _, _, _, warnings = _extract_structure_inventory(
        st, ReceptorPrepOptions()
    )
    assert [r.name for r in clean[0]["A"]] == ["VAL", "ARG"]
    assert any("microheterogeneity" in w.lower() for w in warnings)

    arg_atoms = {a.name: (a.pos.x, a.altloc) for a in clean[0]["A"][1]}
    assert arg_atoms == {
        "CA": (2.0, "\x00"),
        "CB": (20.0, "\x00"),
        "CG": (21.0, "\x00"),
        "CD": (22.0, "\x00"),
    }


def test_strip_phospho_excess_and_spurious_internal_h2_h3() -> None:
    pdb = (
        "ATOM      1  N   PTR A   1       0.000   0.000   0.000  1.00 20.00           N\n"
        "ATOM      2  H2  PTR A   1       0.500   0.000   0.000  1.00 20.00           H\n"
        "ATOM      3 HO2P PTR A   1       1.000   0.000   0.000  1.00 20.00           H\n"
        "ATOM      4  N   PTR A 216       2.000   0.000   0.000  1.00 20.00           N\n"
        "ATOM      5  H2  PTR A 216       2.500   0.000   0.000  1.00 20.00           H\n"
        "ATOM      6  H3  PTR A 216       2.600   0.000   0.000  1.00 20.00           H\n"
        "ATOM      7 HO3P PTR A 216       3.000   0.000   0.000  1.00 20.00           H\n"
        "ATOM      8 HOP2 TPO A 217       4.000   0.000   0.000  1.00 20.00           H\n"
        "TER\nEND\n"
    )
    cleaned, removed = receptor_prep._strip_phospho_excess_hydrogens(pdb)
    # N-terminal PTR A 1 keeps H2, loses HO2P; internal PTR A 216 loses H2, H3, HO3P; TPO A 217 loses HOP2.
    assert removed == 5
    assert "H2  PTR A   1" in cleaned
    assert "HO2P" not in cleaned and "HO3P" not in cleaned and "HOP2" not in cleaned
    assert "H2  PTR A 216" not in cleaned and "H3  PTR A 216" not in cleaned


def test_pdbfixer_his_fallback_ccd_disabled_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    his = Mock(id="11", insertionCode=" ")
    his.name = "HIS"
    his.chain.id = "A"
    lys = Mock(id="12", insertionCode=" ")
    lys.name = "LYS"
    lys.chain.id = "A"

    seen_ccd_result: list[object] = []

    def make_fixer(*_args: object, **_kwargs: object) -> Mock:
        f = Mock(nonstandardResidues=[])
        f.missingAtoms = {his: ["ND1", "CE1"], lys: ["NZ"]}
        f._downloadCCDDefinition = Mock(side_effect=AssertionError("network call!"))

        def add_h(*, pH: float) -> None:
            # Verify _downloadCCDDefinition was replaced with no-op BEFORE addMissingHydrogens
            seen_ccd_result.append(f._downloadCCDDefinition("PTR"))

        f.addMissingHydrogens.side_effect = add_h
        return f

    plat = Mock()
    fake_openmm = Mock()
    fake_openmm.Platform.getPlatformByName.return_value = plat
    monkeypatch.setitem(sys.modules, "openmm", fake_openmm)
    monkeypatch.setitem(sys.modules, "openmm.app", Mock())
    monkeypatch.setitem(sys.modules, "pdbfixer", Mock(PDBFixer=make_fixer))

    # Positive: ph=7.4 (> 6.5) hydrogens-only fallback retains ONLY HIS
    _, info_hi = receptor_prep._run_pdbfixer_on_pdb_string(
        "", ReceptorPrepOptions(ph=7.4), [], add_missing_atoms=False
    )
    assert info_hi["rebuilt_missing_atom_residues"] == ["A:11"]
    assert info_hi["added_missing_heavy_atoms"] == 2
    assert seen_ccd_result == [None]
    plat.setPropertyDefaultValue.assert_called_with("Threads", "1")

    # Negative: ph=6.5 (<= 6.5) hydrogens-only fallback clears HIS as well
    _, info_lo = receptor_prep._run_pdbfixer_on_pdb_string(
        "", ReceptorPrepOptions(ph=6.5), [], add_missing_atoms=False
    )
    assert info_lo["rebuilt_missing_atom_residues"] == []
    assert info_lo["added_missing_heavy_atoms"] == 0


def test_meeko_writer_error_chained_traceback_and_template_prefilter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    # 1. Chained traceback isolation in _extract_bad_residue_key
    chained = (
        "RuntimeError: unable to build rdkit mol for residue LYS corresponding to key A:10\n"
        "During handling of the above exception, another exception occurred:\n"
        "RuntimeError: unable to build rdkit mol for residue HIS corresponding to key B:42"
    )
    assert receptor_prep._extract_bad_residue_key(chained, set(), set()) == "B:42"

    # 2. _meeko_local_template_names reads residue_templates | ambiguous minus CU
    tpl_dir = tmp_path / "fake_meeko" / "data"
    tpl_dir.mkdir(parents=True)
    (tpl_dir / "residue_chem_templates.json").write_text(
        json.dumps(
            {
                "residue_templates": {"ALA": {}, "CU": {}, "PTR": {}},
                "ambiguous": {"HIS": {}},
            }
        ),
        encoding="utf-8",
    )
    fake_meeko_pkg = types.SimpleNamespace(
        __file__=str(tmp_path / "fake_meeko" / "__init__.py")
    )
    monkeypatch.setitem(sys.modules, "meeko", fake_meeko_pkg)
    receptor_prep._meeko_local_template_names.cache_clear()
    try:
        names = receptor_prep._meeko_local_template_names()
        assert {"ALA", "PTR", "HIS"}.issubset(names)
        assert "CU" not in names

        # 3. Pre-filter strips untemplated HEM/CU before Polymer.from_pdb_string AND active exc is cleared
        exc_states: list[object] = []
        seen_pdbs: list[str] = []

        class _Polymer:
            @staticmethod
            def from_pdb_string(pdb_string: str, **kwargs: object) -> object:
                exc_states.append(sys.exc_info()[1])
                seen_pdbs.append(pdb_string)
                if not kwargs.get("allow_bad_res"):
                    raise RuntimeError("strict fail")
                return object()

        class _BadWriter:
            @staticmethod
            def write_string_from_polymer(_polymer: object) -> str:
                raise ValueError("atom_type is None")

        fake_meeko_pkg.Polymer = _Polymer
        fake_meeko_pkg.PDBQTWriterLegacy = _BadWriter

        pdb = (
            _minimal_pdb_bytes().decode().replace("TER\n", "")
            # Untemplated HEM sharing seqnum A:1 with polymer ALA A:1 must NOT delete ALA A:1!
            + "HETATM    5  FE  HEM A   1       5.000   5.000   5.000  1.00 20.00          FE\n"
            + "HETATM    6  CU  CU  A 501       6.000   6.000   6.000  1.00 20.00          CU\n"
            + "END\n"
        )
        warnings: list[str] = []
        with pytest.raises(ReceptorPrepError) as exc_info:
            receptor_prep._convert_receptor_with_meeko(pdb, warnings)
        assert exc_info.value.error_code == "meeko_receptor_failed"
        assert "Meeko PDBQT export failed" in str(exc_info.value)
        assert exc_states == [None, None]
        assert all("HEM" not in p and "CU" not in p for p in seen_pdbs)
        assert all("ALA A   1" in p for p in seen_pdbs)
        assert any("untemplated" in w.lower() for w in warnings)
    finally:
        receptor_prep._meeko_local_template_names.cache_clear()


def test_too_many_chains_guard_raises_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = gemmi.Structure()
    model = gemmi.Model("1")
    for idx in range(65):
        ch = gemmi.Chain(f"C{idx:02d}")
        res = gemmi.Residue()
        res.name = "ALA"
        res.seqid = gemmi.SeqId(1, " ")
        res.entity_type = gemmi.EntityType.Polymer
        a = gemmi.Atom()
        a.name, a.element, a.pos = "CA", gemmi.Element("C"), gemmi.Position(idx, 0, 0)
        res.add_atom(a)
        ch.add_residue(res)
        model.add_chain(ch)
    st.add_model(model)
    path = tmp_path / "many.cif"
    st.make_mmcif_document().write_file(str(path))
    raw = RawStructure("1BIG", path, "cif", "sha", False)
    with pytest.raises(ReceptorPrepError) as exc:
        receptor_prep._prepare_receptor_sync(
            raw, ReceptorPrepOptions(run_pdbfixer=False), tmp_path, "key"
        )
    assert exc.value.error_code == "too_many_chains"


def test_boron_rejected_and_metal_salt_and_organic_counterions_stripped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert 5 not in ligand_prep.ALLOWED_LIGAND_ATOMIC_NUMS
    assert ligand_prep.LIGAND_CACHE_SCHEMA_VERSION == "v4"

    # Negative: Bortezomib (contains Boron) rejected immediately
    with pytest.raises(LigandPrepError) as exc:
        prepare_ligand_sync("CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O")
    assert exc.value.error_code == "unsupported_ligand_element"
    assert exc.value.details.get("unsupported_elements") == ["B"]

    # Negative: transition-metal organometallic drugs MUST NOT lose Pt/Au via MetalDisconnector!
    for organometallic_smi, expected_metal in (
        ("O=C1O[Pt](N)(N)OC(=O)C12CCC2", "Pt"),  # carboplatin
        ("O=C1O[Pt]2(OC1=O)NC1CCCCC1N2", "Pt"),  # oxaliplatin
        ("N[Pt](N)(Cl)Cl", "Pt"),  # cisplatin
        (
            "CC(=O)OC1C(OC(C)=O)C(OC(C)=O)C(COC(C)=O)OC1S[Au]P(CC)(CC)CC",
            "Au",
        ),  # auranofin
    ):
        with pytest.raises(LigandPrepError) as metal_exc:
            prepare_ligand_sync(organometallic_smi)
        assert metal_exc.value.error_code == "unsupported_ligand_element"
        assert expected_metal in metal_exc.value.details.get("unsupported_elements", [])

    # Positive: covalent alkali/alkaline-earth salts & pharmaceutical organic counterions
    captured: list[tuple[str, list[str]]] = []

    def fake_prepare_canonical(
        raw_smiles: str,
        canonical_smiles: str,
        seed: int,
        input_warnings: list[str],
        cache_file: Path | None,
    ) -> ligand_prep.PreparedLigand:
        captured.append((canonical_smiles, list(input_warnings)))
        return ligand_prep.PreparedLigand(
            raw_smiles, canonical_smiles, "ROOT\nENDROOT\n", 1, 0, False, input_warnings
        )

    monkeypatch.setattr(ligand_prep, "_prepare_canonical", fake_prepare_canonical)

    # Covalent Na, K, Ca, and thiolate alkali/alkaline-earth salts disconnected & stripped
    res_na = prepare_ligand_sync("CC(=O)O[Na]")
    assert res_na.canonical_smiles == "CC(=O)[O-]"
    assert any("disconnected fragments" in w for w in res_na.warnings)

    res_k = prepare_ligand_sync("O=C(O[K])c1ccccc1")
    assert res_k.canonical_smiles == "O=C([O-])c1ccccc1"

    res_ca = prepare_ligand_sync("CC(=O)O[Ca]OC(=O)C")
    assert res_ca.canonical_smiles == "CC(=O)[O-]"

    res_thiol = prepare_ligand_sync("CCS[Na]")
    assert res_thiol.canonical_smiles == "CC[S-]"

    # Small amine + heavier citrate counterion -> retains amine, strips citrate!
    res_cit = prepare_ligand_sync("CN1CCN(C)CC1.OC(=O)CC(O)(CC(=O)O)C(=O)O")
    assert res_cit.canonical_smiles == "CN1CCN(C)CC1"
    assert any("disconnected fragments" in w for w in res_cit.warnings)

    # Small ethanol + heavier tosylate counterion -> retains ethanol, strips tosylate!
    res_tos = prepare_ligand_sync("CCO.Cc1ccc(S(=O)(=O)O)cc1")
    assert res_tos.canonical_smiles == "CCO"

    # Negative: pure citric acid alone is preserved (dontRemoveEverything=True)
    res_pure_cit = prepare_ligand_sync("OC(=O)CC(O)(CC(=O)O)C(=O)O")
    assert res_pure_cit.canonical_smiles == "O=C(O)CC(O)(CC(=O)O)C(=O)O"


@pytest.mark.asyncio
async def test_steric_clash_positive_affinity_warning(
    tmp_settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch = DockingOrchestrator(tmp_settings)
    path = tmp_path / "rec.pdb"
    path.write_bytes(_minimal_pdb_bytes())
    rec = PreparedReceptor("1IEP", "key", path, path, [], {}, [], {}, False)
    monkeypatch.setattr(orch.provider, "fetch_structure", AsyncMock())
    monkeypatch.setattr(orch.receptor_cache, "prepare", AsyncMock(return_value=rec))
    monkeypatch.setattr(
        orch,
        "_prepare_single_ligand_async",
        AsyncMock(
            return_value=ligand_prep.PreparedLigand("C", "C", "text", 1, 0, False)
        ),
    )
    pos_pose = _POSE.replace("-8 0 0", "+5.4 0 0")
    neg_pose = _POSE
    pocket = PocketSpec(mode="explicit_box", center=(0.0,) * 3, size=(20.0,) * 3)
    try:
        # Single positive affinity -> emits steric clash warning
        batch_pos = base.EngineBatchResult(
            "vina",
            "1",
            None,
            None,
            {0: base.EngineLigandResult(0, "lig_000000", parse_docked_pdbqt(pos_pose))},
        )
        monkeypatch.setattr(
            orch.router,
            "execute",
            AsyncMock(return_value=RoutedDockingResult(batch_pos, None, 0.0)),
        )
        single = await orch.dock_single(
            DockingRequest(
                pdb_id="1IEP", smiles="C", pocket=pocket, include_visualization=False
            )
        )
        assert any("steric clash" in w.lower() for w in single.metadata.warnings)

        # Batch with 1/2 positive -> summarizes count
        batch_mix = base.EngineBatchResult(
            "vina",
            "1",
            None,
            None,
            {
                0: base.EngineLigandResult(
                    0, "lig_000000", parse_docked_pdbqt(pos_pose)
                ),
                1: base.EngineLigandResult(
                    1, "lig_000001", parse_docked_pdbqt(neg_pose)
                ),
            },
        )
        monkeypatch.setattr(
            orch.router,
            "execute",
            AsyncMock(return_value=RoutedDockingResult(batch_mix, None, 0.0)),
        )
        batch_res = await orch.dock_batch(
            BatchDockingRequest(pdb_id="1IEP", smiles_list=["C", "CC"], pocket=pocket)
        )
        assert any(
            "1/2" in w and "steric clash" in w.lower()
            for w in batch_res.metadata.warnings
        )

        # Negative check: all negative affinity -> no steric clash warning
        batch_neg = base.EngineBatchResult(
            "vina",
            "1",
            None,
            None,
            {0: base.EngineLigandResult(0, "lig_000000", parse_docked_pdbqt(neg_pose))},
        )
        monkeypatch.setattr(
            orch.router,
            "execute",
            AsyncMock(return_value=RoutedDockingResult(batch_neg, None, 0.0)),
        )
        ok_single = await orch.dock_single(
            DockingRequest(
                pdb_id="1IEP", smiles="C", pocket=pocket, include_visualization=False
            )
        )
        assert not any("steric clash" in w.lower() for w in ok_single.metadata.warnings)
    finally:
        await orch.aclose()


def test_polymer_and_cocrystal_ligand_sharing_seqnum_both_preserved() -> None:
    pdb_lines = [
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
    ]
    # Co-crystal drug DRG sharing exact (chain="A", seqnum=1, icode=" ") with polymer ALA A:1
    for i in range(8):
        pdb_lines.append(
            f"HETATM {10 + i:4d}  C{i:<2d} DRG A   1      {20.0 + i:7.3f}   0.000   0.000  1.00 20.00           C"
        )
    pdb_lines.append("END")
    st = gemmi.read_pdb_string("\n".join(pdb_lines))

    clean, ligs, _, protein, _, warnings = _extract_structure_inventory(
        st, ReceptorPrepOptions(run_pdbfixer=False)
    )
    assert [r.name for r in clean[0]["A"]] == ["ALA"]
    assert len(protein) == 4
    assert [lig.resname for lig in ligs] == ["DRG"]
    assert not any("microheterogeneity" in w.lower() for w in warnings)


def test_pdbfixer_auto_skips_massive_missing_sidechains_keeps_his(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from dataclasses import dataclass
    from types import ModuleType

    captured_missing: dict[str, int] = {}

    @dataclass(frozen=True)
    class FakeChain:
        id: str

    @dataclass(frozen=True)
    class FakeResidue:
        name: str
        chain: FakeChain
        id: str
        insertionCode: str = ""

    class FakeFixer:
        def __init__(self, pdbfile: object) -> None:
            self.nonstandardResidues: list[object] = []
            self.missingResidues: dict[object, object] = {}
            self.missingTerminals: dict[object, object] = {}
            self.missingAtoms: dict[FakeResidue, list[str]] = {}
            self.topology = object()
            self.positions = object()

        def findNonstandardResidues(self) -> None:
            pass

        def findMissingAtoms(self) -> None:
            self.missingAtoms = {
                FakeResidue(
                    name="HIS" if i == 0 else "LYS",
                    chain=FakeChain(id="A"),
                    id=str(i + 1),
                ): ["CG", "CD", "CE", "NZ"]
                for i in range(35)
            }

        def addMissingAtoms(self, seed: int | None = None) -> None:
            captured_missing["count"] = len(self.missingAtoms)
            captured_missing["his_only"] = int(
                all(r.name == "HIS" for r in self.missingAtoms)
            )

        def addMissingHydrogens(self, pH: float = 7.4) -> None:
            pass

    fake_pdbfixer = ModuleType("pdbfixer")
    fake_pdbfixer.PDBFixer = FakeFixer  # type: ignore[attr-defined]
    fake_openmm = ModuleType("openmm")
    fake_openmm_app = ModuleType("openmm.app")

    class FakePDBFile:
        @staticmethod
        def writeFile(
            topology: object, positions: object, buf: object, keepIds: bool = True
        ) -> None:
            buf.write(  # type: ignore[attr-defined]
                "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N\nEND\n"
            )

    fake_openmm_app.PDBFile = FakePDBFile  # type: ignore[attr-defined]
    fake_openmm.app = fake_openmm_app  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pdbfixer", fake_pdbfixer)
    monkeypatch.setitem(sys.modules, "openmm", fake_openmm)
    monkeypatch.setitem(sys.modules, "openmm.app", fake_openmm_app)

    warnings: list[str] = []
    _, info = receptor_prep._run_pdbfixer_on_pdb_string(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N\nEND\n",
        ReceptorPrepOptions(ph=7.4),
        warnings,
    )
    assert info["pdbfixer_skipped_missing_atoms"] is True
    assert info["added_missing_heavy_atoms"] == 4
    assert captured_missing == {"count": 1, "his_only": 1}
    assert any("exceed threshold" in w for w in warnings)


def test_restore_pdb_bfactors_alignment_clamping_and_alphafold_plddt_filter() -> None:
    # Build an AlphaFold-like structure with 55 confident core residues (pLDDT 92.5),
    # 5 disordered loop residues (pLDDT 31.2), an insertion code residue, hydrogens,
    # and extreme out-of-range B-factors to verify clamping and strict 6-char width.
    src_lines: list[str] = []
    zero_lines: list[str] = []
    serial = 1
    for resnum in range(1, 56):
        line_hi = (
            f"ATOM  {serial:5d}  CA  ALA A{resnum:4d}    "
            f"{float(resnum):8.3f}{10.0:8.3f}{10.0:8.3f}  1.00 92.50           C  "
        )
        src_lines.append(line_hi)
        zero_lines.append(f"{line_hi[:60]}  0.00{line_hi[66:]}")
        serial += 1
        # Hydrogen on the same residue with 0.00 B-factor must be ignored in residue mean
        h_line = (
            f"ATOM  {serial:5d}  H   ALA A{resnum:4d}    "
            f"{float(resnum):8.3f}{11.0:8.3f}{10.0:8.3f}  1.00  0.00           H  "
        )
        src_lines.append(h_line)
        zero_lines.append(h_line)
        serial += 1
    for resnum in range(56, 61):
        line_lo = (
            f"ATOM  {serial:5d}  CA  GLY A{resnum:4d}    "
            f"{float(resnum):8.3f}{40.0:8.3f}{40.0:8.3f}  1.00 31.20           C  "
        )
        src_lines.append(line_lo)
        zero_lines.append(f"{line_lo[:60]}  0.00{line_lo[66:]}")
        serial += 1
    # Insertion code residue
    icode_line = (
        f"ATOM  {serial:5d}  CA  SER A  61A   "
        f"{61.0:8.3f}{10.0:8.3f}{10.0:8.3f}  1.00 84.75           C  "
    )
    src_lines.append(icode_line)
    zero_lines.append(f"{icode_line[:60]}  0.00{icode_line[66:]}")
    src_lines.append("END")
    zero_lines.append("END")

    st = gemmi.read_pdb_string("\n".join(src_lines) + "\n")
    bfactors = receptor_prep._extract_residue_bfactors(st)
    assert bfactors[("A", "1", "")] == pytest.approx(92.5)
    assert bfactors[("A", "56", "")] == pytest.approx(31.2)
    assert bfactors[("A", "61", "A")] == pytest.approx(84.75)

    # Inject extreme values to verify strict clamping to [-99.99, 999.99] without column shift
    bfactors[("A", "1", "")] = 1234.5
    bfactors[("A", "2", "")] = -150.0
    restored = receptor_prep._restore_pdb_bfactors(
        "\n".join(zero_lines) + "\n", bfactors
    )

    restored_atoms = [ln for ln in restored.splitlines() if ln.startswith("ATOM  ")]
    assert restored_atoms[0][60:66] == "999.99"
    assert restored_atoms[0][76:78] == " C"
    assert len(restored_atoms[0]) == len(zero_lines[0])
    # Residue 2 heavy atom is at index 2 (index 1 is residue 1's H)
    assert restored_atoms[2][60:66] == "-99.99"
    assert restored_atoms[2][76:78] == " C"
    assert len(restored_atoms[2]) == len(zero_lines[2])
    # Insertion code residue restored cleanly without shifting element column
    assert restored_atoms[-1][60:66] == " 84.75"
    assert restored_atoms[-1][76:78] == " C"

    # End-to-end with AlphaFold pLDDT filter: 5 disordered residues (<50) are stripped
    # (plus residue 2 which was clamped to -99.99), while >=50 confident core residues remain
    filtered_pdb, did_filter = pockets._filter_alphafold_plddt_pdb(restored)
    assert did_filter is True
    kept_resnums = {
        (ln[21].strip(), ln[22:26].strip(), ln[26].strip())
        for ln in filtered_pdb.splitlines()
        if ln.startswith("ATOM  ") and ln[76:78].strip() != "H"
    }
    assert ("A", "3", "") in kept_resnums
    assert ("A", "61", "A") in kept_resnums
    for low_res in range(56, 61):
        assert ("A", str(low_res), "") not in kept_resnums

    # Negative: all-zero B-factors return empty dict and leave PDB untouched
    zero_st = gemmi.read_pdb_string("\n".join(zero_lines) + "\n")
    assert receptor_prep._extract_residue_bfactors(zero_st) == {}
    zero_text = "\n".join(zero_lines) + "\n"
    assert receptor_prep._restore_pdb_bfactors(zero_text, {}) == zero_text


@pytest.mark.parametrize("trigger_fallback", [False, True])
def test_prepare_receptor_restores_bfactors_normal_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trigger_fallback: bool,
) -> None:
    pdb_with_plddt = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 88.40           N  \n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 88.40           C  \n"
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 88.40           C  \n"
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 88.40           O  \n"
        "END\n"
    )
    pdb_zeroed = pdb_with_plddt.replace("88.40", " 0.00")
    raw_path = tmp_path / "AF-P00533-F1.pdb"
    raw_path.write_text(pdb_with_plddt, encoding="utf-8")

    def fake_pdbfixer(
        _clean_pdb: str,
        _opts: ReceptorPrepOptions,
        _warnings: list[str],
        *,
        add_missing_atoms: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        return pdb_zeroed, {
            "pdbfixer_used": True,
            "pdbfixer_skipped_missing_atoms": not add_missing_atoms,
            "added_missing_heavy_atoms": 2 if add_missing_atoms else 0,
            "rebuilt_missing_atom_residues": [],
        }

    meeko_calls = 0

    def fake_meeko(
        _pdb_text: str,
        _warnings: list[str],
        *,
        rebuilt_residue_keys: set[str] | None = None,
    ) -> tuple[str, list[str]]:
        nonlocal meeko_calls
        meeko_calls += 1
        if trigger_fallback and meeko_calls == 1:
            raise ReceptorPrepError("clash", error_code="meeko_receptor_failed")
        return pdb_zeroed, []

    monkeypatch.setattr(receptor_prep, "_run_pdbfixer_on_pdb_string", fake_pdbfixer)
    monkeypatch.setattr(receptor_prep, "_convert_receptor_with_meeko", fake_meeko)

    raw = RawStructure("AF-P00533-F1", raw_path, "pdb", "hash123", False)
    out_dir = tmp_path / f"cache_{trigger_fallback}"
    rec = receptor_prep._prepare_receptor_sync(
        raw, ReceptorPrepOptions(run_pdbfixer=True), out_dir, "rhash"
    )
    clean_text = rec.clean_pdb_path.read_text(encoding="utf-8")
    atom_lines = [ln for ln in clean_text.splitlines() if ln.startswith("ATOM  ")]
    assert len(atom_lines) == 4
    assert all(ln[60:66] == " 88.40" for ln in atom_lines)
    assert [ln[76:78].strip() for ln in atom_lines] == ["N", "C", "C", "O"]
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == "v8"
    assert meeko_calls == (2 if trigger_fallback else 1)
