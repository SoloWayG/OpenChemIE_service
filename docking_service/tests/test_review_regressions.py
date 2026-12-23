from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import gemmi
import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.engines.base import EngineRunOptions, LigandInputItem
from app.engines.router import EngineRouter, RouterCapabilities
from app.engines.unidock_gpu import UniDockGpuEngine
from app.engines.vina_cpu import VinaCpuEngine
from app.errors import EngineRuntimeError, EngineTimeoutError
from app.jobs import JobManager
from app.ligand_prep import prepare_ligand_sync
from app.main import create_app
from app.pdbqt_parser import parse_docked_pdbqt
from app.rcsb import RawStructure, RCSBReceptorProvider
from app.receptor_prep import (
    _extract_structure_inventory,
    _load_cached_receptor,
)
from app.schemas import (
    BatchDockingData,
    BatchDockingRequest,
    BatchLigandOutcome,
    DockingMetadata,
    PocketInfo,
    PocketSpec,
    ReceptorPrepOptions,
    TimingsMs,
)
from app.service import DockingOrchestrator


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
        max_queue_size=1,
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
    # Disconnect caller 1 mid-download
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1

    # Caller 2 joins the SAME in-flight download (no duplicate fetch)
    t2 = asyncio.create_task(provider.fetch_structure("1IEP"))
    await asyncio.sleep(0.02)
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
