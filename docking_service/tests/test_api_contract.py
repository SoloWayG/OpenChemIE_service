from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import Settings
from app.engines.router import RouterCapabilities
from app.main import create_app
from app.schemas import (
    BatchDockingData,
    BatchLigandOutcome,
    DockingMetadata,
    PocketInfo,
    PoseResult,
    SingleDockingData,
    TimingsMs,
)
from app.service import DockingOrchestrator


def _mock_metadata() -> DockingMetadata:
    return DockingMetadata(
        engine_requested="auto",
        engine_used="unidock",
        engine_version="1.2.0",
        scoring="vina",
        search_mode="balance",
        seed=42,
        pdb_id="1IEP",
        pocket=PocketInfo(
            source="cocrystal_ligand",
            center=(1.0, 2.0, 3.0),
            size=(22.0, 22.0, 22.0),
            grid_points=60**3,
            ligand_resname="STI",
        ),
        timings_ms=TimingsMs(total=123.4),
    )


def _mock_single_data() -> SingleDockingData:
    return SingleDockingData(
        affinity={"1": {"affinity": -9.8, "rmsd_low": 0.0, "rmsd_high": 0.0}},
        visualization="PGh0bWw+PC9odG1sPg==",
        poses=[PoseResult(mode=1, affinity=-9.8, rmsd_low=0.0, rmsd_high=0.0)],
        metadata=_mock_metadata(),
    )


def _mock_batch_data(smiles_list: list[str]) -> BatchDockingData:
    rows = [
        BatchLigandOutcome(
            index=i,
            smiles=s,
            canonical_smiles=s,
            success=True,
            affinity={
                "1": {"affinity": -8.0 - i * 0.1, "rmsd_low": 0.0, "rmsd_high": 0.0}
            },
            best_affinity=-8.0 - i * 0.1,
            poses=[
                PoseResult(mode=1, affinity=-8.0 - i * 0.1, rmsd_low=0.0, rmsd_high=0.0)
            ],
        )
        for i, s in enumerate(smiles_list)
    ]
    return BatchDockingData(
        pdb_id="1IEP",
        total=len(rows),
        succeeded=len(rows),
        failed=0,
        results=rows,
        metadata=_mock_metadata(),
    )


@pytest.mark.asyncio
async def test_legacy_query_and_json_body_contract(tmp_settings: Settings) -> None:
    orch = DockingOrchestrator(tmp_settings)
    orch.router.startup_probe = AsyncMock(  # type: ignore[method-assign]
        return_value=RouterCapabilities(
            True, "1.2.0", "RTX 5080", None, True, "1.2.7", None
        )
    )
    orch.router.capabilities = RouterCapabilities(
        True, "1.2.0", "RTX 5080", None, True, "1.2.7", None
    )
    orch.dock_single = AsyncMock(return_value=_mock_single_data())  # type: ignore[method-assign]
    orch.dock_batch = AsyncMock(
        side_effect=lambda req, **_: _mock_batch_data(req.smiles_list)
    )  # type: ignore[method-assign]

    app = create_app(tmp_settings, orchestrator=orch)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Legacy query-only call (exact ChemServiceClient behavior)
        r_q = await client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1iep"})
        assert r_q.status_code == 200
        body = r_q.json()
        assert body["success"] is True
        assert body["data"]["affinity"]["1"]["affinity"] == pytest.approx(-9.8)
        assert body["data"]["visualization"] == "PGh0bWw+PC9odG1sPg=="

        # 2. JSON body call
        r_j = await client.post(
            "/docking/", json={"smiles": "CCO", "pdb_id": "1IEP", "backend": "gpu"}
        )
        assert r_j.status_code == 200

        # 3. Path traversal pdb_id rejected with 422
        r_bad = await client.post(
            "/docking/", params={"smiles": "CCO", "pdb_id": "../../../etc"}
        )
        assert r_bad.status_code == 422

        # 4. Conflicting query + body rejected with 422
        r_conf = await client.post(
            "/docking/",
            params={"smiles": "CCO", "pdb_id": "1IEP"},
            json={"smiles": "CCC", "pdb_id": "1IEP"},
        )
        assert r_conf.status_code == 422

        # 5. Async job submit + idempotency + 409 conflict
        j1 = await client.post(
            "/docking/jobs",
            json={
                "pdb_id": "1IEP",
                "smiles_list": ["CCO", "CCC"],
                "idempotency_key": "k1",
            },
        )
        assert j1.status_code == 202
        job_id = j1.json()["job_id"]

        j1_dup = await client.post(
            "/docking/jobs",
            json={
                "pdb_id": "1IEP",
                "smiles_list": ["CCO", "CCC"],
                "idempotency_key": "k1",
            },
        )
        assert j1_dup.status_code == 202
        assert j1_dup.json()["job_id"] == job_id

        j1_conflict = await client.post(
            "/docking/jobs",
            json={"pdb_id": "1IEP", "smiles_list": ["CCCC"], "idempotency_key": "k1"},
        )
        assert j1_conflict.status_code == 409

        await asyncio.sleep(0.05)
        st = await client.get(f"/docking/jobs/{job_id}")
        assert st.status_code == 200
        assert st.json()["status"] == "succeeded"
        assert st.json()["result"]["succeeded"] == 2


@pytest.mark.asyncio
async def test_async_job_cancellation_and_queue_limit(tmp_path: Path) -> None:
    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        max_queue_size=1,
        run_gpu_self_test=False,
    )
    orch = DockingOrchestrator(cfg)
    started = asyncio.Event()

    async def _slow_batch(_req, **_kwargs):
        started.set()
        await asyncio.sleep(30)
        return _mock_batch_data(["CCO"])

    orch.dock_batch = _slow_batch  # type: ignore[method-assign]
    app = create_app(cfg, orchestrator=orch)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post(
            "/docking/jobs", json={"pdb_id": "1IEP", "smiles_list": ["CCO"]}
        )
        assert r1.status_code == 202
        await started.wait()

        # Second job hits max_queue_size=1 -> 429
        r2 = await client.post(
            "/docking/jobs", json={"pdb_id": "1IEP", "smiles_list": ["CCC"]}
        )
        assert r2.status_code == 429

        # Cancel job 1 -> cancelled and frees queue slot
        job_id = r1.json()["job_id"]
        rc = await client.delete(f"/docking/jobs/{job_id}")
        assert rc.status_code == 200
        assert rc.json()["status"] == "cancelled"
