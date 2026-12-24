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
        max_async_queue_size=1,
        max_queue_size=1,
        run_gpu_self_test=False,
    )
    orch = DockingOrchestrator(cfg)
    started = asyncio.Event()

    async def _slow_batch(_req: object, **_kwargs: object) -> BatchDockingData:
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
        await asyncio.wait_for(started.wait(), 2)
        manager = app.state.job_manager
        manager.acquire_sync_slot()
        health = (await client.get("/health")).json()
        assert health["in_flight"] == 2
        assert (
            health["sync_in_flight"]
            == health["async_in_flight"]
            == health["max_async_queue_size"]
            == 1
        )
        limits = (await client.get("/capabilities")).json()["limits"]
        for key in (
            "max_async_batch_size",
            "max_async_queue_size",
            "per_ligand_cpu_timeout_seconds",
            "gpu_wave_size",
            "max_async_job_timeout_seconds",
            "async_queue_wait_timeout_seconds",
        ):
            assert limits[key] == getattr(cfg, key)
        assert (
            await client.post(
                "/docking/batch", json={"pdb_id": "1IEP", "smiles_list": ["CC"]}
            )
        ).status_code == 429
        manager.release_sync_slot()

        # Second job hits max_async_queue_size=1 -> 429
        r2 = await client.post(
            "/docking/jobs", json={"pdb_id": "1IEP", "smiles_list": ["CCC"]}
        )
        assert r2.status_code == 429

        # Cancel job 1 -> cancelled and frees queue slot
        job_id = r1.json()["job_id"]
        rc = await client.delete(f"/docking/jobs/{job_id}")
        assert rc.status_code == 200
        assert rc.json()["status"] == "cancelled"


@pytest.mark.parametrize(("count", "budget"), [(2, 240.0), (1024, 7200.0)])
async def test_job_budget_persistence_and_restart(
    tmp_settings: Settings, count: int, budget: float
) -> None:
    import json
    from unittest.mock import Mock

    from app.errors import IdempotencyConflictError, JobNotFoundError
    from app.jobs import JobManager
    from app.schemas import BatchDockingRequest

    req = BatchDockingRequest(
        pdb_id="1IEP", smiles_list=["CC"] * count, idempotency_key="persistent"
    )
    data = _mock_batch_data(req.smiles_list)
    data.results[0].visualization = "base64-secret"
    work = AsyncMock(return_value=data)
    orch = Mock(dock_batch=work)
    manager = JobManager(tmp_settings, orch)
    rec = manager.submit_batch_job(req)
    assert rec.total == count and rec.stage == "queued"
    assert rec.created_at == rec.updated_at == rec.last_accessed_at
    assert rec.task
    await rec.task
    assert work.await_args.kwargs["timeout_seconds"] == budget
    assert work.await_args.kwargs["is_async_job"] is True
    assert callable(work.await_args.kwargs["progress_callback"])
    path = tmp_settings.cache_dir / "jobs" / f"{rec.job_id}.json"
    raw = path.read_text("utf8")
    assert "base64-secret" not in raw
    assert set(json.loads(raw)) == {
        "job_id",
        "payload_hash",
        "idempotency_key",
        "finished_at",
        "last_accessed_at",
        "response",
    }
    assert data.results[0].visualization == "base64-secret"
    restored = JobManager(tmp_settings, orch)
    assert restored._jobs[rec.job_id].result is None
    assert restored.submit_batch_job(req).job_id == rec.job_id
    with pytest.raises(IdempotencyConflictError):
        restored.submit_batch_job(req.model_copy(update={"smiles_list": ["C"]}))
    status = restored.get_job(rec.job_id)
    assert status.result and status.result.results[0].visualization is None
    assert status.completed == status.succeeded == count and status.failed == 0
    assert status.stage == status.status == "succeeded"
    assert await JobManager(tmp_settings, orch).cancel_job(rec.job_id) == status
    work.assert_awaited_once()
    path.write_text("{bad")
    with pytest.raises(JobNotFoundError):
        JobManager(tmp_settings, orch).get_job(rec.job_id)


async def test_invalid_ids_rejected_before_io(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from app.errors import JobNotFoundError
    from app.jobs import JobManager

    manager = JobManager(tmp_settings, Mock())
    monkeypatch.setattr(manager, "prune_expired", Mock(side_effect=AssertionError))
    for key in ("../outside", "a" * 32 + "\n", "F" * 32, "0" * 31, "x" * 32):
        with pytest.raises(JobNotFoundError):
            manager.get_job(key)
        with pytest.raises(JobNotFoundError):
            await manager.cancel_job(key)


async def test_access_ttl_and_disk_sweep(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from app import jobs
    from app.errors import JobNotFoundError
    from app.schemas import BatchDockingRequest

    clock = Mock()
    monkeypatch.setattr(jobs, "time", clock)
    clock.time.return_value = 1000.0
    tmp_settings.job_ttl_seconds = 60
    manager = jobs.JobManager(tmp_settings, Mock())
    orphan_sweeper = jobs.JobManager(tmp_settings, Mock())
    req = BatchDockingRequest(pdb_id="1IEP", smiles_list=["C"])
    rec = manager.submit_batch_job(req)
    await manager.cancel_job(rec.job_id)
    path = tmp_settings.cache_dir / "jobs" / f"{rec.job_id}.json"
    assert path.is_file()
    clock.time.return_value = 1055.0
    assert manager.get_job(rec.job_id).status == "cancelled"
    clock.time.return_value = 1090.0
    restarted = jobs.JobManager(tmp_settings, Mock())
    assert restarted.get_job(rec.job_id).status == "cancelled"
    clock.time.return_value = 1121.0
    await orphan_sweeper.prune_expired_disk()
    assert not path.exists()
    with pytest.raises(JobNotFoundError):
        restarted.get_job(rec.job_id)


async def test_over_limit_response_kept_in_memory(
    tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from app import jobs
    from app.schemas import BatchDockingRequest

    assert jobs.MAX_JOB_BYTES == 32 * 1024 * 1024
    monkeypatch.setattr(jobs, "MAX_JOB_BYTES", 128)
    manager = jobs.JobManager(
        tmp_settings, Mock(dock_batch=AsyncMock(return_value=_mock_batch_data(["C"])))
    )
    rec = manager.submit_batch_job(
        BatchDockingRequest(pdb_id="1IEP", smiles_list=["C"])
    )
    assert rec.task
    await rec.task
    assert manager.get_job(rec.job_id).succeeded == 1
    assert not (tmp_settings.cache_dir / "jobs" / f"{rec.job_id}.json").exists()


@pytest.mark.parametrize(
    ("field", "maximum"),
    [
        ("max_async_batch_size", 4096),
        ("gpu_wave_size", 256),
        ("max_async_queue_size", 256),
    ],
)
def test_scaling_limits(field: str, maximum: int) -> None:
    from pydantic import ValidationError

    defaults = Settings()
    assert defaults.max_async_batch_size == 1024
    assert defaults.job_timeout_seconds == 180
    assert defaults.async_queue_wait_timeout_seconds == 1800
    assert defaults.gpu_wave_size == 64
    assert defaults.max_async_queue_size == 32
    assert getattr(Settings(**{field: maximum}), field) == maximum
    for invalid in (0, maximum + 1):
        with pytest.raises(ValidationError):
            Settings(**{field: invalid})


async def test_live_progress_while_sync_full(tmp_settings: Settings) -> None:
    from collections.abc import Callable
    from typing import Any
    from unittest.mock import Mock

    from app.jobs import JobManager
    from app.schemas import BatchDockingRequest

    tmp_settings.max_queue_size = tmp_settings.max_async_queue_size = 1
    started = asyncio.Event()
    release = asyncio.Event()

    async def work(
        req: BatchDockingRequest,
        *,
        progress_callback: Callable[[dict[str, Any]], None],
        **kwargs: object,
    ) -> BatchDockingData:
        progress_callback(
            dict(stage="docking", total=2, completed=1, succeeded=1, failed=0)
        )
        started.set()
        await release.wait()
        return _mock_batch_data(req.smiles_list)

    manager = JobManager(tmp_settings, Mock(dock_batch=work))
    manager.acquire_sync_slot()
    rec = manager.submit_batch_job(
        BatchDockingRequest(pdb_id="1IEP", smiles_list=["CC", "C"])
    )
    assert rec.task
    await asyncio.wait_for(started.wait(), 2)
    manager.prune_expired()
    status = manager.get_job(rec.job_id)
    assert status.status == "running" and status.stage == "docking"
    assert (
        status.total == 2
        and status.completed == status.succeeded == 1
        and status.failed == 0
    )
    assert status.updated_at and status.updated_at >= rec.created_at
    assert manager.async_in_flight == manager.sync_in_flight == 1
    release.set()
    await rec.task
    assert manager.async_in_flight == 0 and manager.sync_in_flight == 1
    manager.release_sync_slot()
    assert manager.in_flight == 0
