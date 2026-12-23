from __future__ import annotations

import os

import pytest

from app.config import Settings
from app.ligand_prep import prepare_ligand_sync
from app.schemas import (
    BatchDockingRequest,
    DockingRequest,
    PocketSpec,
    ReceptorPrepOptions,
)
from app.service import DockingOrchestrator

IMATINIB_SMILES = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"


def test_ligand_prep_determinism_salt_strip_and_metal_rejection(tmp_path) -> None:
    # Determinism with same seed, difference with different seed
    l1 = prepare_ligand_sync(IMATINIB_SMILES, seed=42, cache_dir=tmp_path)
    l2 = prepare_ligand_sync(IMATINIB_SMILES, seed=42, cache_dir=tmp_path)
    assert l1.cache_hit is False and l2.cache_hit is True
    assert l1.pdbqt_text == l2.pdbqt_text

    l3 = prepare_ligand_sync(IMATINIB_SMILES, seed=7, cache_dir=tmp_path)
    assert l3.cache_hit is False
    assert l3.pdbqt_text != l1.pdbqt_text

    # Salt stripping (mesylate salt -> retains imatinib free base)
    salt = prepare_ligand_sync(f"{IMATINIB_SMILES}.CS(=O)(=O)O", seed=42)
    assert salt.canonical_smiles == l1.canonical_smiles
    assert any("disconnected fragments" in w for w in salt.warnings)

    # Unsupported metal rejected explicitly
    from app.errors import LigandPrepError

    with pytest.raises(LigandPrepError, match="unsupported"):
        prepare_ligand_sync("Cl[Pt](Cl)(N)N", seed=42)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_redocking_1iep_and_8awg_and_batch(tmp_path) -> None:
    """Real end-to-end docking integration test (runs inside CPU or GPU Docker container)."""
    backend = os.environ.get("TEST_DOCKING_BACKEND", "auto")
    cfg = Settings(
        cache_dir=tmp_path / "cache",
        work_root=tmp_path / "work",
        run_gpu_self_test=(backend != "cpu"),
        job_timeout_seconds=180.0,
    )
    orch = DockingOrchestrator(cfg)
    caps = await orch.router.startup_probe()
    assert caps.cpu_available, f"CPU Vina unavailable: {caps.cpu_error}"
    if backend == "gpu":
        assert caps.gpu_available, f"GPU Uni-Dock unavailable: {caps.gpu_error}"

    # 1. Redocking 1IEP chain A + STI (imatinib)
    req_1iep = DockingRequest(
        smiles=IMATINIB_SMILES,
        pdb_id="1IEP",
        backend=backend,  # type: ignore[arg-type]
        seed=42,
        include_visualization=True,
        include_pdbqt=True,
        pocket=PocketSpec(
            mode="cocrystal_ligand", ligand_resname="STI", ligand_chain="A", padding=6.0
        ),
        receptor_prep=ReceptorPrepOptions(chains=["A"]),
    )
    res_1iep = await orch.dock_single(req_1iep)
    assert res_1iep.poses[0].affinity < -8.0, (
        f"Unexpectedly weak 1IEP affinity: {res_1iep.poses[0]}"
    )
    assert res_1iep.visualization is not None
    assert res_1iep.metadata.pocket.source == "cocrystal_ligand"
    assert res_1iep.metadata.pocket.ligand_resname == "STI"
    assert res_1iep.metadata.timings_ms.total is not None

    # 2. Complex receptor 8AWG (contains TPO in chain B + MG ions + O4I ligand)
    req_8awg = DockingRequest(
        smiles=IMATINIB_SMILES,
        pdb_id="8AWG",
        backend=backend,  # type: ignore[arg-type]
        seed=42,
        include_visualization=False,
        pocket=PocketSpec(mode="auto"),
    )
    res_8awg = await orch.dock_single(req_8awg)
    assert res_8awg.poses and res_8awg.poses[0].affinity < 0.0
    assert res_8awg.metadata.pocket.ligand_resname == "O4I"

    # 3. Batch of 4 molecules (1 invalid + 1 duplicate + 2 valid) against cached 1IEP
    batch_req = BatchDockingRequest(
        pdb_id="1IEP",
        smiles_list=[
            IMATINIB_SMILES,
            "INVALID_SMILES!!!",
            "CC(=O)Oc1ccccc1C(=O)O",
            IMATINIB_SMILES,
        ],
        backend=backend,  # type: ignore[arg-type]
        seed=42,
        pocket=PocketSpec(
            mode="cocrystal_ligand", ligand_resname="STI", ligand_chain="A", padding=6.0
        ),
        receptor_prep=ReceptorPrepOptions(chains=["A"]),
    )
    batch_res = await orch.dock_batch(batch_req)
    assert batch_res.metadata.receptor_cache_hit is True
    assert batch_res.total == 4
    assert batch_res.succeeded == 3
    assert batch_res.failed == 1
    assert batch_res.results[1].success is False
    assert batch_res.results[0].best_affinity == pytest.approx(
        batch_res.results[3].best_affinity, abs=0.5
    )

    orch.shutdown()
