"""End-to-end benchmark & scientific redocking verification for docking_service (CPU Vina vs GPU Uni-Dock)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import gemmi
from rdkit import Chem

from app.config import Settings
from app.schemas import (
    BatchDockingRequest,
    DockingRequest,
    PocketSpec,
    ReceptorPrepOptions,
)
from app.service import DockingOrchestrator

IMATINIB_SMILES = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"

NILOTINIB_SMILES = (
    "Cc1cn(-c2cc(NC(=O)c3ccc(C)c(Nc4nccc(-c5cccnc5)n4)c3)cc(C(F)(F)F)c2)cn1"
)
assert (
    Chem.MolToInchiKey(Chem.MolFromSmiles(NILOTINIB_SMILES))
    == "HHZIURLSWUIHRB-UHFFFAOYSA-N"
)

DRUG_LIKE_PANEL = [
    IMATINIB_SMILES,
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",  # Gefitinib
    "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",  # Erlotinib
    "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",  # Dasatinib
    NILOTINIB_SMILES,  # RCSB NIL
    "CN(C)C/C=C/C(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1O[C@H]1CCOC1",  # Afatinib
    "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # Ibuprofen
]


def _extract_cocrystal_rdkit_mol(
    cif_path: Path, resname: str, chain_id: str
) -> Chem.Mol:
    st = gemmi.read_structure(str(cif_path))
    sub = gemmi.Structure()
    m = gemmi.Model("1")
    c = gemmi.Chain(chain_id)
    for ch in st[0]:
        if ch.name != chain_id:
            continue
        for res in ch:
            if res.name.strip().upper() == resname:
                c.add_residue(res.clone())
                break
    m.add_chain(c)
    sub.add_model(m)
    pdb_block = sub.make_pdb_string()
    mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    assert mol is not None
    return mol


def _heavy_atom_rmsd_vs_crystal(docked_pdbqt: str, crystal_mol: Chem.Mol) -> float:
    # Take only MODEL 1
    model1_lines: list[str] = []
    in_m1 = False
    for line in docked_pdbqt.splitlines():
        if line.startswith("MODEL 1"):
            in_m1 = True
            continue
        if in_m1 and line.startswith("ENDMDL"):
            break
        if in_m1 and line.startswith(("ATOM  ", "HETATM")):
            # Convert PDBQT atom line to clean PDB heavy-atom line
            atom_type = line[77:79].strip() if len(line) >= 79 else ""
            if atom_type in ("H", "HD"):
                continue
            pdbqt_to_elem = {
                "A": "C",
                "NA": "N",
                "NS": "N",
                "OA": "O",
                "OS": "O",
                "SA": "S",
                "Cl": "Cl",
                "Br": "Br",
            }
            elem = pdbqt_to_elem.get(
                atom_type, atom_type if atom_type else line[12:16].strip()[0]
            )
            model1_lines.append(line[:66].ljust(76) + elem.rjust(2))
    docked_mol = Chem.MolFromPDBBlock(
        "\n".join(model1_lines) + "\nEND\n", sanitize=False, removeHs=True
    )
    assert docked_mol is not None
    # Symmetry-aware heavy-atom MCS RMSD (no superposition — real redocking pose RMSD!)
    from rdkit.Chem import rdFMCS

    crystal_mol = Chem.RemoveAllHs(crystal_mol, sanitize=False)
    docked_mol = Chem.RemoveAllHs(docked_mol, sanitize=False)
    mcs = rdFMCS.FindMCS(
        [crystal_mol, docked_mol],
        ringMatchesRingOnly=False,
        completeRingsOnly=False,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
    )
    c_heavy = crystal_mol.GetNumHeavyAtoms()
    d_heavy = docked_mol.GetNumHeavyAtoms()
    if not (0 < mcs.numAtoms == c_heavy == d_heavy):
        raise ValueError(
            f"Incomplete heavy-atom match: MCS={mcs.numAtoms}, crystal={c_heavy}, docked={d_heavy}"
        )
    patt = Chem.MolFromSmarts(mcs.smartsString)
    c_matches = crystal_mol.GetSubstructMatches(patt, uniquify=False)
    d_match = docked_mol.GetSubstructMatch(patt)
    if not c_matches or not d_match:
        raise ValueError("No complete atom mapping for RMSD")

    c_conf = crystal_mol.GetConformer()
    d_conf = docked_mol.GetConformer()
    best_rmsd = 1e9
    for c_match in c_matches:
        sq_sum = 0.0
        for ci, di in zip(c_match, d_match, strict=True):
            p1 = c_conf.GetAtomPosition(ci)
            p2 = d_conf.GetAtomPosition(di)
            sq_sum += (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
        rmsd = (sq_sum / len(d_match)) ** 0.5
        if rmsd < best_rmsd:
            best_rmsd = rmsd
    return round(best_rmsd, 3)


async def run_benchmark() -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = Settings(
            cache_dir=Path(td) / "cache",
            work_root=Path(td) / "work",
            run_gpu_self_test=True,
            job_timeout_seconds=180.0,
        )
        orch = DockingOrchestrator(cfg)
        caps = await orch.router.startup_probe()
        report: dict[str, object] = {
            "gpu_available": caps.gpu_available,
            "gpu_name": caps.gpu_name,
            "gpu_version": caps.gpu_version,
            "cpu_version": caps.cpu_version,
            "runs": {},
        }

        # 1. Cold & Warm 1IEP + imatinib (GPU vs CPU) + redocking RMSD
        for label, backend in [
            ("1iep_gpu_cold", "gpu"),
            ("1iep_gpu_warm", "gpu"),
            ("1iep_cpu_warm", "cpu"),
        ]:
            if backend == "gpu" and not caps.gpu_available:
                continue
            res = await orch.dock_single(
                DockingRequest(
                    smiles=IMATINIB_SMILES,
                    pdb_id="1IEP",
                    backend=backend,  # type: ignore[arg-type]
                    seed=42,
                    include_visualization=False,
                    include_pdbqt=True,
                    pocket=PocketSpec(
                        mode="cocrystal_ligand",
                        ligand_resname="STI",
                        ligand_chain="A",
                        padding=6.0,
                    ),
                    receptor_prep=ReceptorPrepOptions(chains=["A"]),
                )
            )
            raw_cif = cfg.cache_dir / "raw_structures" / "1IEP.cif"
            cryst = _extract_cocrystal_rdkit_mol(raw_cif, "STI", "A")
            rmsd = _heavy_atom_rmsd_vs_crystal(res.docked_pdbqt or "", cryst)
            report["runs"][label] = {  # type: ignore[index]
                "engine": res.metadata.engine_used,
                "best_affinity": res.poses[0].affinity,
                "redocking_rmsd_angstrom": rmsd,
                "receptor_cache_hit": res.metadata.receptor_cache_hit,
                "ligand_cache_hits": res.metadata.ligand_cache_hits,
                "timings_ms": res.metadata.timings_ms.model_dump(),
            }

        # 2. 8AWG + imatinib (GPU vs CPU)
        for label, backend in [
            ("8awg_gpu_cold", "gpu"),
            ("8awg_gpu_warm", "gpu"),
            ("8awg_cpu_warm", "cpu"),
        ]:
            if backend == "gpu" and not caps.gpu_available:
                continue
            res = await orch.dock_single(
                DockingRequest(
                    smiles=IMATINIB_SMILES,
                    pdb_id="8AWG",
                    backend=backend,  # type: ignore[arg-type]
                    seed=42,
                    include_visualization=False,
                    pocket=PocketSpec(mode="auto"),
                )
            )
            report["runs"][label] = {  # type: ignore[index]
                "engine": res.metadata.engine_used,
                "pocket_source": res.metadata.pocket.source,
                "pocket_ligand": res.metadata.pocket.ligand_resname,
                "best_affinity": res.poses[0].affinity,
                "timings_ms": res.metadata.timings_ms.model_dump(),
            }

        # 3. Batch 8 & 32 ligands on 1IEP (GPU vs CPU)
        for n in (8, 32):
            ligs = (DRUG_LIKE_PANEL * 4)[:n]
            for backend in ("gpu", "cpu"):
                if backend == "gpu" and not caps.gpu_available:
                    continue
                if backend == "cpu" and n == 32:
                    continue  # keep benchmark runtime crisp
                bres = await orch.dock_batch(
                    BatchDockingRequest(
                        pdb_id="1IEP",
                        smiles_list=ligs,
                        backend=backend,  # type: ignore[arg-type]
                        seed=42,
                        include_visualization=False,
                        pocket=PocketSpec(
                            mode="cocrystal_ligand",
                            ligand_resname="STI",
                            ligand_chain="A",
                            padding=6.0,
                        ),
                        receptor_prep=ReceptorPrepOptions(chains=["A"]),
                    )
                )
                report["runs"][f"1iep_batch{n}_{backend}"] = {  # type: ignore[index]
                    "engine": bres.metadata.engine_used,
                    "succeeded": bres.succeeded,
                    "failed": bres.failed,
                    "timings_ms": bres.metadata.timings_ms.model_dump(),
                    "ms_per_ligand": round(
                        (bres.metadata.timings_ms.engine_run or 0.0) / n, 1
                    ),
                }

        # 4. fpocket auto-detection test on apo-mode (1IEP with mode='fpocket')
        res_fp = await orch.dock_single(
            DockingRequest(
                smiles=IMATINIB_SMILES,
                pdb_id="1IEP",
                backend="gpu" if caps.gpu_available else "cpu",
                seed=42,
                include_visualization=False,
                pocket=PocketSpec(mode="fpocket"),
                receptor_prep=ReceptorPrepOptions(chains=["A"]),
            )
        )
        report["runs"]["1iep_fpocket"] = {  # type: ignore[index]
            "engine": res_fp.metadata.engine_used,
            "pocket_source": res_fp.metadata.pocket.source,
            "pocket_id": res_fp.metadata.pocket.pocket_id,
            "druggability": res_fp.metadata.pocket.druggability_score,
            "best_affinity": res_fp.poses[0].affinity,
            "timings_ms": res_fp.metadata.timings_ms.model_dump(),
        }

        await orch.aclose()
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(run_benchmark())
