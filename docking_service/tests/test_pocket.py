from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.errors import InputValidationError, PocketDetectionError
from app.pocket import compute_grid_points, parse_fpocket_info, resolve_pocket
from app.receptor_prep import CocrystalLigandInfo, PreparedReceptor
from app.schemas import PocketSpec


def _dummy_receptor(tmp_path: Path, *, with_ligand: bool = True) -> PreparedReceptor:
    pdb_path = tmp_path / "clean.pdb"
    pdb_path.write_text(
        "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00  0.00           C\n",
        encoding="utf-8",
    )
    pdbqt_path = tmp_path / "rec.pdbqt"
    pdbqt_path.write_text(
        "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00  0.00     0.000 C \n",
        encoding="utf-8",
    )
    ligs = (
        [
            CocrystalLigandInfo(
                resname="STI",
                chain="A",
                seq_id="501",
                heavy_atom_count=37,
                coords=[(12.0, 14.0, 16.0), (18.0, 20.0, 22.0)],
            )
        ]
        if with_ligand
        else []
    )
    return PreparedReceptor(
        pdb_id="1IEP",
        receptor_hash="deadbeef",
        receptor_pdbqt_path=pdbqt_path,
        clean_pdb_path=pdb_path,
        cocrystal_ligands=ligs,
        residue_coords={"A:253": [(10.0, 10.0, 10.0)], "A:271": [(14.0, 16.0, 18.0)]},
        protein_coords=[(0.0, 0.0, 0.0), (40.0, 40.0, 40.0)],
        prep_report={},
        cache_hit=True,
    )


def test_grid_points_boundary() -> None:
    assert compute_grid_points((30.0, 30.0, 30.0), 0.375) == 81**3 == 531_441
    assert compute_grid_points((33.0, 33.0, 33.0), 0.375) > 531_441


def test_parse_fpocket_info_ranks_by_druggability_then_score() -> None:
    sample = """\
Pocket 1 :
\tScore : \t0.910
\tDruggability Score : \t0.120
Pocket 2 :
\tScore : \t0.650
\tDruggability Score : \t0.880
Pocket 3 :
\tScore : \t0.400
\tDruggability Score : \t0.880
"""
    ranked = parse_fpocket_info(sample)
    assert [p[0] for p in ranked] == [2, 3, 1]
    assert parse_fpocket_info("No pockets found\n") == []


@pytest.mark.asyncio
async def test_resolve_pocket_modes(tmp_path: Path, tmp_settings: Settings) -> None:
    rec = _dummy_receptor(tmp_path, with_ligand=True)

    # 1. Auto picks cocrystal ligand STI
    p_auto = await resolve_pocket(
        rec, PocketSpec(mode="auto"), tmp_settings, timeout_seconds=10.0
    )
    assert p_auto.source == "cocrystal_ligand"
    assert p_auto.ligand_resname == "STI"
    assert p_auto.center == (15.0, 17.0, 19.0)
    assert p_auto.grid_points <= tmp_settings.gpu_max_grid_points

    # 2. Explicit box
    p_exp = await resolve_pocket(
        rec,
        PocketSpec(
            mode="explicit_box", center=(1.0, 2.0, 3.0), size=(22.0, 22.0, 22.0)
        ),
        tmp_settings,
        timeout_seconds=10.0,
    )
    assert p_exp.source == "explicit_box"
    assert p_exp.center == (1.0, 2.0, 3.0)

    # 3. Residues
    p_res = await resolve_pocket(
        rec,
        PocketSpec(mode="residues", pocket_residues=["A:253", "A:271"]),
        tmp_settings,
        timeout_seconds=10.0,
    )
    assert p_res.source == "residues"
    assert p_res.center == (12.0, 13.0, 14.0)

    # 4. Oversized explicit box rejected
    with pytest.raises(InputValidationError):
        await resolve_pocket(
            rec,
            PocketSpec(
                mode="explicit_box", center=(0.0, 0.0, 0.0), size=(99.0, 20.0, 20.0)
            ),
            tmp_settings,
            timeout_seconds=10.0,
        )

    # 5. Missing cocrystal ligand in strict mode raises PocketDetectionError
    rec_apo = _dummy_receptor(tmp_path, with_ligand=False)
    with pytest.raises(PocketDetectionError):
        await resolve_pocket(
            rec_apo,
            PocketSpec(mode="cocrystal_ligand"),
            tmp_settings,
            timeout_seconds=10.0,
        )
