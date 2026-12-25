from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.errors import EngineTimeoutError, InputValidationError, PocketDetectionError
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


def test_parse_fpocket_info_handles_scientific_notation() -> None:
    sample = """\
Pocket 1 :
\tScore : \t-1.25e-02
\tDruggability Score : \t4.5E-03
Pocket 2 :
\tScore : \t2.5e+00
\tDruggability Score : \t9.1e-01
"""
    ranked = parse_fpocket_info(sample)
    assert [p[0] for p in ranked] == [2, 1]
    assert ranked[0][1] == pytest.approx(0.91)
    assert ranked[0][2] == pytest.approx(2.5)
    assert ranked[1][1] == pytest.approx(0.0045)
    assert ranked[1][2] == pytest.approx(-0.0125)


def test_pocket_spec_ligand_chain_validator() -> None:
    from pydantic import ValidationError

    assert PocketSpec(ligand_chain=" A ").ligand_chain == "A"
    assert PocketSpec(ligand_chain="   ").ligand_chain is None
    assert PocketSpec(ligand_chain="a1").ligand_chain == "a1"
    for bad in ("A/B", "A:1", "CHAIN1234"):
        with pytest.raises(ValidationError):
            PocketSpec(ligand_chain=bad)


@pytest.mark.asyncio
async def test_min_size_cap_consistent_across_modes(tmp_path: Path) -> None:
    rec = _dummy_receptor(tmp_path, with_ligand=True)
    cfg = Settings(
        cache_dir=tmp_path / "c",
        work_root=tmp_path / "w",
        max_box_size_angstrom=12.0,
        run_gpu_self_test=False,
    )
    p_res = await resolve_pocket(
        rec,
        PocketSpec(mode="residues", pocket_residues=["A:253"]),
        cfg,
        timeout_seconds=5.0,
    )
    assert p_res.size == (12.0, 12.0, 12.0)

    p_lig = await resolve_pocket(
        rec, PocketSpec(mode="cocrystal_ligand", padding=0.0), cfg, timeout_seconds=5.0
    )
    assert p_lig.size == (12.0, 12.0, 12.0)

    rec_small = PreparedReceptor(
        pdb_id="1IEP",
        receptor_hash="h",
        receptor_pdbqt_path=rec.receptor_pdbqt_path,
        clean_pdb_path=rec.clean_pdb_path,
        cocrystal_ligands=[],
        residue_coords={},
        protein_coords=[(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)],
        prep_report={},
        cache_hit=True,
    )
    p_blind = await resolve_pocket(
        rec_small, PocketSpec(mode="blind"), cfg, timeout_seconds=5.0
    )
    assert p_blind.size == (12.0, 12.0, 12.0)


@pytest.mark.asyncio
async def test_alphafold_plddt_filter_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import pocket as pocket_mod
    from app.engines.base import SubprocessResult

    # Build AlphaFold PDB with 60 confident heavy atoms (pLDDT 90) and 5 low-pLDDT atoms (pLDDT 30)
    lines = [
        f"ATOM  {i:5d}  CA  ALA A{i:4d}    {float(i):8.3f}{10.0:8.3f}{10.0:8.3f}  1.00 90.00           C"
        for i in range(1, 61)
    ] + [
        f"ATOM  {60 + i:5d}  CA  GLY A{60 + i:4d}    {float(i):8.3f}{50.0:8.3f}{50.0:8.3f}  1.00 30.00           C"
        for i in range(1, 6)
    ]
    af_pdb = tmp_path / "af.pdb"
    af_pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")

    seen_input_lines: list[int] = []

    async def fake_fpocket(
        cmd: list[str], *, cwd: Path, timeout_seconds: float
    ) -> SubprocessResult:
        rec_text = (cwd / "rec.pdb").read_text(encoding="utf-8")
        seen_input_lines.append(
            sum(1 for ln in rec_text.splitlines() if ln.startswith("ATOM  "))
        )
        out = cwd / "rec_out"
        (out / "pockets").mkdir(parents=True)
        (out / "rec_info.txt").write_text(
            "Pocket 1 :\n\tScore : \t-0.25\n\tDruggability Score : \t0.10\n",
            encoding="utf-8",
        )
        # Pocket atoms with mean pLDDT 60 (< 70)
        (out / "pockets" / "pocket1_atm.pdb").write_text(
            "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 60.00           C\n",
            encoding="utf-8",
        )
        return SubprocessResult(0, "", "", 1.0)

    monkeypatch.setattr(pocket_mod.shutil, "which", lambda _: "fpocket")
    monkeypatch.setattr(pocket_mod, "run_subprocess_with_cleanup", fake_fpocket)
    cfg = Settings(
        cache_dir=tmp_path / "c", work_root=tmp_path / "w", run_gpu_self_test=False
    )
    cfg.work_root.mkdir(parents=True, exist_ok=True)

    rec_af = PreparedReceptor(
        pdb_id="AF-P00519-F1",
        receptor_hash="h",
        receptor_pdbqt_path=af_pdb,
        clean_pdb_path=af_pdb,
        cocrystal_ligands=[],
        residue_coords={},
        protein_coords=[(10.0, 10.0, 10.0)],
        prep_report={},
        cache_hit=True,
    )
    box_af = await pocket_mod._detect_pocket_fpocket(
        rec_af, cfg, padding=4.0, timeout_seconds=5.0
    )
    assert box_af is not None
    # Low-pLDDT atoms (< 50) were stripped before fpocket!
    assert seen_input_lines[-1] == 60
    assert any("negative score" in w.lower() for w in box_af.warnings)
    assert any("plddt" in w.lower() for w in box_af.warnings)

    # Negative: non-AlphaFold crystal structure (1IEP) with B-factor 30 must NOT be stripped or pLDDT-warned
    rec_xtal = PreparedReceptor(
        pdb_id="1IEP",
        receptor_hash="h",
        receptor_pdbqt_path=af_pdb,
        clean_pdb_path=af_pdb,
        cocrystal_ligands=[],
        residue_coords={},
        protein_coords=[(10.0, 10.0, 10.0)],
        prep_report={},
        cache_hit=True,
    )
    box_xtal = await pocket_mod._detect_pocket_fpocket(
        rec_xtal, cfg, padding=4.0, timeout_seconds=5.0
    )
    assert box_xtal is not None
    assert seen_input_lines[-1] == 65
    assert not any("plddt" in w.lower() for w in box_xtal.warnings)


@pytest.mark.asyncio
async def test_resolve_pocket_fpocket_timeout_fallback_and_strict_rejection(
    tmp_path: Path, tmp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import pocket as pocket_mod

    rec_apo = _dummy_receptor(tmp_path, with_ligand=False)

    async def _timeout_fpocket(*_args: object, **_kwargs: object) -> None:
        raise EngineTimeoutError("fpocket timed out after 30.0s")

    monkeypatch.setattr(pocket_mod, "_detect_pocket_fpocket", _timeout_fpocket)

    # Positive: auto + allow_blind_fallback=True falls back cleanly to blind with warning
    p_auto = await resolve_pocket(
        rec_apo,
        PocketSpec(mode="auto", allow_blind_fallback=True),
        tmp_settings,
        timeout_seconds=10.0,
    )
    assert p_auto.source == "blind"
    assert any("fpocket timed out" in w.lower() for w in p_auto.warnings)
    assert any("blind" in w.lower() for w in p_auto.warnings)

    # Negative 1: explicit mode="fpocket" MUST still raise EngineTimeoutError
    with pytest.raises(EngineTimeoutError, match="fpocket timed out"):
        await resolve_pocket(
            rec_apo,
            PocketSpec(mode="fpocket", allow_blind_fallback=True),
            tmp_settings,
            timeout_seconds=10.0,
        )

    # Negative 2: auto with allow_blind_fallback=False MUST still raise EngineTimeoutError
    with pytest.raises(EngineTimeoutError, match="fpocket timed out"):
        await resolve_pocket(
            rec_apo,
            PocketSpec(mode="auto", allow_blind_fallback=False),
            tmp_settings,
            timeout_seconds=10.0,
        )
