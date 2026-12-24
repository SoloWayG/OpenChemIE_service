from __future__ import annotations

import base64

from app.visualization import (
    _autodock_type_to_element,
    _docked_pdbqt_to_viewer_model,
    _extract_first_model_block,
    _find_pocket_residues,
    _pdbqt_first_model_to_pdb,
    build_docking_visualization_b64,
)

SAMPLE_RECEPTOR_PDB = (
    "ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N\n"
    "ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00 20.00           C\n"
    "ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00 20.00           C\n"
    "ATOM      4  O   ALA A   1      11.251  12.400  10.000  1.00 20.00           O\n"
    "ATOM      5  CA  GLY A  99      50.000  50.000  50.000  1.00 20.00           C\n"
    "END\n"
)

SAMPLE_MULTIMODEL_PDBQT = """\
MODEL 1
REMARK VINA RESULT:      -8.5      0.000      0.000
ROOT
ATOM      1  C1  UNL     1      11.000  10.500  10.500  1.00  0.00    +0.100 A
ATOM      2  O1  UNL     1      12.200  10.500  10.500  1.00  0.00    -0.300 OA
ATOM      3  H1  UNL     1      12.700  11.100  10.500  1.00  0.00    +0.200 HD
ENDROOT
BRANCH   1   2
ATOM      4  N1  UNL     1      10.100  11.600  10.500  1.00  0.00    -0.100 NA
ENDBRANCH   1   2
TORSDOF 1
ENDMDL
MODEL 2
REMARK VINA RESULT:      -7.1      1.500      2.100
ROOT
ATOM      1  C1  UNL     1      20.000  20.000  20.000  1.00  0.00    +0.100 A
ENDROOT
ENDMDL
"""


def test_extract_first_model_block_keeps_only_best_pose() -> None:
    first = _extract_first_model_block(SAMPLE_MULTIMODEL_PDBQT)
    assert "MODEL 1" in first
    assert "MODEL 2" not in first
    assert "20.000" not in first


def test_pdbqt_fallback_strips_torsion_tags_and_maps_autodock_elements() -> None:
    pdb = _pdbqt_first_model_to_pdb(SAMPLE_MULTIMODEL_PDBQT)
    assert "ROOT" not in pdb
    assert "BRANCH" not in pdb
    assert "TORSDOF" not in pdb
    lines = [ln for ln in pdb.splitlines() if ln.startswith("HETATM")]
    assert len(lines) == 3
    elements = [ln[76:78].strip() for ln in lines]
    assert elements == ["C", "O", "N"]


def test_78_char_pdbqt_and_atom_name_element_inference() -> None:
    # 78-char OpenBabel-style lines (type in cols 77-78, indices 76:78)
    lines = [
        "ATOM      1  O1  UNL     1      10.000  10.000  10.000  1.00  0.00    -0.300OA",
        "ATOM      2  N1  UNL     1      11.000  10.000  10.000  1.00  0.00    -0.100NA",
        "ATOM      3  H1  UNL     1      12.000  10.000  10.000  1.00  0.00    +0.200HS",
        "ATOM      4 SI1  UNL     1      13.000  10.000  10.000  1.00  0.00    +0.100Si",
        "ATOM      5 ZN1  UNL     1      14.000  10.000  10.000  1.00  0.00    +0.500Zn",
        # Short line without AD type column: " CA " / " CAA" must remain C, not Ca!
        "ATOM      6  CA  UNL     1      15.000  10.000  10.000  1.00  0.00    +0.000",
        "ATOM      7 CL1  UNL     1      16.000  10.000  10.000  1.00  0.00    -0.100",
    ]
    pdb = _pdbqt_first_model_to_pdb("\n".join(lines))
    out = [ln for ln in pdb.splitlines() if ln.startswith("HETATM")]
    elements = [ln[76:78].strip() for ln in out]
    # HS is filtered out as H; remaining 6 atoms map cleanly
    assert elements == ["O", "N", "Si", "Zn", "C", "Cl"]
    assert _autodock_type_to_element(" CAA", "") == "C"
    assert _autodock_type_to_element("CA  ", "") == "Ca"
    assert _autodock_type_to_element("BR1 ", "") == "Br"


def test_find_pocket_residues_selects_only_nearby_receptor_residues() -> None:
    pocket = _find_pocket_residues(
        SAMPLE_RECEPTOR_PDB, [(11.0, 10.5, 10.5)], cutoff=4.5
    )
    assert pocket == {"A": [1]}


def test_meeko_pdbqt_converts_to_sdf_and_renders_html_with_pocket() -> None:
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    # Shift conformer close to SAMPLE_RECEPTOR_PDB residue A:1 at (10..12, 10..12, 10)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (pos.x + 11.0, pos.y + 10.5, pos.z + 10.5))
    prep = MoleculePreparation()
    pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(prep.prepare(mol)[0])
    assert is_ok

    wrapped = f"MODEL 1\nREMARK VINA RESULT: -7.5 0.0 0.0\n{pdbqt_str}\nENDMDL\n"
    data, fmt = _docked_pdbqt_to_viewer_model(wrapped)
    assert fmt == "sdf"
    parsed = Chem.MolFromMolBlock(data)
    assert parsed is not None
    assert parsed.GetNumAtoms() == 13
    assert parsed.GetNumBonds() == 13

    b64 = build_docking_visualization_b64(SAMPLE_RECEPTOR_PDB, wrapped)
    assert b64 is not None
    html = base64.b64decode(b64).decode("utf-8")
    assert '"sdf"' in html
    assert '"pdbqt"' not in html
    assert "lightgreyCarbon" in html
    assert '"resi": [1]' in html
    assert "99" not in html.split("lightgreyCarbon")[0][-60:]


def test_build_docking_visualization_b64_handles_empty_and_invalid_inputs() -> None:
    assert build_docking_visualization_b64("", SAMPLE_MULTIMODEL_PDBQT) is None
    assert build_docking_visualization_b64(SAMPLE_RECEPTOR_PDB, "") is None
    assert (
        build_docking_visualization_b64(SAMPLE_RECEPTOR_PDB, "ROOT\nENDROOT\n") is None
    )

    b64 = build_docking_visualization_b64(SAMPLE_RECEPTOR_PDB, SAMPLE_MULTIMODEL_PDBQT)
    assert b64 is not None
    html = base64.b64decode(b64).decode("utf-8")
    assert '"pdbqt"' not in html
    assert "cyanCarbon" in html
    assert "lightgreyCarbon" in html
    assert "ROOT" not in html
    assert "BRANCH" not in html
