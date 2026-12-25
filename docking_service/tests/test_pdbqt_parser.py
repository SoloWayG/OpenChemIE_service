from __future__ import annotations

import pytest
from app.errors import EngineRuntimeError
from app.pdbqt_parser import parse_docked_pdbqt, validate_input_ligand_pdbqt

VALID_MULTI_MODEL = """\
MODEL 1
REMARK VINA RESULT:    -9.4      0.000      0.000
ROOT
ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C 
ENDROOT
TORSDOF 0
ENDMDL
MODEL 2
REMARK VINA RESULT:    -8.7      1.234      2.345
ROOT
ATOM      1  C1  UNL     1       1.500   2.500   3.500  1.00  0.00     0.000 C 
ENDROOT
TORSDOF 0
ENDMDL
"""


def test_parse_valid_multi_model_pdbqt() -> None:
    parsed = parse_docked_pdbqt(VALID_MULTI_MODEL)
    assert len(parsed.poses) == 2
    assert parsed.poses[0].mode == 1
    assert parsed.poses[0].affinity == pytest.approx(-9.4)
    assert parsed.poses[1].affinity == pytest.approx(-8.7)
    assert parsed.poses[1].rmsd_low == pytest.approx(1.234)
    assert parsed.poses[1].rmsd_high == pytest.approx(2.345)
    assert parsed.affinity_map["1"]["affinity"] == pytest.approx(-9.4)
    assert parsed.affinity_map["2"]["rmsd_high"] == pytest.approx(2.345)


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   \n\n",
        "MODEL 1\nENDMDL\n",  # no atoms, no score
        "MODEL 1\nATOM      1  C1  UNL     1       1.000   2.000   3.000\nENDMDL\n",  # missing REMARK VINA RESULT
        "MODEL 1\nREMARK VINA RESULT:    nan      0.000      0.000\nATOM      1  C1  UNL     1       1.000   2.000   3.000\nENDMDL\n",
        "MODEL 1\nREMARK VINA RESULT:    -inf     0.000      0.000\nATOM      1  C1  UNL     1       1.000   2.000   3.000\nENDMDL\n",
        "MODEL 1\nREMARK VINA RESULT:    -9.0     0.000      0.000\nATOM      1  C1  UNL     1       1.000   2.000   3.000\n",  # unterminated MODEL
    ],
)
def test_parse_rejects_empty_nan_and_malformed_pdbqt(bad_text: str) -> None:
    with pytest.raises(EngineRuntimeError):
        parse_docked_pdbqt(bad_text)


def test_validate_input_ligand_pdbqt_limits() -> None:
    valid = (
        "ROOT\n"
        "ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C \n"
        "ENDROOT\n"
        "TORSDOF 5\n"
    )
    atoms, tors = validate_input_ligand_pdbqt(valid, max_atoms=300, max_torsions=48)
    assert (atoms, tors) == (1, 5)

    with pytest.raises(ValueError, match="exceeding limit"):
        validate_input_ligand_pdbqt(valid, max_torsions=4)

    with pytest.raises(ValueError, match="ROOT/ENDROOT"):
        validate_input_ligand_pdbqt(
            "ATOM      1  C1  UNL     1       1.000   2.000   3.000\n"
        )


@pytest.mark.parametrize(
    "suffix", ["BRANCH 1 2", "ENDBRANCH 1 2", "TORSDOF -1", "TORSDOF 1.5", "TORSDOF"]
)
def test_invalid_tree(suffix: str) -> None:
    with pytest.raises(ValueError):
        validate_input_ligand_pdbqt(VALID_MULTI_MODEL.split("TORSDOF")[0] + suffix)


@pytest.mark.parametrize(
    "declared,expected", [("", 2), ("TORSDOF 1", 2), ("TORSDOF 3", 3)]
)
def test_actual_torsions(declared: str, expected: int) -> None:
    text = (
        VALID_MULTI_MODEL.split("TORSDOF")[0]
        + "BRANCH 1 2\nBRANCH 2 3\nENDBRANCH 2 3\nENDBRANCH 1 2\n"
        + declared
    )
    assert validate_input_ligand_pdbqt(text) == (1, expected)
    with pytest.raises(ValueError, match="torsions"):
        validate_input_ligand_pdbqt(text, max_torsions=1)


@pytest.mark.parametrize(
    "bad",
    [
        VALID_MULTI_MODEL.replace("MODEL 1", "MODEL 2"),
        VALID_MULTI_MODEL.replace("MODEL 2", "MODEL 1"),
        VALID_MULTI_MODEL.replace("MODEL 2", "MODEL 3"),
        "ATOM  1\n" + VALID_MULTI_MODEL,
        VALID_MULTI_MODEL + "HETATM 1",
        VALID_MULTI_MODEL + "REMARK VINA RESULT: -1 0 0",
    ],
)
def test_strict_models(bad: str) -> None:
    with pytest.raises(EngineRuntimeError):
        parse_docked_pdbqt(bad)


@pytest.mark.parametrize(
    "line",
    [
        "ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 C ",
        "ATOM      1  O1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 OA",
        "ATOM      1  N1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 NA",
        "ATOM      1 CL1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 Cl",
        "ATOM      1 SI1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 Si",
        "ATOM      1  C1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 CG0",
        "ATOM      1  G0  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 G0",
        # 78-char OpenBabel-style lines with 2-letter type starting at col 77 (index 76)
        "ATOM      1  O1  UNL     1       1.000   2.000   3.000  1.00  0.00    -0.300OA",
        "ATOM      1  N1  UNL     1       1.000   2.000   3.000  1.00  0.00    -0.100NA",
    ],
)
def test_validate_input_ligand_pdbqt_accepts_valid_atom_types(line: str) -> None:
    text = f"ROOT\n{line}\nENDROOT\nTORSDOF 0\n"
    assert validate_input_ligand_pdbqt(text) == (1, 0)


@pytest.mark.parametrize(
    "bad_line",
    [
        "ATOM      1  B1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 B ",
        "ATOM      1  FE  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 Fe",
        "ATOM      1  X1  UNL     1       1.000   2.000   3.000  1.00  0.00     0.000 XX",
        # 78-char OpenBabel-style lines with unsupported 2-letter types at col 77 (index 76)
        # MUST NOT truncate to second char ('N'/'A'/'I'/'S') and bypass validation!
        "ATOM      1 ZN1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.500ZN",
        "ATOM      1 CA1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.500CA",
        "ATOM      1 MN1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.500MN",
        "ATOM      1 NI1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.500NI",
        "ATOM      1 AS1  UNL     1       1.000   2.000   3.000  1.00  0.00    +0.000AS",
        "ATOM      1  C1  UNL     1       1.000   2.000   3.000",
    ],
)
def test_validate_input_ligand_pdbqt_rejects_unsupported_atom_types(
    bad_line: str,
) -> None:
    text = f"ROOT\n{bad_line}\nENDROOT\nTORSDOF 0\n"
    with pytest.raises(ValueError, match="Unsupported AutoDock ligand atom type"):
        validate_input_ligand_pdbqt(text)
