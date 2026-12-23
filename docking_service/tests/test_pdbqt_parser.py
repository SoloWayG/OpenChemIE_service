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
