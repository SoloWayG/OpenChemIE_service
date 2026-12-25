from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .errors import EngineRuntimeError
from .schemas import PoseResult

_VINA_RESULT_RE = re.compile(
    r"^\s*REMARK\s+VINA\s+RESULT:\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)\s*$",
    re.IGNORECASE,
)

VALID_AUTODOCK_LIGAND_ATOM_TYPES: frozenset[str] = frozenset(
    {
        "C",
        "A",
        "N",
        "NA",
        "NS",
        "OA",
        "OS",
        "SA",
        "S",
        "H",
        "HD",
        "HS",
        "P",
        "F",
        "Cl",
        "Br",
        "I",
        "Si",
        "CG0",
        "CG1",
        "CG2",
        "CG3",
        "G0",
        "G1",
        "G2",
        "G3",
        "W",
    }
)


def _extract_pdbqt_atom_type(line: str) -> str:
    """Extract AutoDock atom type from a PDBQT ATOM/HETATM record."""
    if len(line) >= 78:
        if line[76:77].isalpha() or (
            line[75:76].isspace() and not line[76:77].isspace()
        ):
            return line[76:80].strip()
        ad_type = line[77:80].strip()
        if ad_type:
            return ad_type
    trailing = line[54:].split()
    return trailing[-1] if trailing else ""


@dataclass(frozen=True)
class ParsedDockingOutput:
    poses: list[PoseResult]
    affinity_map: dict[str, dict[str, float]]
    raw_pdbqt: str


def _parse_finite_float(token: str, field_name: str) -> float:
    try:
        value = float(token)
    except ValueError as exc:
        raise EngineRuntimeError(
            f"Non-numeric {field_name} in PDBQT output: {token!r}"
        ) from exc
    if not math.isfinite(value):
        raise EngineRuntimeError(f"Non-finite {field_name} in PDBQT output: {token!r}")
    return value


def parse_docked_pdbqt(pdbqt_text: str) -> ParsedDockingOutput:
    """Strictly parse multi-model Vina/Uni-Dock PDBQT poses and scores.

    Guarantees:
    - at least one pose with ATOM/HETATM coordinates;
    - exact 1-to-1 correspondence between coordinate models and finite VINA scores;
    - unique sequential 1-based mode IDs.
    """
    if not pdbqt_text or not pdbqt_text.strip():
        raise EngineRuntimeError(
            "Docking output PDBQT is empty", error_code="empty_docking_output"
        )

    lines = pdbqt_text.splitlines()
    has_model_blocks = any(line.startswith("MODEL") for line in lines)

    blocks: list[list[str]] = []
    if has_model_blocks:
        current: list[str] | None = None
        for line in lines:
            if line.startswith("MODEL"):
                if current is not None:
                    raise EngineRuntimeError(
                        "Malformed PDBQT: nested MODEL without ENDMDL"
                    )
                if line.split() != ["MODEL", str(len(blocks) + 1)]:
                    raise EngineRuntimeError(
                        "Malformed PDBQT: expected sequential MODEL numbers starting at 1"
                    )
                current = [line]
            elif line.startswith("ENDMDL"):
                if current is None:
                    raise EngineRuntimeError("Malformed PDBQT: ENDMDL without MODEL")
                current.append(line)
                blocks.append(current)
                current = None
            elif current is not None:
                current.append(line)
            elif re.match(
                r"^\s*(?:ATOM\b|HETATM\b|REMARK\s+VINA\s+RESULT\b)", line, re.IGNORECASE
            ):
                raise EngineRuntimeError("Malformed PDBQT: pose data outside MODEL")
        if current is not None:
            raise EngineRuntimeError("Malformed PDBQT: unterminated MODEL block")
    else:
        blocks = [lines]

    poses: list[PoseResult] = []
    affinity_map: dict[str, dict[str, float]] = {}

    for idx, block in enumerate(blocks, start=1):
        score_match: re.Match[str] | None = None
        atom_count = 0
        for line in block:
            if line.startswith(("ATOM  ", "HETATM")):
                if len(line) < 54:
                    raise EngineRuntimeError(
                        f"Truncated coordinate line in docked pose model {idx}: {line!r}"
                    )
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError as exc:
                    raise EngineRuntimeError(
                        f"Non-numeric coordinates in docked pose model {idx}: {line!r}"
                    ) from exc
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise EngineRuntimeError(
                        f"Non-finite coordinates in docked pose model {idx}"
                    )
                atom_count += 1
            elif re.match(r"^\s*REMARK\s+VINA\s+RESULT\b", line, re.IGNORECASE):
                if score_match is not None:
                    raise EngineRuntimeError(
                        f"Duplicate REMARK VINA RESULT in model {idx}"
                    )
                score_match = _VINA_RESULT_RE.match(line)
                if score_match is None:
                    raise EngineRuntimeError(
                        f"Malformed REMARK VINA RESULT line: {line!r}"
                    )

        if atom_count == 0:
            raise EngineRuntimeError(
                f"Docked pose model {idx} contains zero ATOM/HETATM coordinates"
            )
        if score_match is None:
            raise EngineRuntimeError(
                f"Docked pose model {idx} is missing REMARK VINA RESULT score"
            )

        affinity = _parse_finite_float(score_match.group(1), "affinity")
        rmsd_low = _parse_finite_float(score_match.group(2), "rmsd_low")
        rmsd_high = _parse_finite_float(score_match.group(3), "rmsd_high")

        poses.append(
            PoseResult(
                mode=idx, affinity=affinity, rmsd_low=rmsd_low, rmsd_high=rmsd_high
            )
        )
        affinity_map[str(idx)] = {
            "affinity": affinity,
            "rmsd_low": rmsd_low,
            "rmsd_high": rmsd_high,
        }

    if not poses:
        raise EngineRuntimeError(
            "Docking produced zero valid poses", error_code="no_docked_poses"
        )

    return ParsedDockingOutput(
        poses=poses, affinity_map=affinity_map, raw_pdbqt=pdbqt_text
    )


def validate_input_ligand_pdbqt(
    pdbqt_text: str,
    *,
    max_atoms: int | None = None,
    max_torsions: int | None = None,
) -> tuple[int, int]:
    """Pre-validate prepared ligand PDBQT before invoking Vina/Uni-Dock.

    Returns (atom_count, torsion_count). Raises ValueError on malformed or out-of-bounds PDBQT.
    """
    if not pdbqt_text or not pdbqt_text.strip():
        raise ValueError("Prepared ligand PDBQT is empty")

    has_root = False
    has_endroot = False
    atom_count = 0
    depth = branch_count = 0
    torsdof: int | None = None
    bad_atom_types: list[str] = []

    for line in pdbqt_text.splitlines():
        stripped = line.strip()
        if stripped == "ROOT":
            has_root = True
        elif stripped == "ENDROOT":
            has_endroot = True
        elif stripped.startswith("BRANCH"):
            branch_count += 1
            depth += 1
        elif stripped.startswith("ENDBRANCH"):
            depth -= 1
            if depth < 0:
                raise ValueError("Unexpected ENDBRANCH")
        elif stripped.startswith("TORSDOF"):
            if torsdof is not None or not re.fullmatch(r"TORSDOF\s+[0-9]+", stripped):
                raise ValueError(f"Invalid TORSDOF line: {line!r}")
            torsdof = int(stripped.split()[1])
        elif line.startswith(("ATOM  ", "HETATM")):
            atom_count += 1
            if len(line) < 54:
                raise ValueError(f"Truncated coordinate line in PDBQT: {line!r}")
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError as exc:
                raise ValueError(f"Non-numeric coordinates in PDBQT: {line!r}") from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError("Non-finite coordinates in ligand PDBQT")
            ad_type = _extract_pdbqt_atom_type(line)
            if ad_type not in VALID_AUTODOCK_LIGAND_ATOM_TYPES:
                bad_atom_types.append(ad_type or "<missing>")

    if not (has_root and has_endroot):
        raise ValueError("Ligand PDBQT missing ROOT/ENDROOT torsion tree")
    if atom_count == 0:
        raise ValueError("Ligand PDBQT contains zero atoms")
    if bad_atom_types:
        unique_bad = sorted(set(bad_atom_types))
        raise ValueError(
            f"Unsupported AutoDock ligand atom type(s) in PDBQT: {', '.join(unique_bad)}"
        )

    if depth:
        raise ValueError("Unclosed BRANCH")
    torsions = max(torsdof or 0, branch_count)
    if max_atoms is not None and atom_count > max_atoms:
        raise ValueError(f"Ligand has {atom_count} atoms, exceeding limit {max_atoms}")
    if max_torsions is not None and torsions > max_torsions:
        raise ValueError(
            f"Ligand has {torsions} torsions, exceeding limit {max_torsions}"
        )

    return atom_count, torsions
