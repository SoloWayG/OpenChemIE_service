from __future__ import annotations

import base64
import logging

logger = logging.getLogger(__name__)

_AUTODOCK_TO_ELEMENT: dict[str, str] = {
    "A": "C",
    "C": "C",
    "CG0": "C",
    "CG1": "C",
    "CG2": "C",
    "CG3": "C",
    "N": "N",
    "NA": "N",
    "NS": "N",
    "O": "O",
    "OA": "O",
    "OS": "O",
    "S": "S",
    "SA": "S",
    "H": "H",
    "HD": "H",
    "HS": "H",
    "F": "F",
    "CL": "Cl",
    "BR": "Br",
    "I": "I",
    "P": "P",
    "B": "B",
    "SI": "Si",
    "FE": "Fe",
    "ZN": "Zn",
    "MG": "Mg",
    "MN": "Mn",
    "CA": "Ca",
    "CU": "Cu",
}


def _extract_first_model_block(pdbqt_text: str) -> str:
    """Return only the first MODEL block (best-ranked pose) when multi-model PDBQT is given."""
    lines = pdbqt_text.splitlines()
    in_model = False
    found_model = False
    out: list[str] = []
    for line in lines:
        if line.startswith("MODEL"):
            if found_model:
                break
            found_model = True
            in_model = True
            out.append(line)
            continue
        if line.startswith("ENDMDL") and in_model:
            out.append(line)
            break
        if not found_model or in_model:
            out.append(line)
    return "\n".join(out)


def _autodock_type_to_element(atom_name: str, ad_type: str) -> str:
    cleaned = ad_type.strip().upper()
    if cleaned in _AUTODOCK_TO_ELEMENT:
        return _AUTODOCK_TO_ELEMENT[cleaned]
    if len(cleaned) >= 2 and cleaned[:2] in _AUTODOCK_TO_ELEMENT:
        return _AUTODOCK_TO_ELEMENT[cleaned[:2]]
    if cleaned and cleaned[0] in _AUTODOCK_TO_ELEMENT:
        return _AUTODOCK_TO_ELEMENT[cleaned[0]]
    letters = "".join(ch for ch in atom_name.strip() if ch.isalpha())
    # Per PDB column 13 rules, a leading space in atom_name marks a 1-letter element
    # (e.g. " CA " / " CAA" is carbon, whereas "CA  " / "CL1 " is Ca / Cl).
    if (
        not atom_name.startswith(" ")
        and len(letters) >= 2
        and letters[:2].upper() in _AUTODOCK_TO_ELEMENT
    ):
        return _AUTODOCK_TO_ELEMENT[letters[:2].upper()]
    if letters:
        return letters[0].upper()
    return "C"


def _parse_pdbqt_heavy_coords(pdbqt_text: str) -> list[tuple[float, float, float]]:
    """Extract 3D coordinates of heavy (or all) atoms from the first MODEL block."""
    first_model = _extract_first_model_block(pdbqt_text)
    heavy: list[tuple[float, float, float]] = []
    all_coords: list[tuple[float, float, float]] = []
    for line in first_model.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        atom_name = line[12:16]
        ad_type = line[76:].strip() if len(line) > 76 else ""
        if not ad_type:
            parts = line[54:].split()
            ad_type = parts[-1] if parts and parts[-1][0].isalpha() else ""
        elem = _autodock_type_to_element(atom_name, ad_type)
        all_coords.append((x, y, z))
        if elem != "H":
            heavy.append((x, y, z))
    return heavy or all_coords


def _find_pocket_residues(
    receptor_pdb_text: str,
    ligand_coords: list[tuple[float, float, float]],
    cutoff: float = 4.5,
) -> dict[str, list[int]]:
    """Find receptor (chain -> sorted resi ints) within cutoff Angstroms of ligand atoms."""
    if not ligand_coords:
        return {}
    xs = [c[0] for c in ligand_coords]
    ys = [c[1] for c in ligand_coords]
    zs = [c[2] for c in ligand_coords]
    min_x, max_x = min(xs) - cutoff, max(xs) + cutoff
    min_y, max_y = min(ys) - cutoff, max(ys) + cutoff
    min_z, max_z = min(zs) - cutoff, max(zs) + cutoff
    cutoff_sq = cutoff * cutoff

    pocket: dict[str, set[int]] = {}
    for line in receptor_pdb_text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            if x < min_x or x > max_x:
                continue
            y = float(line[38:46])
            if y < min_y or y > max_y:
                continue
            z = float(line[46:54])
            if z < min_z or z > max_z:
                continue
            resi = int(line[22:26].strip())
        except ValueError:
            continue
        chain = line[21].strip()
        if any(
            (x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2 <= cutoff_sq
            for lx, ly, lz in ligand_coords
        ):
            pocket.setdefault(chain, set()).add(resi)
    return {chain: sorted(resis) for chain, resis in sorted(pocket.items())}


def _pdbqt_first_model_to_pdb(pdbqt_text: str) -> str:
    """Fallback conversion: strip PDBQT torsion tags and write clean HETATM PDB records."""
    first_model = _extract_first_model_block(pdbqt_text)
    heavy_lines: list[str] = []
    all_lines: list[str] = []
    serial = 1
    for line in first_model.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        atom_name = line[12:16]
        ad_type = line[76:].strip() if len(line) > 76 else ""
        if not ad_type:
            parts = line[54:].split()
            ad_type = parts[-1] if parts and parts[-1][0].isalpha() else ""
        elem = _autodock_type_to_element(atom_name, ad_type)
        # Preserve standard PDB columns 1-54 (serial..z) and place canonical element in cols 77-78.
        coords = line[30:54]
        res_part = line[16:30]
        clean_name = atom_name if atom_name.strip() else f" {elem:<3s}"[:4]
        pdb_line = (
            f"HETATM{serial:5d} {clean_name[:4]}{res_part[:14]}{coords}"
            f"  1.00  0.00          {elem:>2s}"
        )
        serial += 1
        all_lines.append(pdb_line)
        if elem != "H":
            heavy_lines.append(pdb_line)
    chosen = heavy_lines or all_lines
    if not chosen:
        return ""
    chosen.append("END")
    return "\n".join(chosen) + "\n"


def _docked_pdbqt_to_viewer_model(docked_pdbqt_text: str) -> tuple[str, str]:
    """Convert the top docked PDBQT pose into an RDKit 3D SDF block (with clean PDB fallback).

    3Dmol.js does not reliably parse AutoDock/Uni-Dock PDBQT torsion trees (ROOT/BRANCH)
    or AutoDock atom types (OA, HD, NA, A), which caused docked ligands to render with
    missing atoms and zero bonds. Converting to SDF preserves exact bond orders and elements.
    """
    first_model = _extract_first_model_block(docked_pdbqt_text)
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate
        from rdkit import Chem

        pmol = PDBQTMolecule(first_model, poses_to_read=1, skip_typing=True)
        rdkit_mols = RDKitMolCreate.from_pdbqt_mol(pmol)
        mol = next((m for m in rdkit_mols if m is not None), None)
        if mol is not None and mol.GetNumAtoms() > 0:
            try:
                display_mol = Chem.RemoveHs(mol)
                if display_mol.GetNumAtoms() > 0:
                    mol = display_mol
            except Exception:
                pass
            sdf_block = Chem.MolToMolBlock(mol, confId=0)
            if sdf_block and sdf_block.strip():
                return sdf_block, "sdf"
    except Exception as exc:
        logger.debug("Meeko PDBQT->SDF conversion fallback to PDB: %s", exc)

    pdb_block = _pdbqt_first_model_to_pdb(first_model)
    if pdb_block:
        return pdb_block, "pdb"
    return "", "pdb"


def build_docking_visualization_b64(
    receptor_pdb_text: str, docked_pdbqt_text: str
) -> str | None:
    """Render an interactive 3Dmol HTML viewer in memory and return UTF-8 base64 string."""
    if not receptor_pdb_text or not docked_pdbqt_text:
        return None
    try:
        import py3Dmol

        ligand_data, ligand_fmt = _docked_pdbqt_to_viewer_model(docked_pdbqt_text)
        if not ligand_data or not ligand_data.strip():
            return None

        ligand_coords = _parse_pdbqt_heavy_coords(docked_pdbqt_text)
        pocket_residues = _find_pocket_residues(
            receptor_pdb_text, ligand_coords, cutoff=4.5
        )

        viewer = py3Dmol.view(width=800, height=540)
        viewer.setBackgroundColor("white")
        viewer.addModel(receptor_pdb_text, "pdb")
        viewer.setStyle(
            {"model": 0},
            {"cartoon": {"color": "spectrum", "opacity": 0.85}},
        )
        viewer.addModel(ligand_data, ligand_fmt)
        viewer.setStyle(
            {"model": 1},
            {
                "stick": {"colorscheme": "cyanCarbon", "radius": 0.22},
                "sphere": {"colorscheme": "cyanCarbon", "scale": 0.25},
            },
        )
        for chain, resis in pocket_residues.items():
            sel: dict[str, object] = {"model": 0, "resi": resis}
            if chain:
                sel["chain"] = chain
            viewer.addStyle(
                sel,
                {"stick": {"colorscheme": "lightgreyCarbon", "radius": 0.11}},
            )
        viewer.zoomTo({"model": 1})
        viewer.zoom(0.82)
        html = viewer._make_html()
        return base64.b64encode(html.encode("utf-8")).decode("ascii")
    except Exception as exc:
        logger.warning("Visualization generation failed: %s", exc)
        return None
