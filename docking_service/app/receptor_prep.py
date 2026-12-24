from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

import gemmi

from .config import Settings
from .errors import ReceptorPrepError
from .rcsb import RawStructure
from .schemas import ReceptorPrepOptions
from .singleflight import SingleFlight

logger = logging.getLogger(__name__)

RECEPTOR_CACHE_SCHEMA_VERSION = "v6"
_MAX_PEPTIDE_LIGAND_LENGTH = 15
_MIN_PROTEIN_CHAIN_LENGTH = 20
_MAX_SKIPPED_BAD_RESIDUES = 10
_MEEKO_BAD_RESIDUE_KEY_RE = re.compile(
    r"corresponding to key\s+([A-Za-z0-9]*:-?\d+[A-Za-z]?)"
)

_MEEKO_PADDING_MISMATCH_RE = re.compile(
    r"Expected\s+\d+\s+paddings\s+for\s+\(\s*([A-Za-z0-9]*:-?\d+[A-Za-z]?)"
    r"\s*,\s*([A-Za-z0-9]*:-?\d+[A-Za-z]?)\s*\)"
)

# Standard amino acids + DNA/RNA
STANDARD_POLYMER_RESIDUES: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "HID",
        "HIE",
        "HIP",
        "CYX",
        "ASH",
        "GLH",
        "DA",
        "DC",
        "DG",
        "DT",
        "A",
        "C",
        "G",
        "U",
    }
)

# Modified polymer residues supported natively by Meeko 0.9.0 residue_chem_templates.json
MEEKO_SUPPORTED_MODIFIED_RESIDUES: frozenset[str] = frozenset({"TPO", "SEP", "PTR"})

# Phosphate hydrogens added by PDBFixer that conflict with Meeko's dianionic pH 7.4 templates
PHOSPHO_EXCESS_HYDROGENS: frozenset[str] = frozenset({"HOP2", "HOP3"})

# Metal / halogen ions supported by Meeko + Vina/Uni-Dock
SUPPORTED_IONS: frozenset[str] = frozenset(
    {"MG", "ZN", "CA", "FE", "MN", "CU", "K", "NA", "CL"}
)

# Common waters, crystallization buffers, salts, cryoprotectants (excluded as drug-like co-crystal ligands)
SOLVENT_AND_BUFFER_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",
        "H2O",
        "SO4",
        "PO4",
        "NO3",
        "CO3",
        "CL",
        "BR",
        "IOD",
        "NA",
        "K",
        "CA",
        "MG",
        "ZN",
        "MN",
        "FE",
        "CU",
        "NI",
        "CO",
        "CD",
        "GOL",
        "EDO",
        "PEG",
        "PGE",
        "1PE",
        "P6G",
        "PG4",
        "MPD",
        "DMS",
        "DMSO",
        "BME",
        "DTT",
        "TRS",
        "MES",
        "EPE",
        "HEP",
        "ACT",
        "ACY",
        "FMT",
        "CIT",
        "TAR",
        "SUC",
        "GLC",
        "FUC",
        "MAN",
        "GAL",
        "NAG",
        "NDG",
        "BMA",
        "TRE",
        "MLA",
        "IMD",
        "AZI",
        "SCN",
        "EOH",
        "MOH",
        "IPA",
        "ACE",
        "NME",
        "NH2",
        "UNX",
        "UNL",
        "MSE",
    }
)

# Catalytic cofactors commonly retained when keep_cofactors=True
COMMON_COFACTORS: frozenset[str] = frozenset(
    {
        "HEM",
        "HEC",
        "HEA",
        "FAD",
        "FMN",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "ATP",
        "ADP",
        "AMP",
        "GTP",
        "GDP",
        "SAM",
        "SAH",
        "PLP",
    }
)


@dataclass(frozen=True)
class CocrystalLigandInfo:
    resname: str
    chain: str
    seq_id: str
    heavy_atom_count: int
    coords: list[tuple[float, float, float]]


@dataclass(frozen=True)
class PreparedReceptor:
    pdb_id: str
    receptor_hash: str
    receptor_pdbqt_path: Path
    clean_pdb_path: Path
    cocrystal_ligands: list[CocrystalLigandInfo]
    residue_coords: dict[
        str, list[tuple[float, float, float]]
    ]  # "CHAIN:RESSEQ" -> coords
    protein_coords: list[tuple[float, float, float]]
    prep_report: dict[str, Any]
    cache_hit: bool
    warnings: list[str] = field(default_factory=list)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    try:
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _select_best_altloc_atoms(residue: gemmi.Residue) -> list[gemmi.Atom]:
    """Deduplicate alternate conformations by keeping '' / 'A' / highest occupancy per atom name."""
    by_name: dict[str, list[gemmi.Atom]] = {}
    for atom in residue:
        by_name.setdefault(atom.name, []).append(atom)

    selected: list[gemmi.Atom] = []
    for atoms in by_name.values():
        if len(atoms) == 1:
            chosen = atoms[0]
        else:

            def _rank(a: gemmi.Atom) -> tuple[int, float, int]:
                alt = a.altloc
                is_blank = 2 if alt in ("\x00", "", " ") else (1 if alt == "A" else 0)
                return (is_blank, float(a.occ), -ord(alt) if alt else 0)

            chosen = max(atoms, key=_rank)
        clone = chosen.clone()
        clone.altloc = "\x00"
        selected.append(clone)
    return selected


def _extract_structure_inventory(
    st: gemmi.Structure,
    options: ReceptorPrepOptions,
) -> tuple[
    gemmi.Structure,
    list[CocrystalLigandInfo],
    dict[str, list[tuple[float, float, float]]],
    list[tuple[float, float, float]],
    dict[str, Any],
    list[str],
]:
    """Parse raw structure via gemmi: extract co-crystal ligands before cleaning, build clean receptor."""
    if len(st) == 0:
        raise ReceptorPrepError(
            "Structure contains zero models", error_code="empty_structure"
        )

    model = st[0]
    available_chains = [ch.name for ch in model]
    if options.chains is not None:
        selected_chain_set = set(options.chains)
        missing_chains = [c for c in options.chains if c not in available_chains]
        if missing_chains:
            raise ReceptorPrepError(
                f"Requested chain(s) not found in structure: {missing_chains} (available: {available_chains})",
                error_code="chain_not_found",
            )
    else:
        selected_chain_set = set(available_chains)

    cocrystal_ligands: list[CocrystalLigandInfo] = []
    residue_coords: dict[str, list[tuple[float, float, float]]] = {}
    protein_coords: list[tuple[float, float, float]] = []
    kept_modified: list[str] = []
    kept_ions: list[str] = []
    kept_cofactors: list[str] = []
    removed_hetatms: set[str] = set()
    warnings: list[str] = []

    clean_st = gemmi.Structure()
    clean_st.name = st.name
    clean_st.cell = st.cell
    clean_st.spacegroup_hm = st.spacegroup_hm
    clean_model = gemmi.Model("1")

    supported = STANDARD_POLYMER_RESIDUES | MEEKO_SUPPORTED_MODIFIED_RESIDUES | {"MSE"}
    has_protein_chain = options.chains is None and any(
        sum(res.name.strip().upper() in supported for res in chain.get_polymer())
        >= _MIN_PROTEIN_CHAIN_LENGTH
        for chain in model
    )
    extracted_peptides: list[str] = []
    for chain in model:
        if chain.name not in selected_chain_set:
            continue

        polymer_res_keys: set[tuple[int, str, str]] = set()
        polymer = chain.get_polymer()
        for res in polymer:
            polymer_res_keys.add((res.seqid.num, res.seqid.icode, res.name))

        unknown = set()
        if has_protein_chain and 1 <= len(polymer) <= _MAX_PEPTIDE_LIGAND_LENGTH:
            unknown = {res.name.strip().upper() for res in polymer} - supported
        peptide_coords: list[tuple[float, float, float]] = []
        new_chain = gemmi.Chain(chain.name)
        for res in chain:
            rname = res.name.strip().upper()
            rkey = (res.seqid.num, res.seqid.icode, res.name)
            is_polymer = rkey in polymer_res_keys or (
                rname in STANDARD_POLYMER_RESIDUES
                and res.het_flag != "H"
                and res.entity_type != gemmi.EntityType.NonPolymer
            )

            if rname in ("HOH", "WAT", "DOD"):
                removed_hetatms.add(rname)
                continue

            atoms = _select_best_altloc_atoms(res)
            heavy_coords = [
                (float(a.pos.x), float(a.pos.y), float(a.pos.z))
                for a in atoms
                if a.element != gemmi.Element("H") and a.element != gemmi.Element("D")
            ]

            if unknown and rkey in polymer_res_keys:
                peptide_coords.extend(heavy_coords)
                continue

            is_retained_cofactor = rname in COMMON_COFACTORS and options.keep_cofactors

            # Record organic co-crystal ligand candidates BEFORE cleaning.
            # Exclude cofactors retained in the receptor so they are not selected as auto-docking pockets
            # on top of themselves (callers wishing to dock into a cofactor site pass keep_cofactors=False).
            if (
                not is_polymer
                and not is_retained_cofactor
                and rname not in SOLVENT_AND_BUFFER_RESNAMES
                and rname not in MEEKO_SUPPORTED_MODIFIED_RESIDUES
                and rname not in SUPPORTED_IONS
                and len(heavy_coords) >= 6
            ):
                seq_str = f"{res.seqid.num}{res.seqid.icode.strip()}"
                cocrystal_ligands.append(
                    CocrystalLigandInfo(
                        resname=rname,
                        chain=chain.name,
                        seq_id=seq_str,
                        heavy_atom_count=len(heavy_coords),
                        coords=heavy_coords,
                    )
                )

            keep = False
            if is_polymer:
                if rname in STANDARD_POLYMER_RESIDUES:
                    keep = True
                elif (
                    rname in MEEKO_SUPPORTED_MODIFIED_RESIDUES
                    and options.keep_modified_residues
                ):
                    keep = True
                    kept_modified.append(f"{chain.name}:{rname}:{res.seqid.num}")
                elif rname == "MSE":
                    # Kept temporarily so PDBFixer replaces MSE -> MET cleanly
                    keep = True
                else:
                    # Unknown modified polymer residue: allow PDBFixer to replace if possible
                    keep = True
                    warnings.append(
                        f"Non-standard polymer residue {chain.name}:{rname}:{res.seqid.num} retained for repair"
                    )
            elif rname in SUPPORTED_IONS and options.keep_ions:
                keep = True
                kept_ions.append(f"{chain.name}:{rname}:{res.seqid.num}")
            elif rname in COMMON_COFACTORS and options.keep_cofactors:
                # Only keep cofactors when explicitly requested and not replaced by PDBFixer
                keep = True
                kept_cofactors.append(f"{chain.name}:{rname}:{res.seqid.num}")
            else:
                removed_hetatms.add(rname)

            if keep and atoms:
                new_res = gemmi.Residue()
                new_res.name = res.name
                new_res.seqid = res.seqid
                new_res.subchain = res.subchain
                new_res.entity_type = res.entity_type
                new_res.het_flag = res.het_flag
                for a in atoms:
                    new_res.add_atom(a)
                new_chain.add_residue(new_res)

                res_key_str = f"{chain.name}:{res.seqid.num}{res.seqid.icode.strip()}"
                if heavy_coords:
                    residue_coords[res_key_str] = heavy_coords
                    if is_polymer:
                        protein_coords.extend(heavy_coords)

        if unknown:
            summary = f"{chain.name}:{len(polymer)}res:{','.join(sorted(unknown))}"
            extracted_peptides.append(summary)
            if len(peptide_coords) >= 6:
                cocrystal_ligands.append(
                    CocrystalLigandInfo(
                        resname=f"PEP_{chain.name.strip().upper()}",
                        chain=chain.name,
                        seq_id=f"{polymer[0].seqid}-{polymer[-1].seqid}",
                        heavy_atom_count=len(peptide_coords),
                        coords=peptide_coords,
                    )
                )
                warnings.append(
                    f"Extracted short non-standard peptide chain {summary} as a co-crystal ligand"
                )
            else:
                warnings.append(
                    f"Removed short non-standard peptide chain {summary}; fewer than 6 heavy atoms for a co-crystal ligand"
                )

        if len(new_chain) > 0:
            clean_model.add_chain(new_chain)

    if len(clean_model) == 0 or not protein_coords:
        raise ReceptorPrepError(
            "No protein residues remained after receptor filtering",
            error_code="empty_receptor",
        )

    clean_st.add_model(clean_model)
    clean_st.setup_entities()

    # Sort co-crystal ligands deterministically: largest heavy-atom count first, then chain, seq_id
    cocrystal_ligands.sort(
        key=lambda c: (-c.heavy_atom_count, c.chain, c.resname, c.seq_id)
    )

    prep_report: dict[str, Any] = {
        "extracted_peptide_ligands": extracted_peptides,
        "chains_available": available_chains,
        "chains_selected": sorted(selected_chain_set),
        "kept_modified_residues": kept_modified,
        "kept_ions": kept_ions,
        "kept_cofactors": kept_cofactors,
        "removed_hetatms": sorted(removed_hetatms),
        "cocrystal_ligands_found": [
            {
                "resname": c.resname,
                "chain": c.chain,
                "seq_id": c.seq_id,
                "heavy_atoms": c.heavy_atom_count,
            }
            for c in cocrystal_ligands
        ],
    }
    return (
        clean_st,
        cocrystal_ligands,
        residue_coords,
        protein_coords,
        prep_report,
        warnings,
    )


def _strip_phospho_excess_hydrogens(pdb_text: str) -> tuple[str, int]:
    """Strip HOP2/HOP3 hydrogens on TPO/SEP/PTR so they match Meeko's dianionic pH 7.4 templates."""
    out_lines: list[str] = []
    removed = 0
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 20:
            atom_name = line[12:16].strip()
            res_name = line[17:20].strip().upper()
            if (
                res_name in MEEKO_SUPPORTED_MODIFIED_RESIDUES
                and atom_name in PHOSPHO_EXCESS_HYDROGENS
            ):
                removed += 1
                continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n", removed


def _run_pdbfixer_on_pdb_string(
    clean_pdb_text: str,
    options: ReceptorPrepOptions,
    warnings: list[str],
    *,
    add_missing_atoms: bool = True,
) -> tuple[str, dict[str, Any]]:
    from openmm.app import PDBFile
    from pdbfixer import PDBFixer

    fixer = PDBFixer(pdbfile=io.StringIO(clean_pdb_text))
    # Do NOT rebuild long missing loops automatically (can block active site)
    fixer.missingResidues = {}

    fixer.findNonstandardResidues()
    replaced_nonstandard: list[str] = []
    preserved_nonstandard: list[str] = []
    filtered_nonstandard = []
    for residue, replacement in fixer.nonstandardResidues:
        rname = residue.name.strip().upper()
        if (
            rname in MEEKO_SUPPORTED_MODIFIED_RESIDUES
            and options.keep_modified_residues
        ):
            preserved_nonstandard.append(f"{residue.chain.id}:{rname}:{residue.id}")
        else:
            filtered_nonstandard.append((residue, replacement))
            replaced_nonstandard.append(
                f"{residue.chain.id}:{rname}:{residue.id}->{replacement}"
            )
    fixer.nonstandardResidues = filtered_nonstandard
    if filtered_nonstandard:
        fixer.replaceNonstandardResidues()

    fixer.findMissingAtoms()
    # Do NOT synthesize unminimized C-terminal OXT atoms on truncated chains:
    # PDBFixer places OXT within ~1.8 A of CA (e.g. 8AWG THR A:231), causing false CA-OXT bonds in RDKit/Meeko.
    fixer.missingTerminals = {}
    if not add_missing_atoms:
        fixer.missingAtoms = {}
    rebuilt_keys = sorted(
        f"{str(res.chain.id).strip()}:{str(res.id).strip()}"
        f"{(getattr(res, 'insertionCode', None) or '').strip()}"
        for res, atoms in fixer.missingAtoms.items()
        if atoms
    )
    missing_atoms_count = sum(len(atoms) for atoms in fixer.missingAtoms.values())
    if missing_atoms_count > 0:
        fixer.addMissingAtoms()

    fixer.addMissingHydrogens(pH=options.ph)

    buf = io.StringIO()
    PDBFile.writeFile(fixer.topology, fixer.positions, buf, keepIds=True)
    fixed_pdb = buf.getvalue()

    fixed_pdb, stripped_h = _strip_phospho_excess_hydrogens(fixed_pdb)
    if stripped_h > 0:
        warnings.append(
            f"Stripped {stripped_h} protonated phosphate hydrogen(s) (HOP2/HOP3) on TPO/SEP/PTR to match pH {options.ph} dianionic Meeko templates"
        )

    return fixed_pdb, {
        "pdbfixer_used": True,
        "replaced_nonstandard": replaced_nonstandard,
        "preserved_nonstandard": preserved_nonstandard,
        "rebuilt_missing_atom_residues": rebuilt_keys,
        "pdbfixer_skipped_missing_atoms": not add_missing_atoms,
        "added_missing_heavy_atoms": missing_atoms_count,
        "stripped_phospho_hydrogens": stripped_h,
    }


def _strip_pdb_residue_keys(
    pdb_text: str, residue_keys: set[str], *, cofactors: set[str] | None = None
) -> str:
    """Remove residues, their connectivity records and dangling chain terminators."""
    if not residue_keys and not cofactors:
        return pdb_text

    def removed(line: str) -> bool:
        chain = line[20:22].strip()
        seq = line[22:26].strip()
        return f"{chain}:{seq}{line[26:27].strip()}" in residue_keys or bool(
            cofactors and f"{chain}:{line[17:20].strip().upper()}:{seq}" in cofactors
        )

    lines = pdb_text.splitlines(keepends=True)
    deleted = {
        line[6:11].strip()
        for line in lines
        if line.startswith(("ATOM  ", "HETATM")) and removed(line)
    }
    kept: list[str] = []
    last_chain: str | None = None
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM", "ANISOU")):
            if removed(line):
                continue
            if not line.startswith("ANISOU"):
                last_chain = line[20:22].strip()
        elif line.startswith("TER"):
            chain = line[20:22].strip()
            orphan = last_chain is None or (chain and chain != last_chain)
            last_chain = None
            if orphan:
                continue
            if removed(line):
                kept.append("TER\n")
                continue
        elif line.startswith("CONECT") and any(
            line[i : i + 5].strip() in deleted for i in range(6, len(line), 5)
        ):
            continue
        kept.append(line)
    return "".join(kept)


def _remap_chain(key: str, mapping: dict[str, str]) -> str:
    chain, sep, rest = key.partition(":")
    return mapping.get(chain, chain) + sep + rest


def _final_coordinates(
    pdb_text: str, short_to_orig: dict[str, str]
) -> tuple[
    dict[str, list[tuple[float, float, float]]], list[tuple[float, float, float]]
]:
    residues: dict[str, list[tuple[float, float, float]]] = {}
    protein: list[tuple[float, float, float]] = []
    for chain in gemmi.read_pdb_string(pdb_text)[0]:
        original = short_to_orig.get(chain.name, chain.name)
        for res in chain:
            coords = [
                (a.pos.x, a.pos.y, a.pos.z) for a in res if not a.element.is_hydrogen
            ]
            if not coords:
                continue
            residues.setdefault(
                f"{original}:{res.seqid.num}{res.seqid.icode.strip()}", []
            ).extend(coords)
            if res.name not in COMMON_COFACTORS and res.name not in SUPPORTED_IONS:
                protein.extend(coords)
    if not protein:
        raise ReceptorPrepError(
            "No protein atoms remain after preparation", error_code="empty_receptor"
        )
    return residues, protein


def _extract_bad_residue_key(
    exc_text: str, skipped: set[str], rebuilt: set[str]
) -> str | None:
    match = _MEEKO_BAD_RESIDUE_KEY_RE.search(exc_text)
    if match and match.group(1) not in skipped:
        return match.group(1)

    fallback = None
    for pair in _MEEKO_PADDING_MISMATCH_RE.finditer(exc_text):
        # Prefer rebuilt residues across all pairs. Break ties with the second key.
        for key in dict.fromkeys(reversed(pair.groups())):
            if key in skipped:
                continue
            if key in rebuilt:
                return key
            if fallback is None:
                fallback = key
    return fallback


def _convert_receptor_with_meeko(
    pdb_text: str,
    warnings: list[str],
    *,
    rebuilt_residue_keys: set[str] | None = None,
) -> tuple[str, list[str]]:
    """Convert protonated receptor PDB string to PDBQT using Meeko 0.9.0 Polymer API."""
    from meeko import PDBQTWriterLegacy, Polymer

    skipped_bad_residues: list[str] = []
    current_pdb_text = pdb_text
    try:
        polymer = Polymer.from_pdb_string(
            current_pdb_text,
            default_altloc="A",
            allow_bad_res=False,
        )
    except Exception as first_exc:
        logger.warning(
            "Strict Meeko receptor preparation failed (%s); retrying with allow_bad_res=True",
            first_exc,
        )
        warnings.append(
            f"Meeko strict receptor prep failed ({first_exc}); retried with allow_bad_res=True"
        )
        polymer = None
        last_exc: Exception = first_exc
        for _ in range(_MAX_SKIPPED_BAD_RESIDUES + 1):
            try:
                polymer = Polymer.from_pdb_string(
                    current_pdb_text,
                    default_altloc="A",
                    allow_bad_res=True,
                    forgive_extra_bonds=True,
                )
                break
            except Exception as retry_exc:
                last_exc = retry_exc
                bad_key = _extract_bad_residue_key(
                    str(retry_exc),
                    set(skipped_bad_residues),
                    rebuilt_residue_keys or set(),
                )
                if (
                    bad_key is None
                    or len(skipped_bad_residues) >= _MAX_SKIPPED_BAD_RESIDUES
                ):
                    raise ReceptorPrepError(
                        f"Meeko receptor preparation failed: {retry_exc}",
                        error_code="meeko_receptor_failed",
                    ) from retry_exc
                next_pdb_text = _strip_pdb_residue_keys(current_pdb_text, {bad_key})
                if next_pdb_text == current_pdb_text:
                    raise ReceptorPrepError(
                        f"Meeko receptor preparation failed: {retry_exc}",
                        error_code="meeko_receptor_failed",
                    ) from retry_exc
                skipped_bad_residues.append(bad_key)
                current_pdb_text = next_pdb_text
                logger.warning(
                    "Meeko failed to build residue %s (%s); stripped residue from PDB and retrying (%d/%d)",
                    bad_key,
                    retry_exc,
                    len(skipped_bad_residues),
                    _MAX_SKIPPED_BAD_RESIDUES,
                )
        if polymer is None:
            raise ReceptorPrepError(
                f"Meeko receptor preparation failed: {last_exc}",
                error_code="meeko_receptor_failed",
            ) from last_exc

    pdbqt_result = PDBQTWriterLegacy.write_string_from_polymer(polymer)
    if isinstance(pdbqt_result, tuple):
        pdbqt_text = pdbqt_result[0]
    else:
        pdbqt_text = str(pdbqt_result)

    if not pdbqt_text or "ATOM" not in pdbqt_text:
        raise ReceptorPrepError(
            "Meeko produced an empty receptor PDBQT",
            error_code="empty_receptor_pdbqt",
        )
    return pdbqt_text, skipped_bad_residues


def _receptor_cache_key(raw: RawStructure, options: ReceptorPrepOptions) -> str:
    import meeko
    import pdbfixer

    payload = {
        "schema": RECEPTOR_CACHE_SCHEMA_VERSION,
        "pdb_id": raw.pdb_id,
        "raw_sha256": raw.content_sha256,
        "options": options.model_dump(mode="json"),
        "gemmi": gemmi.__version__,
        "meeko": str(getattr(meeko, "__version__", "unknown")),
        "pdbfixer": str(getattr(pdbfixer, "__version__", "unknown")),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def _prepare_receptor_sync(
    raw: RawStructure,
    options: ReceptorPrepOptions,
    cache_entry_dir: Path,
    receptor_hash: str,
) -> PreparedReceptor:
    try:
        st = gemmi.read_structure(str(raw.path))
    except Exception as exc:
        raise ReceptorPrepError(
            f"Failed to parse structure {raw.pdb_id} ({raw.fmt}) with gemmi: {exc}",
            error_code="structure_parse_failed",
        ) from exc

    (
        clean_st,
        cocrystal_ligands,
        residue_coords,
        protein_coords,
        prep_report,
        warnings,
    ) = _extract_structure_inventory(st, options)
    original_names = [chain.name for chain in clean_st[0]]
    orig_to_short: dict[str, str] = {}
    if any(len(name) > 1 for name in original_names):
        clean_st.shorten_chain_names()
        orig_to_short = dict(
            zip(original_names, (chain.name for chain in clean_st[0]), strict=True)
        )
        prep_report["chain_mapping"] = orig_to_short
    short_to_orig = {v: k for k, v in orig_to_short.items()}
    clean_pdb_text = clean_st.make_pdb_string()

    attempt_warnings: list[str] = []
    fixer_info: dict[str, Any] = {"pdbfixer_used": False}
    fixed_pdb_text = clean_pdb_text
    if options.run_pdbfixer:
        try:
            fixed_pdb_text, fixer_info = _run_pdbfixer_on_pdb_string(
                clean_pdb_text, options, attempt_warnings
            )
        except Exception as exc:
            raise ReceptorPrepError(
                f"PDBFixer failed on {raw.pdb_id}: {exc}",
                error_code="pdbfixer_failed",
            ) from exc

    rebuilt_keys = set(fixer_info.get("rebuilt_missing_atom_residues", []))
    try:
        if rebuilt_keys:
            receptor_pdbqt_text, skipped_bad_residues = _convert_receptor_with_meeko(
                fixed_pdb_text, attempt_warnings, rebuilt_residue_keys=rebuilt_keys
            )
        else:
            receptor_pdbqt_text, skipped_bad_residues = _convert_receptor_with_meeko(
                fixed_pdb_text, attempt_warnings
            )
    except ReceptorPrepError as exc:
        if (
            not options.run_pdbfixer
            or fixer_info.get("added_missing_heavy_atoms", 0) <= 0
            or exc.error_code != "meeko_receptor_failed"
        ):
            raise
        attempt_warnings = []
        try:
            fixed_pdb_text, fixer_info = _run_pdbfixer_on_pdb_string(
                clean_pdb_text, options, attempt_warnings, add_missing_atoms=False
            )
            receptor_pdbqt_text, skipped_bad_residues = _convert_receptor_with_meeko(
                fixed_pdb_text, attempt_warnings
            )
        except Exception as retry_exc:
            raise ReceptorPrepError(
                f"Meeko failed after PDBFixer rebuild ({exc}) and hydrogens-only fallback ({retry_exc})",
                error_code="meeko_receptor_failed",
            ) from retry_exc
        warnings.append(
            "PDBFixer addMissingAtoms likely caused geometry clashes in Meeko. "
            "Receptor preparation succeeded with the hydrogens-only fallback."
        )

    warnings.extend(attempt_warnings)
    if short_to_orig:
        for field_name in (
            "preserved_nonstandard",
            "replaced_nonstandard",
            "rebuilt_missing_atom_residues",
        ):
            if field_name in fixer_info:
                fixer_info[field_name] = [
                    _remap_chain(key, short_to_orig) for key in fixer_info[field_name]
                ]
    prep_report.update(fixer_info)
    if skipped_bad_residues:
        fixed_pdb_text = _strip_pdb_residue_keys(
            fixed_pdb_text, set(skipped_bad_residues)
        )
        skipped_bad_residues = [
            _remap_chain(key, short_to_orig) for key in skipped_bad_residues
        ]
        prep_report["skipped_bad_residues"] = skipped_bad_residues
        warnings.append(
            f"Skipped {len(skipped_bad_residues)} malformed residue(s) during Meeko receptor prep: {skipped_bad_residues}"
        )

    # Reconcile kept_cofactors against residues actually retained in final receptor PDBQT
    # (Meeko allow_bad_res=True fallback may drop untemplated cofactors like HEM/FAD/NAD).
    if prep_report.get("kept_cofactors"):
        present_res_keys: set[tuple[str, str, str]] = set()
        for line in receptor_pdbqt_text.splitlines():
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 26:
                rname_p = line[17:20].strip().upper()
                chain_p = line[20:22].strip()
                seq_p = line[22:26].strip()
                present_res_keys.add((chain_p, rname_p, seq_p))
        retained_cof: list[str] = []
        dropped_cof: list[str] = []
        for entry in prep_report["kept_cofactors"]:
            parts = _remap_chain(entry, orig_to_short).split(":")
            if (
                len(parts) == 3
                and (parts[0], parts[1].upper(), parts[2]) in present_res_keys
            ):
                retained_cof.append(entry)
            else:
                dropped_cof.append(entry)
        prep_report["kept_cofactors"] = retained_cof
        if dropped_cof:
            fixed_pdb_text = _strip_pdb_residue_keys(
                fixed_pdb_text,
                set(),
                cofactors={_remap_chain(key, orig_to_short) for key in dropped_cof},
            )
            prep_report["dropped_cofactors"] = dropped_cof
            warnings.append(
                f"Cofactor(s) {dropped_cof} lacked Meeko templates and were omitted from receptor PDBQT"
            )

    residue_coords, protein_coords = _final_coordinates(fixed_pdb_text, short_to_orig)

    # Atomically publish receptor cache artifacts with integrity hashes
    cache_entry_dir.mkdir(parents=True, exist_ok=True)
    pdbqt_path = cache_entry_dir / "receptor.pdbqt"
    clean_pdb_path = cache_entry_dir / "clean_receptor.pdb"
    meta_path = cache_entry_dir / "meta.json"

    pdbqt_sha = hashlib.sha256(receptor_pdbqt_text.encode("utf-8")).hexdigest()
    clean_pdb_sha = hashlib.sha256(fixed_pdb_text.encode("utf-8")).hexdigest()

    _atomic_write_text(pdbqt_path, receptor_pdbqt_text)
    _atomic_write_text(clean_pdb_path, fixed_pdb_text)
    meta_payload = {
        "schema_version": RECEPTOR_CACHE_SCHEMA_VERSION,
        "pdb_id": raw.pdb_id,
        "receptor_hash": receptor_hash,
        "pdbqt_sha256": pdbqt_sha,
        "clean_pdb_sha256": clean_pdb_sha,
        "cocrystal_ligands": [
            {
                "resname": c.resname,
                "chain": c.chain,
                "seq_id": c.seq_id,
                "heavy_atom_count": c.heavy_atom_count,
                "coords": c.coords,
            }
            for c in cocrystal_ligands
        ],
        "residue_coords": residue_coords,
        "protein_coords": protein_coords,
        "prep_report": prep_report,
        "warnings": warnings,
    }
    _atomic_write_text(meta_path, json.dumps(meta_payload, separators=(",", ":")))

    return PreparedReceptor(
        pdb_id=raw.pdb_id,
        receptor_hash=receptor_hash,
        receptor_pdbqt_path=pdbqt_path,
        clean_pdb_path=clean_pdb_path,
        cocrystal_ligands=cocrystal_ligands,
        residue_coords=residue_coords,
        protein_coords=protein_coords,
        prep_report=prep_report,
        cache_hit=False,
        warnings=warnings,
    )


def _load_cached_receptor(
    cache_entry_dir: Path,
    *,
    expected_pdb_id: str,
    expected_hash: str,
) -> PreparedReceptor | None:
    pdbqt_path = cache_entry_dir / "receptor.pdbqt"
    clean_pdb_path = cache_entry_dir / "clean_receptor.pdb"
    meta_path = cache_entry_dir / "meta.json"
    if not (pdbqt_path.is_file() and clean_pdb_path.is_file() and meta_path.is_file()):
        return None
    try:
        if (
            pdbqt_path.stat().st_size == 0
            or clean_pdb_path.stat().st_size == 0
            or meta_path.stat().st_size == 0
        ):
            raise ValueError("One or more cached receptor files are empty")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("schema_version") != RECEPTOR_CACHE_SCHEMA_VERSION:
            raise ValueError("Schema version mismatch")
        if (
            meta.get("pdb_id") != expected_pdb_id
            or meta.get("receptor_hash") != expected_hash
        ):
            raise ValueError("pdb_id or receptor_hash mismatch in cache metadata")

        pdbqt_bytes = pdbqt_path.read_bytes()
        clean_pdb_bytes = clean_pdb_path.read_bytes()
        if hashlib.sha256(pdbqt_bytes).hexdigest() != meta.get("pdbqt_sha256"):
            raise ValueError("receptor.pdbqt SHA-256 mismatch")
        if hashlib.sha256(clean_pdb_bytes).hexdigest() != meta.get("clean_pdb_sha256"):
            raise ValueError("clean_receptor.pdb SHA-256 mismatch")
        if b"ATOM" not in pdbqt_bytes:
            raise ValueError("Cached receptor.pdbqt contains no ATOM records")

        ligs = [
            CocrystalLigandInfo(
                resname=c["resname"],
                chain=c["chain"],
                seq_id=c["seq_id"],
                heavy_atom_count=int(c["heavy_atom_count"]),
                coords=[tuple(pt) for pt in c["coords"]],
            )
            for c in meta["cocrystal_ligands"]
        ]
        res_coords = {
            k: [tuple(pt) for pt in v] for k, v in meta["residue_coords"].items()
        }
        prot_coords = [tuple(pt) for pt in meta["protein_coords"]]
        if not prot_coords:
            raise ValueError("Cached receptor has empty protein_coords")
        return PreparedReceptor(
            pdb_id=meta["pdb_id"],
            receptor_hash=meta["receptor_hash"],
            receptor_pdbqt_path=pdbqt_path,
            clean_pdb_path=clean_pdb_path,
            cocrystal_ligands=ligs,
            residue_coords=res_coords,
            protein_coords=prot_coords,
            prep_report=meta["prep_report"],
            cache_hit=True,
            warnings=list(meta.get("warnings") or []),
        )
    except Exception as exc:
        logger.warning("Ignoring corrupt receptor cache %s: %s", cache_entry_dir, exc)
        return None


class ReceptorCacheManager(SingleFlight[PreparedReceptor]):
    """True single-flight per-key receptor preparation cache."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._base_dir = settings.cache_dir / "prepared_receptors"
        super().__init__(min(2, settings.prep_workers))
        self._writers: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def prepare(
        self, raw: RawStructure, options: ReceptorPrepOptions
    ) -> PreparedReceptor:
        rhash = _receptor_cache_key(raw, options)
        entry_dir = self._base_dir / f"{raw.pdb_id}_{rhash}"

        async def fill() -> PreparedReceptor:
            # A cancelled writer can still be publishing files in its worker thread.
            lock = self._writers.setdefault(rhash, asyncio.Lock())
            async with lock:
                cached = await asyncio.to_thread(
                    _load_cached_receptor,
                    entry_dir,
                    expected_pdb_id=raw.pdb_id,
                    expected_hash=rhash,
                )
                if cached is not None:
                    return cached
                async with self._slots:
                    worker = asyncio.create_task(
                        asyncio.to_thread(
                            _prepare_receptor_sync, raw, options, entry_dir, rhash
                        )
                    )
                    try:
                        return await asyncio.shield(worker)
                    except asyncio.CancelledError:
                        # Keep the semaphore and key until the non-interruptible thread exits.
                        await asyncio.gather(worker, return_exceptions=True)
                        raise

        return await self._share(rhash, fill)
