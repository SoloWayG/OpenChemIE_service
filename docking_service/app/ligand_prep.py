from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, SaltRemover
from rdkit.Chem.MolStandardize import rdMolStandardize

from .errors import LigandPrepError
from .pdbqt_parser import validate_input_ligand_pdbqt

logger = logging.getLogger(__name__)

# Standard organic elements supported reliably by Vina / Uni-Dock / Meeko
ALLOWED_LIGAND_ATOMIC_NUMS: frozenset[int] = frozenset(
    {
        1,  # H
        6,  # C
        7,  # N
        8,  # O
        9,  # F
        14,  # Si
        15,  # P
        16,  # S
        17,  # Cl
        35,  # Br
        53,  # I
    }
)

LIGAND_CACHE_SCHEMA_VERSION = "v4"
_EXTRA_ORGANIC_SALTS_SMARTS = "\n".join(
    (
        "O=C([O-,OH])CC(O)(C(=O)[O-,OH])CC(=O)[O-,OH]\tcitrate",
        "Cc1ccc(S(=O)(=O)[O-,OH])cc1\ttosylate",
        "O=S(=O)([O-,OH])c1ccccc1\tbesylate",
        "CS(=O)(=O)[O-,OH]\tmesylate",
        "O=C([O-,OH])C(O)C(O)C(=O)[O-,OH]\ttartrate",
        "O=C([O-,OH])C=CC(=O)[O-,OH]\tmaleate_fumarate",
        "O=C([O-,OH])CCC(=O)[O-,OH]\tsuccinate",
        "O=C([O-,OH])C(=O)[O-,OH]\toxalate",
        "FC(F)(F)C(=O)[O-,OH]\ttrifluoroacetate",
    )
)
_cache_locks: WeakValueDictionary[str, Lock] = WeakValueDictionary()
_locks_guard = Lock()


@functools.lru_cache(maxsize=1)
def _get_metal_disconnector() -> rdMolStandardize.MetalDisconnector:
    """Disconnect only alkali/alkaline-earth salt bonds, preserving transition-metal drugs."""
    disconnector = rdMolStandardize.MetalDisconnector()
    disconnector.SetMetalNof(Chem.MolFromSmarts("[Li,Na,K,Rb,Cs,Mg,Ca,Ba]~[N,O,F]"))
    disconnector.SetMetalNon(
        Chem.MolFromSmarts("[Li,Na,K,Rb,Cs,Mg,Ca,Ba]~[#7,#8,#16,F,Cl,Br,I]")
    )
    return disconnector


@functools.lru_cache(maxsize=1)
def _get_salt_remover() -> SaltRemover.SaltRemover:
    """Return RDKit default SaltRemover extended with pharmaceutical organic counterions."""
    remover = SaltRemover.SaltRemover()
    extra = SaltRemover.SaltRemover(defnData=_EXTRA_ORGANIC_SALTS_SMARTS)
    remover.salts.extend(extra.salts)
    return remover


@dataclass(frozen=True)
class PreparedLigand:
    smiles: str
    canonical_smiles: str
    pdbqt_text: str
    atom_count: int
    torsion_count: int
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


def _meeko_version() -> str:
    import meeko

    return str(getattr(meeko, "__version__", "unknown"))


def _build_ligand_cache_key(canonical_smiles: str, seed: int) -> str:
    payload = {
        "schema": LIGAND_CACHE_SCHEMA_VERSION,
        "canonical_smiles": canonical_smiles,
        "seed": seed,
        "embed": "ETKDGv3+MMFF94",
        "rdkit": rdkit.__version__,
        "meeko": _meeko_version(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def prepare_ligand_sync(
    smiles: str,
    *,
    seed: int = 42,
    ph: float = 7.4,
    cache_dir: Path | None = None,
) -> PreparedLigand:
    """Standardize SMILES, generate reproducible 3D conformer, and convert via Meeko to PDBQT."""
    raw_smiles = smiles.strip()
    if not raw_smiles:
        raise LigandPrepError("SMILES string is empty", error_code="empty_smiles")

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise LigandPrepError(
            f"Invalid SMILES string: {raw_smiles!r}",
            error_code="invalid_smiles",
        )

    if any(
        group.GetGroupType()
        in {Chem.StereoGroupType.STEREO_AND, Chem.StereoGroupType.STEREO_OR}
        for group in mol.GetStereoGroups()
    ):
        raise LigandPrepError(
            "Ambiguous enhanced stereochemistry (CXSMILES AND/OR stereo groups) is not supported; supply explicit stereoisomers",
            error_code="ambiguous_enhanced_stereo",
        )

    input_warnings: list[str] = []
    if abs(ph - 7.4) > 1e-6:
        input_warnings.append(
            f"Ligand preparation preserves input SMILES protonation state; requested ph={ph:.2f} "
            "is not applied to ligand titration (use receptor_prep.ph for receptor hydrogens)"
        )

    # Disconnect covalent alkali/alkaline-earth metal salts (e.g. R-COO-Na) without
    # stripping transition/heavy metals from organometallic drugs like carboplatin/oxaliplatin.
    mol = _get_metal_disconnector().Disconnect(mol)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = _get_salt_remover().StripMol(mol, dontRemoveEverything=True)
        if len(Chem.GetMolFrags(mol)) > 1:
            chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
            mol = chooser.choose(mol)
        input_warnings.append(
            f"Input SMILES contained {len(frags)} disconnected fragments; stripped counterions and retained primary organic fragment"
        )

    heavy_atoms = mol.GetNumHeavyAtoms()
    if heavy_atoms == 0:
        raise LigandPrepError(
            "Ligand contains zero heavy atoms", error_code="empty_ligand"
        )

    unsupported = sorted(
        {
            atom.GetSymbol()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() not in ALLOWED_LIGAND_ATOMIC_NUMS
        }
    )
    if unsupported:
        raise LigandPrepError(
            f"Ligand contains element(s) unsupported for Vina/Uni-Dock parameterization: {', '.join(unsupported)}",
            error_code="unsupported_ligand_element",
            details={"unsupported_elements": unsupported},
        )

    canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

    if cache_dir is None:
        return _prepare_canonical(
            raw_smiles, canonical_smiles, seed, input_warnings, None
        )
    key = _build_ligand_cache_key(canonical_smiles, seed)
    with _locks_guard:
        lock = _cache_locks.setdefault(key, Lock())
    with lock:
        return _prepare_canonical(
            raw_smiles,
            canonical_smiles,
            seed,
            input_warnings,
            cache_dir / "prepared_ligands" / f"{key}.json",
        )


def _prepare_canonical(
    raw_smiles: str,
    canonical_smiles: str,
    seed: int,
    input_warnings: list[str],
    cache_file: Path | None,
) -> PreparedLigand:
    # Check disk cache (includes isomeric canonical SMILES, seed, RDKit & Meeko versions)
    if cache_file is not None and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("canonical_smiles") != canonical_smiles:
                raise ValueError("canonical_smiles mismatch in ligand cache")
            pdbqt_text = cached["pdbqt_text"]
            atom_count, torsion_count = validate_input_ligand_pdbqt(pdbqt_text)
            prep_warnings_cached = list(cached.get("warnings") or [])
            merged_warnings = list(
                dict.fromkeys([*input_warnings, *prep_warnings_cached])
            )
            return PreparedLigand(
                smiles=raw_smiles,
                canonical_smiles=canonical_smiles,
                pdbqt_text=pdbqt_text,
                atom_count=atom_count,
                torsion_count=torsion_count,
                cache_hit=True,
                warnings=merged_warnings,
            )
        except Exception as exc:
            logger.warning("Ignoring corrupt ligand cache %s: %s", cache_file, exc)

    prep_warnings: list[str] = []
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise LigandPrepError("Invalid canonical SMILES", error_code="invalid_smiles")
    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    embed_rc = AllChem.EmbedMolecule(mol_h, params)
    if embed_rc != 0:
        # Fallback with random coords for challenging macrocycles / strained cages
        params_rand = AllChem.ETKDGv3()
        params_rand.randomSeed = seed
        params_rand.useRandomCoords = True
        params_rand.numThreads = 1
        embed_rc = AllChem.EmbedMolecule(mol_h, params_rand)
        if embed_rc != 0:
            raise LigandPrepError(
                f"RDKit ETKDGv3 failed to generate 3D conformer for {canonical_smiles!r}",
                error_code="conformer_embedding_failed",
            )
        prep_warnings.append("3D conformer required ETKDGv3 random-coordinate fallback")

    # Energy minimization: MMFF94 preferred, UFF fallback with convergence tracking
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        mmff_rc = AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        if mmff_rc == 1:
            prep_warnings.append(
                "MMFF94 optimization did not fully converge within 500 iterations"
            )
        elif mmff_rc == -1:
            prep_warnings.append("MMFF94 setup failed; falling back to UFF")
            uff_rc = AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
            if uff_rc != 0:
                prep_warnings.append(f"UFF optimization returned status {uff_rc}")
    else:
        prep_warnings.append("MMFF94 parameters unavailable; used UFF minimization")
        uff_rc = AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
        if uff_rc != 0:
            prep_warnings.append(f"UFF optimization returned status {uff_rc}")

    # Convert directly RDKit Mol -> Meeko -> PDBQT (never round-tripping through PDB)
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol_h)
        if not mol_setups:
            raise LigandPrepError(
                "Meeko produced zero ligand setups", error_code="meeko_ligand_failed"
            )
        pdbqt_text, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
        if not is_ok:
            raise LigandPrepError(
                f"Meeko PDBQT writer failed: {err_msg}",
                error_code="meeko_ligand_failed",
            )
    except LigandPrepError:
        raise
    except Exception as exc:
        raise LigandPrepError(
            f"Meeko ligand preparation failed: {exc}",
            error_code="meeko_ligand_failed",
        ) from exc

    try:
        atom_count, torsion_count = validate_input_ligand_pdbqt(pdbqt_text)
    except ValueError as exc:
        raise LigandPrepError(
            f"Prepared ligand PDBQT failed validation: {exc}",
            error_code="invalid_prepared_ligand",
        ) from exc

    if cache_file is not None:
        try:
            _atomic_write_text(
                cache_file,
                json.dumps(
                    {
                        "canonical_smiles": canonical_smiles,
                        "pdbqt_text": pdbqt_text,
                        "warnings": prep_warnings,
                    },
                    ensure_ascii=False,
                ),
            )
        except Exception as exc:
            logger.warning("Failed to write ligand cache %s: %s", cache_file, exc)

    return PreparedLigand(
        smiles=raw_smiles,
        canonical_smiles=canonical_smiles,
        pdbqt_text=pdbqt_text,
        atom_count=atom_count,
        torsion_count=torsion_count,
        cache_hit=False,
        warnings=list(dict.fromkeys([*input_warnings, *prep_warnings])),
    )
