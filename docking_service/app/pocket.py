from __future__ import annotations

import logging
import math
import re
import shutil
import tempfile
from pathlib import Path

from .config import Settings
from .engines.base import run_subprocess_with_cleanup
from .errors import EngineTimeoutError, InputValidationError, PocketDetectionError
from .receptor_prep import CocrystalLigandInfo, PreparedReceptor
from .schemas import PocketInfo, PocketSpec

logger = logging.getLogger(__name__)

_POCKET_HEADER_RE = re.compile(r"^\s*Pocket\s+(\d+)\s*:")
_SCORE_RE = re.compile(r"^\s*Score\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_DRUGGABILITY_RE = re.compile(
    r"^\s*Druggability\s+Score\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


def rounded_box(values: tuple[float, float, float]) -> tuple[float, float, float]:
    return round(values[0], 3), round(values[1], 3), round(values[2], 3)


def compute_grid_points(size: tuple[float, float, float], spacing: float) -> int:
    """Compute grid point count for Vina/Uni-Dock affinity map buffer checking."""
    nx = math.ceil(size[0] / spacing) + 1
    ny = math.ceil(size[1] / spacing) + 1
    nz = math.ceil(size[2] / spacing) + 1
    return int(nx * ny * nz)


def _coords_to_box(
    coords: list[tuple[float, float, float]],
    *,
    padding: float,
    min_size: float = 20.0,
    max_size: float = 30.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], list[str]]:
    if not coords:
        raise PocketDetectionError(
            "Cannot compute docking box from empty coordinate set"
        )

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    center = (
        round((min_x + max_x) / 2.0, 3),
        round((min_y + max_y) / 2.0, 3),
        round((min_z + max_z) / 2.0, 3),
    )

    warnings: list[str] = []
    raw_sizes = [
        (max_x - min_x) + 2.0 * padding,
        (max_y - min_y) + 2.0 * padding,
        (max_z - min_z) + 2.0 * padding,
    ]
    clamped: list[float] = []
    for axis, s in zip(("x", "y", "z"), raw_sizes, strict=True):
        val = max(min_size, s)
        if val > max_size:
            warnings.append(
                f"Auto-computed box size_{axis}={val:.1f} A exceeded cap {max_size:.1f} A; clamped to {max_size:.1f} A"
            )
            val = max_size
        clamped.append(round(val, 3))

    return center, (clamped[0], clamped[1], clamped[2]), warnings


def _select_cocrystal_ligand(
    ligands: list[CocrystalLigandInfo],
    *,
    ligand_resname: str | None,
    ligand_chain: str | None,
) -> CocrystalLigandInfo | None:
    candidates = ligands
    if ligand_resname is not None:
        candidates = [c for c in candidates if c.resname == ligand_resname]
    if ligand_chain is not None:
        candidates = [c for c in candidates if c.chain == ligand_chain]
    if not candidates:
        return None
    # Already sorted by (-heavy_atom_count, chain, resname, seq_id)
    return candidates[0]


def parse_fpocket_info(info_text: str) -> list[tuple[int, float, float]]:
    """Parse fpocket 4.2.4 `*_info.txt` returning list of (pocket_id, druggability_score, score)."""
    if "No pockets found" in info_text:
        return []

    pockets: list[tuple[int, float, float]] = []
    current_id: int | None = None
    current_score = 0.0
    current_drug = 0.0

    for line in info_text.splitlines():
        m_hdr = _POCKET_HEADER_RE.match(line)
        if m_hdr:
            if current_id is not None:
                pockets.append((current_id, current_drug, current_score))
            current_id = int(m_hdr.group(1))
            current_score = 0.0
            current_drug = 0.0
            continue
        if current_id is None:
            continue
        m_drug = _DRUGGABILITY_RE.match(line)
        if m_drug:
            val = float(m_drug.group(1))
            if math.isfinite(val):
                current_drug = val
            continue
        m_score = _SCORE_RE.match(line)
        if m_score:
            val = float(m_score.group(1))
            if math.isfinite(val):
                current_score = val

    if current_id is not None:
        pockets.append((current_id, current_drug, current_score))

    pockets.sort(key=lambda item: (-item[1], -item[2], item[0]))
    return pockets


def _parse_pdb_coords(pdb_path: Path) -> list[tuple[float, float, float]]:
    coords: list[tuple[float, float, float]] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                coords.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
            except ValueError:
                continue
    return coords


def _parse_pdb_mean_bfactor(pdb_path: Path) -> float | None:
    vals: list[float] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 66:
            try:
                bf = float(line[60:66])
            except ValueError:
                continue
            if math.isfinite(bf):
                vals.append(bf)
    return (sum(vals) / len(vals)) if vals else None


def _filter_alphafold_plddt_pdb(
    pdb_text: str,
    *,
    min_plddt: float = 50.0,
    min_confident_heavy_atoms: int = 50,
) -> tuple[str, bool]:
    """Filter out low-confidence AlphaFold atoms (B-factor/pLDDT < 50) when enough confident atoms remain."""
    confident_heavy = 0
    filtered_lines: list[str] = []
    dropped = 0
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 66:
            try:
                plddt = float(line[60:66])
            except ValueError:
                filtered_lines.append(line)
                continue
            if math.isfinite(plddt) and plddt < min_plddt:
                dropped += 1
                continue
            elem = line[76:78].strip().upper() if len(line) >= 78 else ""
            if elem not in ("H", "D"):
                confident_heavy += 1
        filtered_lines.append(line)

    if dropped > 0 and confident_heavy >= min_confident_heavy_atoms:
        return "\n".join(filtered_lines) + "\n", True
    return pdb_text, False


async def _detect_pocket_fpocket(
    receptor: PreparedReceptor,
    settings: Settings,
    *,
    padding: float,
    timeout_seconds: float,
) -> PocketInfo | None:
    if shutil.which(settings.fpocket_bin) is None:
        logger.warning("fpocket binary '%s' not found on PATH", settings.fpocket_bin)
        return None

    is_alphafold = isinstance(
        getattr(receptor, "pdb_id", None), str
    ) and receptor.pdb_id.startswith("AF-")

    with tempfile.TemporaryDirectory(
        prefix="fpocket_", dir=str(settings.work_root)
    ) as tmp_dir:
        tmp_path = Path(tmp_dir)
        # Short relative filename avoids fpocket's char out_path[350] buffer / system() quoting bugs
        local_pdb = tmp_path / "rec.pdb"
        if is_alphafold:
            raw_pdb = receptor.clean_pdb_path.read_text(
                encoding="utf-8", errors="replace"
            )
            filtered_pdb, _ = _filter_alphafold_plddt_pdb(raw_pdb)
            local_pdb.write_text(filtered_pdb, encoding="utf-8")
        else:
            shutil.copy2(receptor.clean_pdb_path, local_pdb)

        res = await run_subprocess_with_cleanup(
            [settings.fpocket_bin, "-f", "rec.pdb"],
            cwd=tmp_path,
            timeout_seconds=min(30.0, timeout_seconds),
        )
        if res.returncode != 0:
            logger.warning(
                "fpocket failed (rc=%s): %s", res.returncode, res.stderr[:400]
            )
            return None

        out_dir = tmp_path / "rec_out"
        info_file = out_dir / "rec_info.txt"
        if not info_file.is_file():
            return None

        ranked = parse_fpocket_info(
            info_file.read_text(encoding="utf-8", errors="replace")
        )
        if not ranked:
            return None

        selected_id, drug_score, score = ranked[0]
        pocket_pdb = out_dir / "pockets" / f"pocket{selected_id}_atm.pdb"
        if not pocket_pdb.is_file():
            return None

        coords = _parse_pdb_coords(pocket_pdb)
        if not coords:
            return None

        center, size, warnings = _coords_to_box(
            coords,
            padding=min(padding, 6.0),
            min_size=min(20.0, settings.max_box_size_angstrom),
            max_size=min(30.0, settings.max_box_size_angstrom),
        )
        if score < 0.0:
            warnings.append(
                f"Selected fpocket cavity {selected_id} has negative score ({score:.3f}); verify pocket quality"
            )
        if is_alphafold:
            mean_plddt = _parse_pdb_mean_bfactor(pocket_pdb)
            if mean_plddt is not None and mean_plddt < 70.0:
                warnings.append(
                    f"Selected AlphaFold fpocket cavity {selected_id} has low mean pLDDT ({mean_plddt:.1f} < 70.0); binding site confidence is low"
                )
        grid_pts = compute_grid_points(size, settings.default_spacing)
        return PocketInfo(
            source="fpocket",
            center=center,
            size=size,
            grid_points=grid_pts,
            pocket_id=selected_id,
            pocket_score=score,
            druggability_score=drug_score,
            warnings=warnings,
        )


async def resolve_pocket(
    receptor: PreparedReceptor,
    spec: PocketSpec,
    settings: Settings,
    *,
    timeout_seconds: float,
) -> PocketInfo:
    """Resolve docking pocket via explicit box, residues, co-crystal ligand, fpocket, or blind."""
    effective_mode = spec.mode
    if effective_mode == "auto":
        if spec.center is not None and spec.size is not None:
            effective_mode = "explicit_box"
        elif spec.pocket_residues:
            effective_mode = "residues"
        elif spec.ligand_resname:
            effective_mode = "cocrystal_ligand"

    # 1. Explicit box
    if effective_mode == "explicit_box":
        assert spec.center is not None and spec.size is not None
        warnings: list[str] = []
        for axis, dim in zip(("x", "y", "z"), spec.size, strict=True):
            if (
                dim < settings.min_box_size_angstrom
                or dim > settings.max_box_size_angstrom
            ):
                raise InputValidationError(
                    f"Explicit box size_{axis}={dim} A outside allowed range "
                    f"[{settings.min_box_size_angstrom}, {settings.max_box_size_angstrom}] A",
                    error_code="invalid_box_size",
                )
            if dim > 35.0:
                warnings.append(
                    f"Large explicit box size_{axis}={dim:.1f} A may reduce sampling efficiency"
                )
        center = rounded_box(spec.center)
        size = rounded_box(spec.size)
        grid_pts = compute_grid_points(size, settings.default_spacing)
        return PocketInfo(
            source="explicit_box",
            center=center,
            size=size,
            grid_points=grid_pts,
            warnings=warnings,
        )

    # 2. Pocket defined by residue list
    if effective_mode == "residues":
        assert spec.pocket_residues
        coords: list[tuple[float, float, float]] = []
        missing: list[str] = []
        for rspec in spec.pocket_residues:
            pts = receptor.residue_coords.get(rspec)
            if pts:
                coords.extend(pts)
            else:
                missing.append(rspec)
        if not coords:
            raise PocketDetectionError(
                f"None of the requested pocket_residues were found in receptor {receptor.pdb_id}: {missing}",
                error_code="pocket_residues_not_found",
            )
        center, size, warnings = _coords_to_box(
            coords,
            padding=spec.padding,
            min_size=min(20.0, settings.max_box_size_angstrom),
            max_size=min(30.0, settings.max_box_size_angstrom),
        )
        if missing:
            warnings.append(
                f"Some requested pocket_residues were missing from structure: {missing}"
            )
        grid_pts = compute_grid_points(size, settings.default_spacing)
        return PocketInfo(
            source="residues",
            center=center,
            size=size,
            grid_points=grid_pts,
            warnings=warnings,
        )

    # 3. Co-crystallized ligand (explicit mode or auto tier 1)
    if effective_mode in ("cocrystal_ligand", "auto"):
        lig = _select_cocrystal_ligand(
            receptor.cocrystal_ligands,
            ligand_resname=spec.ligand_resname,
            ligand_chain=spec.ligand_chain,
        )
        if lig is not None:
            center, size, warnings = _coords_to_box(
                lig.coords,
                padding=spec.padding,
                min_size=min(20.0, settings.max_box_size_angstrom),
                max_size=min(30.0, settings.max_box_size_angstrom),
            )
            grid_pts = compute_grid_points(size, settings.default_spacing)
            return PocketInfo(
                source="cocrystal_ligand",
                center=center,
                size=size,
                grid_points=grid_pts,
                ligand_resname=lig.resname,
                ligand_chain=lig.chain,
                warnings=warnings,
            )
        if effective_mode == "cocrystal_ligand":
            raise PocketDetectionError(
                f"No matching co-crystallized ligand found in {receptor.pdb_id} "
                f"(ligand_resname={spec.ligand_resname}, ligand_chain={spec.ligand_chain})",
                error_code="cocrystal_ligand_not_found",
            )

    # 4. fpocket geometric cavity detection (explicit mode or auto tier 2 for apo structures)
    extra_warnings: list[str] = []
    if effective_mode in ("fpocket", "auto"):
        settings.work_root.mkdir(parents=True, exist_ok=True)
        try:
            fpocket_info = await _detect_pocket_fpocket(
                receptor,
                settings,
                padding=min(spec.padding, 4.0),
                timeout_seconds=timeout_seconds,
            )
        except EngineTimeoutError as exc:
            if effective_mode == "auto" and spec.allow_blind_fallback:
                logger.warning(
                    "fpocket timed out for %s (%s); falling back to blind docking",
                    receptor.pdb_id,
                    exc,
                )
                extra_warnings.append(
                    f"fpocket timed out ({exc}); falling back to blind docking."
                )
                fpocket_info = None
            else:
                raise
        if fpocket_info is not None:
            return fpocket_info
        if effective_mode == "fpocket":
            raise PocketDetectionError(
                f"fpocket did not detect any usable binding pocket for {receptor.pdb_id}",
                error_code="fpocket_no_pockets",
            )

    # 5. Blind docking fallback (explicit or auto tier 3 when allowed)
    if effective_mode == "blind" or (
        effective_mode == "auto" and spec.allow_blind_fallback
    ):
        center, size, warnings = _coords_to_box(
            receptor.protein_coords,
            padding=4.0,
            min_size=min(20.0, settings.max_box_size_angstrom),
            max_size=settings.max_box_size_angstrom,
        )
        warnings = [*extra_warnings, *warnings]
        warnings.append(
            "Using blind whole-protein docking box (no explicit pocket, co-crystal ligand, or fpocket hit)"
        )
        grid_pts = compute_grid_points(size, settings.default_spacing)
        return PocketInfo(
            source="blind",
            center=center,
            size=size,
            grid_points=grid_pts,
            warnings=warnings,
        )

    raise PocketDetectionError(
        f"Could not determine a binding pocket for {receptor.pdb_id} and blind fallback is disabled",
        error_code="pocket_not_found",
    )
