from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PDB_ID_RE = re.compile(r"^[0-9A-Za-z]{4}$")
RESIDUE_SPEC_RE = re.compile(r"^[A-Za-z0-9]+:-?\d+[A-Za-z]?$")

BackendChoice = Literal["auto", "gpu", "cpu"]
ScoringChoice = Literal["vina", "vinardo"]
SearchModeChoice = Literal["fast", "balance", "detail"]
PocketModeChoice = Literal[
    "auto", "explicit_box", "residues", "cocrystal_ligand", "fpocket", "blind"
]


def validate_pdb_id(value: str) -> str:
    cleaned = value.strip().upper()
    if not PDB_ID_RE.fullmatch(cleaned):
        raise ValueError(
            "pdb_id must be a 4-character alphanumeric RCSB PDB identifier"
        )
    return cleaned


class PocketSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: PocketModeChoice = Field(default="auto")
    center: tuple[float, float, float] | None = Field(default=None)
    size: tuple[float, float, float] | None = Field(default=None)
    pocket_residues: list[str] | None = Field(default=None)
    ligand_resname: str | None = Field(default=None, max_length=16)
    ligand_chain: str | None = Field(default=None, max_length=8)
    padding: float = Field(default=6.0, ge=0.0, le=20.0)
    allow_blind_fallback: bool = Field(default=True)

    @field_validator("pocket_residues")
    @classmethod
    def _validate_residues(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("pocket_residues must not be empty when provided")
        cleaned: list[str] = []
        for item in value:
            token = item.strip()
            if not RESIDUE_SPEC_RE.fullmatch(token):
                raise ValueError(
                    f"Invalid residue spec '{item}'. Expected format 'CHAIN:RESSEQ', e.g. 'A:253'"
                )
            cleaned.append(token)
        return cleaned

    @field_validator("ligand_resname")
    @classmethod
    def _clean_resname(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned or not re.fullmatch(r"[A-Za-z0-9_+-]{1,16}", cleaned):
            raise ValueError(f"Invalid ligand_resname '{value}'")
        return cleaned

    @model_validator(mode="after")
    def _validate_mutual_consistency(self) -> PocketSpec:
        if (self.center is None) != (self.size is None):
            raise ValueError("Both 'center' and 'size' must be provided together")
        if self.mode == "explicit_box" and (self.center is None or self.size is None):
            raise ValueError("mode='explicit_box' requires both 'center' and 'size'")
        if self.mode == "residues" and not self.pocket_residues:
            raise ValueError("mode='residues' requires 'pocket_residues'")
        if self.center is not None:
            for coord in self.center:
                if not math.isfinite(coord):
                    raise ValueError("All box center coordinates must be finite")
        if self.size is not None:
            for dim in self.size:
                if not math.isfinite(dim) or dim <= 0:
                    raise ValueError(
                        "All box size dimensions must be finite and positive"
                    )
        return self


class ReceptorPrepOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    chains: list[str] | None = Field(default=None)
    ph: float = Field(default=7.4, ge=1.0, le=13.0)
    keep_cofactors: bool = Field(default=True)
    keep_ions: bool = Field(default=True)
    keep_modified_residues: bool = Field(default=True)
    run_pdbfixer: bool = Field(default=True)

    @field_validator("chains")
    @classmethod
    def _clean_chains(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [c.strip() for c in value if c.strip()]
        if not cleaned:
            raise ValueError("chains must not be empty when provided")
        return list(dict.fromkeys(cleaned))


class DockingParams(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    backend: BackendChoice | None = Field(default=None)
    scoring: ScoringChoice = Field(default="vina")
    search_mode: SearchModeChoice | None = Field(default=None)
    exhaustiveness: int | None = Field(default=None, ge=1, le=1024)
    num_modes: int = Field(default=9, ge=1, le=50)
    energy_range: float = Field(default=3.0, gt=0.0, le=20.0)
    seed: int = Field(default=42, ge=1, le=2_147_483_647)
    ph: float = Field(default=7.4, ge=1.0, le=13.0)
    include_visualization: bool = Field(default=True)
    include_pdbqt: bool = Field(default=False)
    pocket: PocketSpec = Field(default_factory=PocketSpec)
    receptor_prep: ReceptorPrepOptions = Field(default_factory=ReceptorPrepOptions)

    @model_validator(mode="after")
    def _validate_search_options(self) -> DockingParams:
        if self.search_mode is not None and self.exhaustiveness is not None:
            raise ValueError(
                "Do not pass both 'search_mode' and 'exhaustiveness'; Uni-Dock search_mode overrides exhaustiveness"
            )
        return self


class DockingBody(DockingParams):
    """JSON body for POST /docking/. smiles/pdb_id optional here to allow hybrid query+body."""

    smiles: str | None = Field(default=None, min_length=1, max_length=4096)
    pdb_id: str | None = Field(default=None)

    @field_validator("pdb_id")
    @classmethod
    def _check_pdb(cls, value: str | None) -> str | None:
        return None if value is None else validate_pdb_id(value)


class DockingRequest(DockingParams):
    smiles: str = Field(..., min_length=1, max_length=4096)
    pdb_id: str = Field(...)

    @field_validator("pdb_id")
    @classmethod
    def _check_pdb(cls, value: str) -> str:
        return validate_pdb_id(value)


class BatchDockingRequest(DockingParams):
    pdb_id: str = Field(...)
    smiles_list: list[str] = Field(..., min_length=1)
    include_visualization: bool = Field(default=False)
    idempotency_key: str | None = Field(default=None, max_length=128)

    @field_validator("smiles_list")
    @classmethod
    def _check_lengths(cls, values: list[str]) -> list[str]:
        if any(len(s) > 4096 for s in values):
            raise ValueError("Each SMILES must be at most 4096 characters")
        return values

    @field_validator("pdb_id")
    @classmethod
    def _check_pdb(cls, value: str) -> str:
        return validate_pdb_id(value)


class PoseResult(BaseModel):
    mode: int
    affinity: float
    rmsd_low: float
    rmsd_high: float


class PocketInfo(BaseModel):
    source: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    grid_points: int
    ligand_resname: str | None = None
    ligand_chain: str | None = None
    pocket_id: int | None = None
    pocket_score: float | None = None
    druggability_score: float | None = None
    warnings: list[str] = Field(default_factory=list)


class TimingsMs(BaseModel):
    total: float | None = None
    queue_wait: float | None = None
    rcsb_fetch: float | None = None
    receptor_prep: float | None = None
    pocket_detect: float | None = None
    ligand_prep: float | None = None
    engine_run: float | None = None
    output_parse: float | None = None
    visualization: float | None = None


class DockingMetadata(BaseModel):
    engine_requested: BackendChoice
    engine_used: str
    engine_version: str
    fallback_reason: str | None = None
    scoring: ScoringChoice
    search_mode: SearchModeChoice | None = None
    exhaustiveness: int | None = None
    seed: int
    pdb_id: str
    receptor_cache_hit: bool = False
    ligand_cache_hits: int = 0
    pocket: PocketInfo
    receptor_prep: dict[str, Any] = Field(default_factory=dict)
    timings_ms: TimingsMs = Field(default_factory=TimingsMs)
    warnings: list[str] = Field(default_factory=list)


class SingleDockingData(BaseModel):
    affinity: dict[str, dict[str, float]]
    visualization: str | None = None
    poses: list[PoseResult]
    docked_pdbqt: str | None = None
    metadata: DockingMetadata


class BatchLigandOutcome(BaseModel):
    index: int
    smiles: str
    canonical_smiles: str | None = None
    success: bool
    affinity: dict[str, dict[str, float]] | None = None
    best_affinity: float | None = None
    poses: list[PoseResult] | None = None
    visualization: str | None = None
    docked_pdbqt: str | None = None
    error: str | None = None
    error_code: str | None = None


class BatchDockingData(BaseModel):
    pdb_id: str
    total: int
    succeeded: int
    failed: int
    results: list[BatchLigandOutcome]
    metadata: DockingMetadata


class ApiEnvelope(BaseModel):
    success: bool
    message: str
    data: Any = None
    error: str | None = None
    error_code: str | None = None


class JobSubmissionResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    idempotency_key: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: BatchDockingData | None = None
    error: str | None = None
    error_code: str | None = None
