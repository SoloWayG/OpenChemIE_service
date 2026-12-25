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
    if not PDB_ID_RE.fullmatch(value):
        raise ValueError(
            "pdb_id must be a 4-character alphanumeric RCSB PDB identifier"
        )
    return value.upper()


def validate_receptor_id(value: str) -> str:
    if re.fullmatch(r"AF-[A-Z0-9]{6,10}-F[0-9]+", value, re.ASCII | re.IGNORECASE):
        return value.upper()
    if not PDB_ID_RE.fullmatch(value):
        raise ValueError("Expected a four-character PDB ID or AF-<accession>-F<number>")
    return value.upper()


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

    @field_validator("ligand_chain")
    @classmethod
    def _clean_ligand_chain(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not re.fullmatch(r"[A-Za-z0-9]{1,8}", cleaned):
            raise ValueError(f"Invalid ligand_chain '{value}'")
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
    seed: int | None = Field(default=None, ge=1, le=2_147_483_647)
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
        return None if value is None else validate_receptor_id(value)


class DockingRequest(DockingParams):
    smiles: str = Field(..., min_length=1, max_length=4096)
    pdb_id: str = Field(...)

    @field_validator("pdb_id")
    @classmethod
    def _check_pdb(cls, value: str) -> str:
        return validate_receptor_id(value)


class BatchDockingRequest(DockingParams):
    pdb_id: str = Field(...)
    smiles_list: list[str] = Field(..., min_length=1)
    include_visualization: bool = Field(default=False)
    idempotency_key: str | None = Field(default=None, max_length=128)

    @field_validator("idempotency_key")
    @classmethod
    def nonblank_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("Empty idempotency key")
        return value.strip()

    @field_validator("smiles_list")
    @classmethod
    def _check_lengths(cls, values: list[str]) -> list[str]:
        if any(len(s) > 4096 for s in values):
            raise ValueError("Each SMILES must be at most 4096 characters")
        return values

    @field_validator("pdb_id")
    @classmethod
    def _check_pdb(cls, value: str) -> str:
        return validate_receptor_id(value)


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


class HealthResponse(BaseModel):
    status: Literal["ok", "unhealthy"]
    version: str
    available_engines: list[str]
    gpu_available: bool
    gpu_name: str | None
    gpu_version: str
    gpu_error: str | None
    cpu_available: bool
    cpu_version: str
    active_jobs: int
    queued_jobs: int
    in_flight: int
    max_queue_size: int
    sync_in_flight: int = 0
    async_in_flight: int = 0
    max_async_queue_size: int = 32


class JobStatusResponse(BaseModel):
    total: int = 0
    completed: int = 0
    succeeded: int = 0
    failed: int = 0
    stage: str = "queued"
    updated_at: float | None = None
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: BatchDockingData | None = None
    error: str | None = None
    error_code: str | None = None


class _SearchModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ReceptorSearchRequest(_SearchModel):
    query: str = Field(..., min_length=1, max_length=256)
    organism_id: int | None = Field(default=9606, ge=1)
    prefer_holo: bool = Field(default=True)
    max_resolution: float | None = Field(default=3.5, gt=0.5, le=10.0)
    include_alphafold: bool = Field(default=True)
    limit: int = Field(default=5, ge=1, le=20)

    @field_validator("organism_id", "max_resolution", mode="before")
    @classmethod
    def nullable_filter(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
            return None
        return value

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Empty search query")
        return value.strip()


class ReceptorCandidate(_SearchModel):
    receptor_id: str
    source: Literal["rcsb", "alphafold"]
    title: str | None = None
    uniprot_id: str | None = None
    gene_names: list[str] = Field(default_factory=list)
    organism: str | None = None
    experimental_method: str | None = None
    resolution_angstrom: float | None = None
    release_date: str | None = None
    is_holo: bool = False
    cocrystal_ligands: list[str] = Field(default_factory=list)
    chains: list[str] = Field(default_factory=list)
    mean_plddt: float | None = None
    score: float
    recommended_pocket_mode: Literal["cocrystal_ligand", "fpocket"]
    warnings: list[str] = Field(default_factory=list)


class ReceptorSearchResponse(_SearchModel):
    query: str
    query_type: Literal["pdb_id", "uniprot_id", "alphafold_id", "text"]
    uniprot_id: str | None = None
    protein_name: str | None = None
    recommended_receptor_id: str | None = None
    candidates: list[ReceptorCandidate] = Field(default_factory=list)
    cache_hit: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
