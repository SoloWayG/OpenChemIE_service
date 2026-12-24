from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for docking_service (env prefix: DOCKING_)."""

    model_config = SettingsConfigDict(
        env_prefix="DOCKING_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8005)
    log_level: str = Field(default="INFO")

    # Engine routing & binaries
    default_backend: Literal["auto", "gpu", "cpu"] = Field(default="auto")
    unidock_bin: str = Field(default="unidock")
    vina_bin: str = Field(default="vina")
    fpocket_bin: str = Field(default="fpocket")

    # Concurrency, queue & deadlines
    gpu_concurrency: int = Field(default=1, ge=1, le=8)
    cpu_concurrency: int = Field(default=2, ge=1, le=16)
    cpu_threads_per_job: int = Field(default=4, ge=1, le=64)
    prep_workers: int = Field(default=4, ge=1, le=32)
    max_queue_size: int = Field(default=16, ge=1, le=256)
    job_timeout_seconds: float = Field(default=180.0, ge=5.0, le=3600.0)
    async_job_base_timeout_seconds: float = Field(default=180.0, ge=30.0, le=3600.0)
    async_per_ligand_timeout_seconds: float = Field(default=30.0, ge=5.0, le=300.0)
    max_async_job_timeout_seconds: float = Field(default=7200.0, ge=60.0, le=86400.0)
    async_queue_wait_timeout_seconds: float = Field(default=1800.0, ge=30.0, le=86400.0)
    per_ligand_cpu_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    gpu_wave_size: int = Field(default=64, ge=1, le=256)
    max_async_queue_size: int = Field(default=32, ge=1, le=256)
    job_ttl_seconds: float = Field(default=3600.0, ge=60.0, le=86400.0)

    # Batch & geometry limits
    max_sync_batch_size: int = Field(default=32, ge=1, le=256)
    max_async_batch_size: int = Field(default=1024, ge=1, le=4096)
    max_box_size_angstrom: float = Field(default=60.0, ge=10.0, le=120.0)
    min_box_size_angstrom: float = Field(default=5.0, ge=2.0, le=20.0)
    default_spacing: float = Field(default=0.375, gt=0.05, le=1.0)
    # Uni-Dock 1.2.0 hard GPU grid point buffer limit (81^3 = 531,441)
    gpu_max_grid_points: int = Field(default=531_441, ge=1, le=531_441)
    # Uni-Dock 1.2.0 MaxConfig ligand bounds
    gpu_max_ligand_atoms: int = Field(default=300, ge=1, le=300)
    gpu_max_ligand_torsions: int = Field(default=32, ge=1, le=48)
    default_seed: int = Field(default=42, ge=1)

    # Storage & caching
    cache_dir: Path = Field(default=Path("/var/cache/docking"))
    work_root: Path = Field(default=Path("/tmp/docking_jobs"))
    rcsb_timeout_seconds: float = Field(default=30.0, ge=2.0, le=120.0)
    uniprot_base_url: str = Field(default="https://rest.uniprot.org")
    rcsb_search_url: str = Field(default="https://search.rcsb.org/rcsbsearch/v2/query")
    rcsb_graphql_url: str = Field(default="https://data.rcsb.org/graphql")
    alphafold_api_url: str = Field(default="https://alphafold.ebi.ac.uk/api")
    receptor_search_timeout_seconds: float = Field(default=20.0, ge=2.0, le=120.0)
    receptor_search_cache_ttl_seconds: float = Field(
        default=86400.0, ge=60.0, le=604800.0
    )
    rcsb_retries: int = Field(default=2, ge=0, le=5)
    rcsb_base_url: str = Field(default="https://files.rcsb.org/download")

    # Startup GPU self-test
    run_gpu_self_test: bool = Field(default=True)
    gpu_self_test_timeout_seconds: float = Field(default=45.0, ge=5.0, le=180.0)

    @field_validator("default_spacing", mode="before")
    @classmethod
    def _spacing(cls, v: object) -> float:
        if not isinstance(v, (str, float, int)):
            raise ValueError("Invalid spacing")
        value = float(v)
        if not math.isfinite(value):
            raise ValueError("Spacing must be finite")
        return round(value, 4)

    @field_validator("cache_dir", "work_root", mode="after")
    @classmethod
    def _absolute_path(cls, v: Path) -> Path:
        return v.expanduser().resolve()


def get_settings() -> Settings:
    return Settings()
