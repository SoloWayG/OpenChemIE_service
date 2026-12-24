# Standalone Molecular Docking Service (`docking_service`)

Decoupled, production-hardened molecular docking microservice extracted from `OpenChemIE_service`.
Supports both **CUDA GPU** (**Uni-Dock 1.2.0**) and **CPU** (**AutoDock Vina 1.2.7**) backends from a single codebase with two Docker images (`Dockerfile.gpu` and `Dockerfile.cpu`).

## Key Features

- **Dual-engine architecture:**
  - **GPU:** `Uni-Dock 1.2.0` (built with static Boost + multi-arch CUDA `sm_70;80;86;89;90;120`, always invoked via `--gpu_batch`).
  - **CPU:** Official `AutoDock Vina 1.2.7` static binary (standalone CPU image and controlled GPU fallback).
  - Real minimal CUDA kernel self-test at startup (no silent GPU breakage).
- **Modern receptor & ligand preparation (no Python 2.7 MGLTools):**
  - Receptor: `RCSB mmCIF/PDB` -> `Gemmi` altloc/chain/hetatm cleanup -> `PDBFixer` + `OpenMM` (preserving `TPO`/`SEP`/`PTR` & metal ions, skipping unminimized `OXT` terminals) -> `Meeko 0.9.0` `Polymer`.
  - Ligands: `RDKit` salt stripping + `ETKDGv3` + `MMFF94`/`UFF` -> `Meeko 0.9.0` `MoleculePreparation` (parallelized in threadpool).
  - Persistent single-flight disk caches for raw structures, prepared receptors (with SHA-256 integrity checks), and prepared ligands.
- **Explicit & automatic binding pockets:**
  - Explicit: `explicit_box` (`center`/`size`), `residues` (`CHAIN:RESSEQ`), `cocrystal_ligand` (`ligand_resname`/`ligand_chain`).
  - Automatic (`mode="auto"`): co-crystallized ligand -> `fpocket 4.2.4` druggability ranking -> bounded blind fallback.
- **Reliability & safety:**
  - Strict subprocess isolation (`start_new_session=True`, `os.killpg` + bounded reap on timeout or client disconnect).
  - Bounded `gpu_concurrency`, `cpu_concurrency`, `max_queue_size`, total request deadline (`HTTP 504`), and `idempotency_key` for async batch jobs.
  - Hard guard against Uni-Dock 1.2.0 GPU limits (`81^3 = 531,441` grid points, `<=300` ligand atoms, `<=32` torsions by default) with per-ligand CPU fallback for oversized ligands and whole-batch CPU fallback for oversized grids in `backend="auto"` and explicit `422` in `backend="gpu"`.
  - Backward-compatible legacy `POST /docking/?smiles=...&pdb_id=...` contract for `chemical-mcp-server`.

## Quick Start (Docker Compose)

```bash
# GPU service (Uni-Dock 1.2.0 + Vina 1.2.7 fallback)
docker compose -f docker-compose.docking.yml --profile gpu up --build -d

# CPU-only service (Vina 1.2.7 + fpocket 4.2.4, ~680 MB)
docker compose -f docker-compose.docking.yml --profile cpu up --build -d
```

Override target CUDA architectures if needed (default supports V100, A100, RTX 30/40/50, H100):

```bash
CUDA_ARCHS="80;89;90;120" docker compose -f docker-compose.docking.yml --profile gpu build
```

## HTTP API

| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness/readiness (`200` when >=1 engine is ready, `503` if unhealthy) + queue counters |
| `GET /capabilities` | Available engines, versions, GPU name, supported pocket modes, limits |
| `POST /docking/` | Single-ligand docking (legacy `?smiles=&pdb_id=` query, JSON body, or non-conflicting hybrid) |
| `POST /docking/batch` | Synchronous batch docking (`<=32` ligands) with per-ligand error isolation |
| `POST /docking/jobs` | Asynchronous batch docking (`<=256` ligands, `202 Accepted`, optional `idempotency_key`) |
| `GET /docking/jobs/{job_id}` | Poll async job status & per-ligand results |
| `DELETE /docking/jobs/{job_id}` | Cancel queued/running async job and kill child engine process group |

## Configuration (`DOCKING_*` Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `DOCKING_DEFAULT_BACKEND` | `auto` (`cpu` in `Dockerfile.cpu`) | Default backend when request omits `backend` |
| `DOCKING_GPU_CONCURRENCY` | `1` | Max simultaneous Uni-Dock GPU runs |
| `DOCKING_CPU_CONCURRENCY` | `2` | Max simultaneous Vina CPU runs |
| `DOCKING_CPU_THREADS_PER_JOB` | `4` | `--cpu` threads per Vina invocation |
| `DOCKING_MAX_QUEUE_SIZE` | `16` | Max total in-flight sync + async requests (`429` when full) |
| `DOCKING_JOB_TIMEOUT_SECONDS` | `180` | Total request deadline across fetch, prep, and engine execution |
| `DOCKING_DEFAULT_SPACING` | `0.375` | Grid spacing in Å (passed to `--spacing` on both engines) |
| `DOCKING_CACHE_DIR` | `/var/cache/docking` | Persistent cache volume for RCSB, receptors, and ligands |

## Benchmarks (NVIDIA GeForce RTX 5080, Driver 576.88, CUDA 12.9)

| Workload | Old `OpenChemIE_service` (CPU `smina`) | New CPU (`Vina 1.2.7`) | New GPU (`Uni-Dock 1.2.0`) |
|---|---:|---:|---:|
| `8AWG + imatinib` (warm) | ~45.7 s | 10.24 s | **1.88 s** (~24x faster) |
| `1IEP + imatinib` redocking (warm) | — | 12.99 s (RMSD `0.878 Å`) | **2.43 s** (RMSD `0.831 Å`) |
| `1IEP` batch 8 drug-like ligands | — | 65.33 s (`8.17 s/lig`) | **3.64 s** (`0.44 s/lig`, 18.5x faster) |
| `1IEP` batch 32 drug-like ligands | — | — | **5.76 s** (`0.18 s/lig`, 32/32 OK) |
| `1IEP` `fpocket 4.2.4` auto-pocket (no ligand hint) | — | — | **3.44 s** (pocket #1, druggability `0.991`) |

## Known Limitations (v1)

- `JobManager` is in-memory and requires `--workers 1`.
- Ligand `ph` parameter currently applies to receptor protonation (`receptor_prep.ph`); ligand preparation preserves input SMILES protonation state and emits an explicit warning if a non-7.4 `ph` is passed.
- Docking accepts RCSB PDB and AlphaFold DB IDs in the existing `pdb_id` field.

## Receptor search

Use `GET /receptors/search?query=ABL1` or `POST /receptors/search` with
`{"query":"ABL1","organism_id":9606,"prefer_holo":true,"limit":5}`.
Search accepts protein names, genes, UniProt accessions, digit-leading PDB IDs
and AlphaFold IDs. Set `organism_id` to null in JSON for all species. Check
warnings for relaxed filters. Resolution above the requested maximum is penalized.
Holo status is an entry-level ligand heuristic. Verify the binding site and chain.

Use `GET /receptors/1IEP` or `GET /receptors/AF-P00519-F1` for direct lookup.
Pass the recommended ID as `pdb_id` for single or batch docking. Predicted
structures have no co-crystallized ligand. Choose fpocket or an explicit pocket.
Search results are cached for 24 hours by default (`DOCKING_RECEPTOR_SEARCH_CACHE_TTL_SECONDS`).
