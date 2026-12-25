from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import Settings
from .engines.base import EngineRunOptions, LigandInputItem
from .engines.router import EngineRouter
from .errors import (
    DockingServiceError,
    EngineRuntimeError,
    EngineTimeoutError,
    LigandPrepError,
    ReceptorPrepError,
)
from .ligand_prep import PreparedLigand, prepare_ligand_sync
from .pocket import resolve_pocket
from .rcsb import CompositeReceptorProvider, ReceptorProvider
from .receptor_prep import ReceptorCacheManager
from .schemas import (
    BatchDockingData,
    BatchDockingRequest,
    BatchLigandOutcome,
    DockingMetadata,
    DockingRequest,
    SingleDockingData,
    TimingsMs,
)
from .visualization import build_docking_visualization_b64

logger = logging.getLogger(__name__)


class DockingOrchestrator:
    """Coordinates receptor fetch/prep, pocket resolution, parallel ligand prep, engine run, and viz."""

    def __init__(
        self,
        settings: Settings,
        *,
        provider: ReceptorProvider | None = None,
        receptor_cache: ReceptorCacheManager | None = None,
        router: EngineRouter | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider or CompositeReceptorProvider(settings)
        self.receptor_cache = receptor_cache or ReceptorCacheManager(settings)
        self.router = router or EngineRouter(settings)
        self._prep_pool = ThreadPoolExecutor(
            max_workers=settings.prep_workers, thread_name_prefix="ligprep"
        )

    def cleanup_orphaned_workdirs(self) -> int:
        self.settings.work_root.mkdir(parents=True, exist_ok=True)
        removed = 0
        for child in self.settings.work_root.iterdir():
            if child.is_dir() and child.name.startswith(("dock_", "fpocket_")):
                try:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
                except Exception:
                    pass
        if removed:
            logger.info(
                "Cleaned %d orphaned docking work directories on startup", removed
            )
        return removed

    async def aclose(self) -> None:
        try:
            await asyncio.gather(
                *(
                    close()
                    for owner in (self.provider, self.receptor_cache)
                    if (close := getattr(owner, "aclose", None)) is not None
                )
            )
        finally:
            await asyncio.to_thread(
                self._prep_pool.shutdown, wait=True, cancel_futures=True
            )

    def shutdown(self) -> None:
        self._prep_pool.shutdown(wait=False, cancel_futures=True)

    async def _prepare_single_ligand_async(
        self,
        smiles: str,
        *,
        seed: int,
        ph: float,
    ) -> PreparedLigand:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._prep_pool,
            lambda: prepare_ligand_sync(
                smiles,
                seed=seed,
                ph=ph,
                cache_dir=self.settings.cache_dir,
            ),
        )

    async def dock_single(
        self,
        request: DockingRequest,
        *,
        timeout_seconds: float | None = None,
    ) -> SingleDockingData:
        batch_req = BatchDockingRequest(
            pdb_id=request.pdb_id,
            smiles_list=[request.smiles],
            backend=request.backend,
            scoring=request.scoring,
            search_mode=request.search_mode,
            exhaustiveness=request.exhaustiveness,
            num_modes=request.num_modes,
            energy_range=request.energy_range,
            seed=request.seed,
            ph=request.ph,
            include_visualization=request.include_visualization,
            include_pdbqt=request.include_pdbqt,
            pocket=request.pocket,
            receptor_prep=request.receptor_prep,
        )
        batch_data = await self.dock_batch(
            batch_req, timeout_seconds=timeout_seconds, strict_single=True
        )
        item = batch_data.results[0]
        if not item.success or item.affinity is None or item.poses is None:
            raise EngineRuntimeError(
                item.error or "Docking failed without producing poses",
                error_code=item.error_code or "docking_failed",
            )
        return SingleDockingData(
            affinity=item.affinity,
            visualization=item.visualization,
            poses=item.poses,
            docked_pdbqt=item.docked_pdbqt,
            metadata=batch_data.metadata,
        )

    async def dock_batch(
        self,
        request: BatchDockingRequest,
        *,
        timeout_seconds: float | None = None,
        strict_single: bool = False,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        is_async_job: bool = False,
    ) -> BatchDockingData:
        effective_seed = (
            request.seed if request.seed is not None else self.settings.default_seed
        )
        total_t0 = time.perf_counter_ns()
        budget = timeout_seconds or self.settings.job_timeout_seconds
        loop = asyncio.get_running_loop()
        deadline_loop = loop.time() + budget
        deadline = time.monotonic() + budget

        finalized: dict[int, bool] = {}
        total_waited = 0.0
        active_reap_grace = 0.0
        successful_count = 0

        def emit(stage: str) -> None:
            if progress_callback:
                progress_callback(
                    {
                        "stage": stage,
                        "total": len(request.smiles_list),
                        "completed": len(finalized),
                        "succeeded": successful_count,
                        "failed": len(finalized) - successful_count,
                    }
                )

        def finalize(index: int, success: bool) -> None:
            nonlocal successful_count
            if index not in finalized:
                finalized[index] = success
                successful_count += int(success)
                emit("docking")

        def on_queue_start() -> None:
            # Temporarily allow the unused queue allowance even if compute time is short.
            if not cm.expired():
                cm.reschedule(
                    deadline_loop
                    + active_reap_grace
                    + self.settings.async_queue_wait_timeout_seconds
                    - total_waited
                )

        def on_queue_wait(waited_s: float) -> None:
            nonlocal deadline, deadline_loop, total_waited
            waited_s = min(
                max(0.0, waited_s),
                self.settings.async_queue_wait_timeout_seconds - total_waited,
            )
            total_waited += waited_s
            deadline += waited_s
            deadline_loop += waited_s
            if not cm.expired():
                cm.reschedule(deadline_loop + active_reap_grace)

        def check_deadline() -> None:
            if time.monotonic() > deadline:
                raise EngineTimeoutError(
                    f"Docking request exceeded total timeout of {budget:.1f}s",
                    details={"timeout_seconds": budget, "pdb_id": request.pdb_id},
                )

        effective_backend = request.backend or self.settings.default_backend
        timings = TimingsMs()
        warnings: list[str] = []

        try:
            async with asyncio.timeout_at(deadline_loop) as cm:
                emit("receptor")
                # 1. Fetch raw structure (validated & cached)
                t0 = time.perf_counter_ns()
                raw = await self.provider.fetch_structure(request.pdb_id)
                timings.rcsb_fetch = round(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, 2
                )

                # 2. Prepare receptor once per batch (cached; recover once if cached raw file was corrupted)
                t0 = time.perf_counter_ns()
                try:
                    receptor = await self.receptor_cache.prepare(
                        raw, request.receptor_prep
                    )
                except ReceptorPrepError as exc:
                    if exc.error_code == "structure_parse_failed" and (
                        raw.cache_hit or not raw.path.is_file()
                    ):
                        logger.warning(
                            "Re-fetching raw structure %s after raw structure parse failure",
                            request.pdb_id,
                        )
                        raw = await self.provider.fetch_structure(
                            request.pdb_id, force_refresh=True
                        )
                        receptor = await self.receptor_cache.prepare(
                            raw, request.receptor_prep
                        )
                    else:
                        raise
                timings.receptor_prep = round(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, 2
                )
                warnings.extend(receptor.warnings)

                # 3. Resolve binding pocket
                t0 = time.perf_counter_ns()
                pocket = await resolve_pocket(
                    receptor,
                    request.pocket,
                    self.settings,
                    timeout_seconds=max(1.0, deadline - time.monotonic()),
                )
                timings.pocket_detect = round(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, 2
                )
                warnings.extend(pocket.warnings)

                # 4. Prepare all ligands concurrently in threadpool (with per-ligand error isolation)
                t0 = time.perf_counter_ns()
                emit("ligand_prep")
                slots = asyncio.Semaphore(self.settings.prep_workers)

                async def prepare(idx: int, smi: str) -> PreparedLigand:
                    async with slots:
                        try:
                            return await self._prepare_single_ligand_async(
                                smi, seed=effective_seed, ph=request.ph
                            )
                        except Exception:
                            finalized[idx] = False
                            emit("ligand_prep")
                            raise

                prep_tasks = [
                    prepare(i, smi) for i, smi in enumerate(request.smiles_list)
                ]
                prep_results = await asyncio.gather(*prep_tasks, return_exceptions=True)
                timings.ligand_prep = round(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, 2
                )

                outcomes: list[BatchLigandOutcome | None] = [None] * len(
                    request.smiles_list
                )
                valid_prepared: list[tuple[int, PreparedLigand]] = []
                ligand_cache_hits = 0

                for idx, (smi, res) in enumerate(
                    zip(request.smiles_list, prep_results, strict=True)
                ):
                    if isinstance(res, BaseException):
                        if isinstance(res, asyncio.CancelledError):
                            raise res
                        if strict_single:
                            if isinstance(res, DockingServiceError):
                                raise res
                            raise LigandPrepError(str(res)) from res
                        err_code = (
                            res.error_code
                            if isinstance(res, DockingServiceError)
                            else "ligand_prep_failed"
                        )
                        outcomes[idx] = BatchLigandOutcome(
                            index=idx,
                            smiles=smi,
                            success=False,
                            error=str(res),
                            error_code=err_code,
                        )
                    else:
                        if res.cache_hit:
                            ligand_cache_hits += 1
                        for w in res.warnings:
                            if w not in warnings:
                                warnings.append(w)
                        valid_prepared.append((idx, res))

                self.settings.work_root.mkdir(parents=True, exist_ok=True)
                engine_used = "none"
                engine_version = "none"
                fallback_reason: str | None = None
                eff_search_mode = request.search_mode
                eff_exhaustiveness = request.exhaustiveness

                if valid_prepared:
                    with tempfile.TemporaryDirectory(
                        prefix="dock_", dir=str(self.settings.work_root)
                    ) as work_tmp:
                        work_dir = Path(work_tmp)
                        lig_dir = work_dir / "ligands"
                        lig_dir.mkdir()

                        engine_inputs: list[LigandInputItem] = []
                        prep_by_idx: dict[int, PreparedLigand] = {}
                        for idx, prep in valid_prepared:
                            # Strictly unique internal stem eliminates Vina _instance collisions & Uni-Dock overwrites
                            stem = f"lig_{idx:06d}"
                            lig_path = lig_dir / f"{stem}.pdbqt"
                            lig_path.write_text(prep.pdbqt_text, encoding="utf-8")
                            engine_inputs.append(
                                LigandInputItem(
                                    index=idx,
                                    stem=stem,
                                    pdbqt_path=lig_path,
                                    atom_count=prep.atom_count,
                                    torsion_count=prep.torsion_count,
                                )
                            )
                            prep_by_idx[idx] = prep

                        run_opts = EngineRunOptions(
                            scoring=request.scoring,
                            num_modes=request.num_modes,
                            energy_range=request.energy_range,
                            seed=effective_seed,
                            search_mode=request.search_mode,
                            exhaustiveness=request.exhaustiveness,
                            timeout_seconds=max(1.0, deadline - time.monotonic()),
                        )

                        t_eng = time.perf_counter_ns()
                        emit("docking")
                        if not strict_single:
                            active_reap_grace = min(6.0, budget * 0.5)
                            if not cm.expired():
                                cm.reschedule(deadline_loop + active_reap_grace)
                        try:
                            routed = await self.router.execute(
                                backend=effective_backend,
                                receptor_pdbqt=receptor.receptor_pdbqt_path,
                                ligands=engine_inputs,
                                pocket=pocket,
                                work_dir=work_dir,
                                options=run_opts,
                                deadline_monotonic=deadline,
                                on_queue_start=on_queue_start if is_async_job else None,
                                on_queue_wait=on_queue_wait if is_async_job else None,
                                on_finalized=finalize,
                            )
                        finally:
                            active_reap_grace = 0.0
                            if not cm.expired():
                                cm.reschedule(deadline_loop)
                        timings.engine_run = round(
                            (time.perf_counter_ns() - t_eng) / 1_000_000.0, 2
                        )
                        timings.queue_wait = round(routed.queue_wait_ms, 2)

                        batch_res = routed.batch_result
                        engine_used = batch_res.engine_name
                        engine_version = batch_res.engine_version
                        fallback_reason = routed.fallback_reason
                        eff_search_mode = batch_res.effective_search_mode
                        eff_exhaustiveness = batch_res.effective_exhaustiveness
                        warnings.extend(batch_res.warnings)

                        # Optional visualization generation (read clean receptor PDB once)
                        t_viz = time.perf_counter_ns()
                        rec_pdb_text: str | None = None
                        render = request.include_visualization
                        for idx, _ in valid_prepared:
                            item = batch_res.outcomes.get(idx)
                            finalize(idx, item is not None and item.parsed is not None)
                        if render:
                            emit("visualization")
                            if is_async_job:
                                # Bound each optional render separately so timeout cannot discard poses.
                                cm.reschedule(None)

                        positive_affinity_count = 0
                        positive_affinity_best: float | None = None
                        for idx, prep in valid_prepared:
                            eng_item = batch_res.outcomes.get(idx)
                            if eng_item is None or eng_item.parsed is None:
                                outcomes[idx] = BatchLigandOutcome(
                                    index=idx,
                                    smiles=prep.smiles,
                                    canonical_smiles=prep.canonical_smiles,
                                    success=False,
                                    error=eng_item.error
                                    if eng_item
                                    else "Missing engine result",
                                    error_code=(
                                        eng_item.error_code if eng_item else None
                                    )
                                    or "engine_missing_pose",
                                )
                                continue

                            parsed = eng_item.parsed
                            best_aff = parsed.poses[0].affinity
                            if best_aff > 0.0:
                                positive_affinity_count += 1
                                if positive_affinity_best is None:
                                    positive_affinity_best = best_aff
                            viz_b64 = None
                            if render:
                                try:
                                    check_deadline()
                                    async with asyncio.timeout_at(deadline_loop):
                                        if rec_pdb_text is None:
                                            rec_pdb_text = await asyncio.to_thread(
                                                receptor.clean_pdb_path.read_text,
                                                encoding="utf-8",
                                                errors="replace",
                                            )
                                        viz_b64 = await asyncio.to_thread(
                                            build_docking_visualization_b64,
                                            rec_pdb_text,
                                            parsed.raw_pdbqt,
                                        )
                                except (TimeoutError, EngineTimeoutError):
                                    if not is_async_job:
                                        raise
                                    render = False
                                    warnings.append(
                                        "Visualization deadline reached; remaining renders skipped"
                                    )
                            outcomes[idx] = BatchLigandOutcome(
                                index=idx,
                                smiles=prep.smiles,
                                canonical_smiles=prep.canonical_smiles,
                                success=True,
                                affinity=parsed.affinity_map,
                                best_affinity=best_aff,
                                poses=parsed.poses,
                                visualization=viz_b64,
                                docked_pdbqt=parsed.raw_pdbqt
                                if request.include_pdbqt
                                else None,
                            )

                        if positive_affinity_count > 0:
                            if strict_single or len(valid_prepared) == 1:
                                assert positive_affinity_best is not None
                                warnings.append(
                                    f"Top docking pose has positive binding energy ({positive_affinity_best:+.2f} kcal/mol), "
                                    "indicating steric clash or poor pocket fit"
                                )
                            else:
                                warnings.append(
                                    f"{positive_affinity_count}/{len(valid_prepared)} docked ligand(s) had positive top binding energy (> 0.0 kcal/mol), "
                                    "indicating steric clash or poor pocket fit"
                                )

                        if request.include_visualization:
                            timings.visualization = round(
                                (time.perf_counter_ns() - t_viz) / 1_000_000.0, 2
                            )
        except TimeoutError as exc:
            raise EngineTimeoutError(
                f"Docking request exceeded total timeout of {budget:.1f}s",
                details={"timeout_seconds": budget, "pdb_id": request.pdb_id},
            ) from exc

        final_outcomes = [o for o in outcomes if o is not None]
        succeeded = sum(1 for o in final_outcomes if o.success)
        failed = len(final_outcomes) - succeeded
        timings.total = round((time.perf_counter_ns() - total_t0) / 1_000_000.0, 2)

        metadata = DockingMetadata(
            engine_requested=effective_backend,
            engine_used=engine_used,
            engine_version=engine_version,
            fallback_reason=fallback_reason,
            scoring=request.scoring,
            search_mode=eff_search_mode,
            exhaustiveness=eff_exhaustiveness,
            seed=effective_seed,
            pdb_id=receptor.pdb_id,
            receptor_cache_hit=receptor.cache_hit,
            ligand_cache_hits=ligand_cache_hits,
            pocket=pocket,
            receptor_prep=receptor.prep_report,
            timings_ms=timings,
            warnings=warnings,
        )
        result = BatchDockingData(
            pdb_id=receptor.pdb_id,
            total=len(final_outcomes),
            succeeded=succeeded,
            failed=failed,
            results=final_outcomes,
            metadata=metadata,
        )
        if not succeeded or (request.include_visualization and not is_async_job):
            check_deadline()
        return result
