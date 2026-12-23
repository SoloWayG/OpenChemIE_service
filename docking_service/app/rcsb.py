from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import gemmi
import httpx

from .config import Settings
from .errors import ReceptorFetchError, ReceptorNotFoundError
from .schemas import validate_pdb_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawStructure:
    pdb_id: str
    path: Path
    fmt: str  # "cif" | "pdb"
    content_sha256: str
    cache_hit: bool


class ReceptorProvider(ABC):
    """Abstract receptor source (v1: RCSB pdb_id; v2: universal search + AlphaFold DB)."""

    @abstractmethod
    async def fetch_structure(
        self, pdb_id: str, *, force_refresh: bool = False
    ) -> RawStructure:
        raise NotImplementedError


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp.{uuid.uuid4().hex}"
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_structure_payload(payload: bytes, fmt: str) -> None:
    """Validate downloaded/cached bytes with gemmi before publishing or trusting cache."""
    if not payload:
        raise ValueError("Empty structure payload")
    text = payload.decode("utf-8", errors="replace")
    if fmt == "cif":
        doc = gemmi.cif.read_string(text)
        st = gemmi.make_structure_from_block(doc.sole_block())
    elif fmt == "pdb":
        st = gemmi.read_pdb_string(text)
    else:
        raise ValueError(f"Unsupported structure format: {fmt}")
    if len(st) == 0:
        raise ValueError("Parsed structure contains zero models")
    has_atom = any(len(res) > 0 for ch in st[0] for res in ch)
    if not has_atom:
        raise ValueError("Parsed structure contains zero atoms")


class RCSBReceptorProvider(ReceptorProvider):
    """Downloads mmCIF (preferred) or PDB from RCSB with true single-flight validated disk cache."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._raw_cache_dir = settings.cache_dir / "raw_structures"
        self._inflight: dict[str, asyncio.Task[RawStructure]] = {}

    def _lookup_cached(self, pdb_id: str) -> RawStructure | None:
        for ext in ("cif", "pdb"):
            path = self._raw_cache_dir / f"{pdb_id}.{ext}"
            if path.is_file() and path.stat().st_size > 0:
                try:
                    data = path.read_bytes()
                    _validate_structure_payload(data, ext)
                    return RawStructure(
                        pdb_id=pdb_id,
                        path=path,
                        fmt=ext,
                        content_sha256=hashlib.sha256(data).hexdigest(),
                        cache_hit=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "Evicting corrupt raw structure cache %s: %s", path, exc
                    )
                    path.unlink(missing_ok=True)
        return None

    async def fetch_structure(
        self, pdb_id: str, *, force_refresh: bool = False
    ) -> RawStructure:
        clean_id = validate_pdb_id(pdb_id)
        if not force_refresh:
            cached = self._lookup_cached(clean_id)
            if cached is not None:
                return cached

        task = self._inflight.get(clean_id)
        if task is None or task.done():
            if force_refresh:
                for ext in ("cif", "pdb"):
                    (self._raw_cache_dir / f"{clean_id}.{ext}").unlink(missing_ok=True)
            task = asyncio.create_task(
                self._download_and_cache(clean_id), name=f"rcsb-fetch-{clean_id}"
            )
            self._inflight[clean_id] = task

            def _on_done(
                done_task: asyncio.Task[RawStructure], key: str = clean_id
            ) -> None:
                if self._inflight.get(key) is done_task:
                    self._inflight.pop(key, None)
                if not done_task.cancelled():
                    _ = done_task.exception()

            task.add_done_callback(_on_done)

        # Shield so one disconnecting caller never aborts the shared single-flight fill
        return await asyncio.shield(task)

    async def _download_and_cache(self, pdb_id: str) -> RawStructure:
        base_url = self._settings.rcsb_base_url.rstrip("/")
        timeout = httpx.Timeout(
            connect=min(10.0, self._settings.rcsb_timeout_seconds),
            read=self._settings.rcsb_timeout_seconds,
            write=10.0,
            pool=10.0,
        )
        not_found_formats: list[str] = []
        last_error: str | None = None

        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            for ext in ("cif", "pdb"):
                url = f"{base_url}/{pdb_id}.{ext}"
                for attempt in range(self._settings.rcsb_retries + 1):
                    try:
                        resp = await client.get(url)
                    except httpx.HTTPError as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        if attempt < self._settings.rcsb_retries:
                            await asyncio.sleep(0.5 * (attempt + 1))
                            continue
                        break

                    if resp.status_code == 200 and resp.content:
                        try:
                            await asyncio.to_thread(
                                _validate_structure_payload, resp.content, ext
                            )
                        except Exception as exc:
                            last_error = f"Invalid {ext} payload from {url}: {exc}"
                            if attempt < self._settings.rcsb_retries:
                                await asyncio.sleep(0.5 * (attempt + 1))
                                continue
                            break
                        target = self._raw_cache_dir / f"{pdb_id}.{ext}"
                        _atomic_write_bytes(target, resp.content)
                        sha = hashlib.sha256(resp.content).hexdigest()
                        logger.info(
                            "Cached RCSB structure %s (%s, %d bytes)",
                            pdb_id,
                            ext,
                            len(resp.content),
                        )
                        return RawStructure(
                            pdb_id=pdb_id,
                            path=target,
                            fmt=ext,
                            content_sha256=sha,
                            cache_hit=False,
                        )
                    if resp.status_code == 404:
                        not_found_formats.append(ext)
                        break
                    last_error = f"HTTP {resp.status_code} from {url}"
                    if (
                        resp.status_code >= 500
                        and attempt < self._settings.rcsb_retries
                    ):
                        await asyncio.sleep(0.5 * (attempt + 1))
                        continue
                    break

        if len(not_found_formats) == 2:
            raise ReceptorNotFoundError(
                f"PDB entry '{pdb_id}' was not found on RCSB (tried .cif and .pdb)",
                details={"pdb_id": pdb_id},
            )
        raise ReceptorFetchError(
            f"Failed to download PDB entry '{pdb_id}' from RCSB: {last_error or 'unknown error'}",
            details={"pdb_id": pdb_id, "last_error": last_error},
        )
