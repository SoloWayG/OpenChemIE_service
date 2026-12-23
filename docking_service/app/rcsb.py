from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TypeVar
from weakref import WeakValueDictionary

import gemmi
import httpx

from .config import Settings
from .errors import ReceptorFetchError, ReceptorNotFoundError
from .schemas import validate_pdb_id, validate_receptor_id
from .singleflight import SingleFlight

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


_T = TypeVar("_T")


async def _disk_operation(operation: Callable[[], _T]) -> _T:
    # A cancelled await must not release the per-ID lock while the thread still mutates disk.
    worker = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        raise


class _CachedProvider(SingleFlight[RawStructure], ReceptorProvider):
    """Downloads mmCIF (preferred) or PDB with true single-flight validated disk cache."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._raw_cache_dir = settings.cache_dir / "raw_structures"
        self._writers: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        super().__init__(4)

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
                except (OSError, ValueError, RuntimeError) as exc:
                    logger.warning(
                        "Evicting corrupt raw structure cache %s: %s", path, exc
                    )
                    path.unlink(missing_ok=True)
        return None

    async def fetch_structure(
        self, pdb_id: str, *, force_refresh: bool = False
    ) -> RawStructure:
        clean_id = self._validate_id(pdb_id)

        async def fill() -> RawStructure:
            async with self._writers.setdefault(clean_id, asyncio.Lock()):
                return await fetch_locked()

        async def fetch_locked() -> RawStructure:
            if not force_refresh:
                cached = await _disk_operation(lambda: self._lookup_cached(clean_id))
                if cached is not None:
                    return cached
            async with self._slots:
                raw = await self._download_and_cache(clean_id)
                if force_refresh and raw.fmt == "pdb":
                    # A previous CIF would otherwise shadow the validated PDB.
                    raw.path.with_suffix(".cif").unlink(missing_ok=True)
                return raw

        key = f"refresh:{clean_id}" if force_refresh else clean_id
        return await self._share(key, fill)

    @staticmethod
    @abstractmethod
    def _validate_id(value: str) -> str: ...

    @abstractmethod
    async def _download_and_cache(self, pdb_id: str) -> RawStructure: ...


class RCSBReceptorProvider(_CachedProvider):
    _validate_id = staticmethod(validate_pdb_id)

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
                        except (ValueError, RuntimeError) as exc:
                            last_error = f"Invalid {ext} payload from {url}: {exc}"
                            if attempt < self._settings.rcsb_retries:
                                await asyncio.sleep(0.5 * (attempt + 1))
                                continue
                            break
                        target = self._raw_cache_dir / f"{pdb_id}.{ext}"
                        await _disk_operation(
                            partial(_atomic_write_bytes, target, resp.content)
                        )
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


async def prediction(
    client: httpx.AsyncClient, settings: Settings, receptor_id: str
) -> dict:
    accession = receptor_id.split("-")[1]
    url = f"{settings.alphafold_api_url.rstrip('/')}/prediction/{accession}"
    try:
        response = await client.get(url)
        if response.status_code == 404:
            raise ReceptorNotFoundError(f"No AlphaFold prediction for {receptor_id}")
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise TypeError("Expected prediction list")
        for row in rows:
            identifier = row.get("entryId") or row.get("modelEntityId")
            if identifier == receptor_id:
                return row
        if rows and not any(r.get("entryId") or r.get("modelEntityId") for r in rows):
            if (
                receptor_id.endswith("-F1")
                and rows[0].get("uniprotAccession") == accession
            ):
                return rows[0]
            raise ValueError("Missing prediction identifiers")
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
        raise ReceptorFetchError(
            f"Invalid AlphaFold response for {receptor_id}"
        ) from exc
    raise ReceptorNotFoundError(f"No AlphaFold prediction for {receptor_id}")


class AlphaFoldReceptorProvider(_CachedProvider):
    @staticmethod
    def _validate_id(value: str) -> str:
        clean = validate_receptor_id(value)
        if not clean.startswith("AF-"):
            raise ValueError("Expected AlphaFold ID")
        return clean

    async def _download_and_cache(self, pdb_id: str) -> RawStructure:
        async with httpx.AsyncClient(
            timeout=self._settings.rcsb_timeout_seconds
        ) as client:
            row = await prediction(client, self._settings, pdb_id)
            failure = None
            missing = False
            for ext in ("cif", "pdb"):
                url = row.get(ext + "Url")
                if not url:
                    continue
                try:
                    parsed = httpx.URL(url)
                    api = httpx.URL(self._settings.alphafold_api_url)
                    if parsed.scheme not in ("http", "https") or (
                        parsed.scheme,
                        parsed.host,
                        parsed.port,
                    ) != (api.scheme, api.host, api.port):
                        raise ValueError("Unexpected AlphaFold download origin")
                    resp = await client.get(parsed)
                    if resp.status_code == 404:
                        missing = True
                        continue
                    resp.raise_for_status()
                    await asyncio.to_thread(
                        _validate_structure_payload, resp.content, ext
                    )
                except (
                    httpx.HTTPError,
                    httpx.InvalidURL,
                    TypeError,
                    ValueError,
                    RuntimeError,
                ) as exc:
                    failure = exc
                    continue
                path = self._raw_cache_dir / f"{pdb_id}.{ext}"
                await _disk_operation(partial(_atomic_write_bytes, path, resp.content))
                return RawStructure(
                    pdb_id, path, ext, hashlib.sha256(resp.content).hexdigest(), False
                )
            if missing and failure is None:
                raise ReceptorNotFoundError(f"No structure for {pdb_id}")
            raise ReceptorFetchError(
                f"No valid AlphaFold structure for {pdb_id}"
            ) from failure


class CompositeReceptorProvider(ReceptorProvider):
    def __init__(self, settings: Settings) -> None:
        self.rcsb = RCSBReceptorProvider(settings)
        self.alphafold = AlphaFoldReceptorProvider(settings)

    async def fetch_structure(
        self, pdb_id: str, *, force_refresh: bool = False
    ) -> RawStructure:
        clean = validate_receptor_id(pdb_id)
        provider = self.alphafold if clean.startswith("AF-") else self.rcsb
        return await provider.fetch_structure(clean, force_refresh=force_refresh)

    async def aclose(self) -> None:
        await asyncio.gather(self.rcsb.aclose(), self.alphafold.aclose())
