from __future__ import annotations

import asyncio
import hashlib
import re
import time
from pathlib import Path

import httpx

from .config import Settings
from .errors import ReceptorFetchError, ReceptorNotFoundError
from .rcsb import _atomic_write_bytes, prediction
from .receptor_prep import COMMON_COFACTORS, SOLVENT_AND_BUFFER_RESNAMES, SUPPORTED_IONS
from .schemas import (
    ReceptorCandidate,
    ReceptorSearchRequest,
    ReceptorSearchResponse,
    validate_pdb_id,
    validate_receptor_id,
)
from .singleflight import SingleFlight

_ACCESSION = re.compile(
    r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})"
)
_EXCLUDED = SOLVENT_AND_BUFFER_RESNAMES | SUPPORTED_IONS | COMMON_COFACTORS
_GRAPHQL = """query Receptors($ids: [String!]!) {
 entries(entry_ids: $ids) {
  rcsb_id struct { title } exptl { method }
  rcsb_entry_info { resolution_combined }
  rcsb_accession_info { initial_release_date }
  polymer_entities {
   rcsb_polymer_entity_container_identifiers { auth_asym_ids uniprot_ids }
   rcsb_entity_source_organism { ncbi_scientific_name }
  }
  nonpolymer_entities { nonpolymer_comp { chem_comp { id formula_weight } rcsb_chem_comp_info { atom_count_heavy } } }
 }
}"""


def classify_query(query: str) -> str:
    upper = query.upper()
    # Four-character gene symbols overlap the permissive legacy PDB validator.
    if re.fullmatch("[0-9][A-Z0-9]{3}", upper):
        return "pdb_id"
    if upper.startswith("AF-"):
        try:
            validate_receptor_id(query)
        except ValueError:
            return "text"
        return "alphafold_id"
    return "uniprot_id" if _ACCESSION.fullmatch(upper) else "text"


def _genes(row: dict) -> list[str]:
    return [
        g["geneName"]["value"]
        for g in row.get("genes") or []
        if (g.get("geneName") or {}).get("value")
    ]


def _pdb(
    row: dict,
    req: ReceptorSearchRequest,
    accession: str | None,
    genes: list[str],
    organism: str | None,
) -> ReceptorCandidate:
    chains = set()
    ids = []
    for entity in row.get("polymer_entities") or []:
        info = entity.get("rcsb_polymer_entity_container_identifiers") or {}
        refs = info.get("uniprot_ids") or []
        if accession and refs and accession not in refs:
            continue
        ids.extend(refs)
        chains.update(info.get("auth_asym_ids") or [])
        sources = entity.get("rcsb_entity_source_organism") or []
        if sources:
            organism = organism or sources[0].get("ncbi_scientific_name")

    ligands = set()
    for entity in row.get("nonpolymer_entities") or []:
        component = entity.get("nonpolymer_comp") or {}
        comp = component.get("chem_comp") or {}
        heavy = (component.get("rcsb_chem_comp_info") or {}).get("atom_count_heavy")
        name = comp.get("id")
        if (
            name
            and name not in _EXCLUDED
            and (
                heavy >= 6
                if heavy is not None
                else float(comp.get("formula_weight") or 0) >= 120
            )
        ):
            ligands.add(name)

    method = (row.get("exptl") or [{}])[0].get("method")
    resolutions = (row.get("rcsb_entry_info") or {}).get("resolution_combined") or []
    res = min((float(r) for r in resolutions if r is not None), default=None)
    date = (row.get("rcsb_accession_info") or {}).get("initial_release_date")
    score = {"X-RAY DIFFRACTION": 15, "ELECTRON MICROSCOPY": 10, "SOLUTION NMR": 2}.get(
        method, 5
    )
    warnings = []
    if req.prefer_holo and ligands:
        score += 40
    if res is not None:
        score += max(0.0, (4.0 - res) * 8)
        if req.max_resolution is not None and res > req.max_resolution:
            score -= 25
            warnings.append(
                f"Resolution {res} Å exceeds requested maximum {req.max_resolution} Å."
            )
    if date and date[:4].isdigit():
        score += min(5.0, max(0.0, (int(date[:4]) - 2000) * 0.2))
    return ReceptorCandidate(
        receptor_id=validate_pdb_id(row["rcsb_id"]),
        source="rcsb",
        title=(row.get("struct") or {}).get("title"),
        uniprot_id=accession or next(iter(ids), None),
        gene_names=genes,
        organism=organism,
        chains=sorted(chains),
        experimental_method=method,
        resolution_angstrom=res,
        release_date=date,
        is_holo=bool(ligands),
        cocrystal_ligands=sorted(ligands),
        recommended_pocket_mode="cocrystal_ligand" if ligands else "fpocket",
        score=round(score, 2),
        warnings=warnings,
    )


def _alphafold(
    row: dict, identifier: str, genes: list[str], organism: str | None
) -> ReceptorCandidate:
    metric = row.get("globalMetricValue", row.get("meanPlddt"))
    confidence = float(metric) if metric is not None else None
    gene = row.get("gene")
    if not genes:
        genes = gene.split() if isinstance(gene, str) else gene or []
    score_confidence = confidence if confidence is not None else 70
    return ReceptorCandidate(
        receptor_id=identifier,
        source="alphafold",
        uniprot_id=identifier.split("-")[1],
        title=row.get("uniprotDescription"),
        gene_names=genes,
        organism=organism or row.get("organismScientificName"),
        release_date=row.get("modelCreatedDate"),
        mean_plddt=confidence,
        score=round(25 + min(100, max(0, score_confidence)) * 0.25, 2),
        recommended_pocket_mode="fpocket",
        warnings=[
            "Predicted model without a co-crystallized ligand. Use fpocket or an explicit pocket."
        ],
    )


async def _json(client: httpx.AsyncClient, url: str, **kwargs) -> dict:
    response = await client.request(
        "POST" if "json" in kwargs else "GET", url, **kwargs
    )
    if response.status_code == 204:
        return {}
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or data.get("errors"):
        raise ReceptorFetchError("Invalid receptor metadata response")
    return data


class ReceptorSearchService(SingleFlight[ReceptorSearchResponse]):
    def __init__(
        self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        super().__init__(4)
        self.settings = settings
        self.transport = transport

    async def _uniprot(
        self,
        client: httpx.AsyncClient,
        req: ReceptorSearchRequest,
        result: ReceptorSearchResponse,
    ) -> dict:
        base = self.settings.uniprot_base_url.rstrip("/") + "/uniprotkb"
        if result.query_type == "uniprot_id":
            try:
                return await _json(client, f"{base}/{req.query.upper()}.json")
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (400, 404):
                    raise
                result.query_type = "text"
        term = re.sub(r'["\\\x00-\x1f]', " ", req.query)
        expression = f'"{term}"'
        if re.fullmatch("[A-Za-z0-9]+", term):
            expression = f'(gene_exact:{term} OR protein_name:"{term}")'
        organism = f" AND organism_id:{req.organism_id}" if req.organism_id else ""
        attempts = [
            (expression + organism + " AND reviewed:true", None),
            (expression + organism, "Removed reviewed-only filter."),
        ]
        if organism:
            attempts.append(
                (
                    expression + " AND reviewed:true",
                    "Removed organism filter. Verify the species.",
                )
            )
            attempts.append(
                (
                    expression,
                    "Removed organism and reviewed-only filters. Verify the species.",
                )
            )
        for query, warning in attempts:
            data = await _json(
                client,
                base + "/search",
                params={
                    "query": query,
                    "format": "json",
                    "size": 10,
                    "fields": "accession,protein_name,gene_names,organism_name",
                },
            )
            rows = data["results"]
            if rows:
                if warning:
                    result.warnings.append(warning)
                return next(
                    (
                        row
                        for row in rows
                        if term.upper() in [g.upper() for g in _genes(row)]
                    ),
                    rows[0],
                )
        return {}

    async def _ids(
        self, client: httpx.AsyncClient, value: str, *, full_text: bool = False
    ) -> list[str]:
        params = {"value": value}
        if not full_text:
            params.update(
                attribute="rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                operator="exact_match",
            )
        data = await _json(
            client,
            self.settings.rcsb_search_url,
            json={
                "query": {
                    "type": "terminal",
                    "service": "full_text" if full_text else "text",
                    "parameters": params,
                },
                "return_type": "entry",
                "request_options": {"paginate": {"start": 0, "rows": 20}},
            },
        )
        return list(
            dict.fromkeys(
                validate_pdb_id(r["identifier"]) for r in data.get("result_set", [])
            )
        )[:20]

    async def _resolve(
        self, client: httpx.AsyncClient, req: ReceptorSearchRequest, kind: str
    ) -> tuple[ReceptorSearchResponse, bool]:
        key = req.query.upper()
        result = ReceptorSearchResponse(query=req.query, query_type=kind)
        genes = []
        organism = None
        ids = []
        af_id = None
        target = None
        if kind == "pdb_id":
            ids = [key]
        elif kind == "alphafold_id":
            result.uniprot_id = key.split("-")[1]
            af_id = key
        else:
            row = await self._uniprot(client, req, result)
            target = row.get("primaryAccession")
            result.uniprot_id = target
            description = row.get("proteinDescription") or {}
            name = (
                description.get("recommendedName")
                or (description.get("submissionNames") or [{}])[0]
            )
            result.protein_name = (name.get("fullName") or {}).get("value")
            genes = _genes(row)
            organism = (row.get("organism") or {}).get("scientificName")
            if target:
                if not _ACCESSION.fullmatch(target):
                    raise ReceptorFetchError("Invalid UniProt accession")
                ids = await self._ids(client, target)
                if req.include_alphafold:
                    af_id = f"AF-{target}-F1"
            if result.query_type == "text" and target is None and not ids:
                ids = await self._ids(client, req.query, full_text=True)
                if ids:
                    result.warnings.append(
                        "Using RCSB full-text matches. Verify target identity."
                    )

        cacheable = True
        candidates = []
        if ids:
            data = await _json(
                client,
                self.settings.rcsb_graphql_url,
                json={"query": _GRAPHQL, "variables": {"ids": ids}},
            )
            for row in data["data"]["entries"] or []:
                if row and row["rcsb_id"].upper() in ids:
                    candidates.append(
                        _pdb(
                            row,
                            req,
                            target,
                            genes if target else [],
                            organism if target else None,
                        )
                    )
        if af_id:
            try:
                prediction_row = await prediction(client, self.settings, af_id)
                candidates.append(_alphafold(prediction_row, af_id, genes, organism))
            except ReceptorNotFoundError:
                result.warnings.append(f"No prediction for {af_id}.")
            except ReceptorFetchError:
                if not candidates:
                    raise
                cacheable = False
                result.warnings.append(
                    "AlphaFold DB unavailable. Showing experimental entries only."
                )

        candidates.sort(
            key=lambda c: (-c.score, c.resolution_angstrom or 99.0, c.receptor_id)
        )
        result.candidates = candidates[: req.limit]
        if candidates:
            result.recommended_receptor_id = candidates[0].receptor_id
            if kind in ("pdb_id", "alphafold_id"):
                result.uniprot_id = candidates[0].uniprot_id
                result.protein_name = candidates[0].title
        return result, cacheable

    def _cached(self, path: Path) -> ReceptorSearchResponse | None:
        try:
            if (
                time.time() - path.stat().st_mtime
                < self.settings.receptor_search_cache_ttl_seconds
            ):
                result = ReceptorSearchResponse.model_validate_json(path.read_bytes())
                result.cache_hit = True
                return result
        except (OSError, ValueError):
            return None
        return None

    async def search(self, request: ReceptorSearchRequest) -> ReceptorSearchResponse:
        return await self._search(request, classify_query(request.query))

    async def _search(
        self, request: ReceptorSearchRequest, kind: str
    ) -> ReceptorSearchResponse:
        key = hashlib.sha256(
            ("v2:" + kind + request.model_dump_json()).encode()
        ).hexdigest()
        path = self.settings.cache_dir / "search_cache" / f"{key}.json"
        timeout = self.settings.receptor_search_timeout_seconds

        async def fill() -> ReceptorSearchResponse:
            cached = await asyncio.to_thread(self._cached, path)
            if cached is not None:
                return cached
            async with (
                self._slots,
                httpx.AsyncClient(
                    timeout=timeout, transport=self.transport, follow_redirects=True
                ) as client,
            ):
                try:
                    result, cacheable = await self._resolve(client, request, kind)
                except (
                    httpx.HTTPError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                    IndexError,
                ) as exc:
                    raise ReceptorFetchError(
                        "Failed to retrieve receptor metadata"
                    ) from exc
            if cacheable:
                await asyncio.to_thread(
                    _atomic_write_bytes,
                    path,
                    (result.model_dump_json() + "\n").encode(),
                )
            return result

        start = time.perf_counter()
        try:
            async with asyncio.timeout(timeout):
                result = await self._share(key, fill)
        except TimeoutError as exc:
            raise ReceptorFetchError("Receptor search timed out") from exc
        return result.model_copy(
            update={
                "timings_ms": {"total": round((time.perf_counter() - start) * 1000, 2)}
            }
        )

    async def get_receptor_info(self, receptor_id: str) -> ReceptorCandidate:
        clean = validate_receptor_id(receptor_id)
        result = await self._search(
            ReceptorSearchRequest(query=clean),
            "alphafold_id" if clean.startswith("AF-") else "pdb_id",
        )
        if not result.candidates:
            raise ReceptorNotFoundError(f"No receptor found for {clean}")
        return result.candidates[0]
