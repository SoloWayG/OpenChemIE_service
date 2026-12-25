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
_EXPLICIT_HUMAN_RE = re.compile(
    r"\b(?:human|homo\s+sapiens|h\.?\s*sapiens)\b", re.IGNORECASE
)
_NON_HUMAN_ORGANISM_RE = re.compile(
    r"\b(?:"
    r"hiv(?:[- ]?[12])?|sars[- ]?cov(?:[- ]?2)?|covid[- ]?19|mers[- ]?cov|"
    r"hcv|hbv|influenza|ebola|zika|dengue|hsv(?:[- ]?[12])?|hcmv|cmv|hpv|rsv|"
    r"coronavirus|retrovirus|viral|virus|"
    r"e\.?\s*coli|escherichia|m\.?\s*tuberculosis|mycobacterium|"
    r"s\.?\s*aureus|staphylococcus|p\.?\s*aeruginosa|pseudomonas|"
    r"h\.?\s*pylori|helicobacter|plasmodium|p\.?\s*falciparum|"
    r"candida|aspergillus|yeast|s\.?\s*cerevisiae|saccharomyces|"
    r"bacterial|bacteria|fungal|"
    r"mouse|murine|mus\s+musculus|rat|rattus|bovine|bos\s+taurus|"
    r"porcine|sus\s+scrofa|canine|zebrafish|danio\s+rerio|drosophila|arabidopsis"
    r")\b",
    re.IGNORECASE,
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


_GREEK_TOKEN_RE = re.compile(
    r"^([A-Za-z][A-Za-z0-9]*?)-?(\d+)(alpha|beta|gamma|delta|epsilon|kappa|sigma)$",
    re.IGNORECASE,
)
_GREEK_ABBREV: dict[str, str] = {
    "alpha": "a",
    "beta": "b",
    "gamma": "g",
    "delta": "d",
    "epsilon": "e",
    "kappa": "k",
    "sigma": "s",
}
_PARTNER_QUERY_RE = re.compile(
    r"\b(?:interacting|interaction|binding|associated|regulated|regulator|regulatory)\b",
    re.IGNORECASE,
)
_PARTNER_PROTEIN_RE = re.compile(
    r"\b(?:interacting|interaction|binding|associated|regulated|regulator|regulatory)\s+protein\b",
    re.IGNORECASE,
)


def _query_alias_forms(term: str) -> tuple[set[str], set[str]]:
    cleaned = term.strip()
    if not cleaned or " " in cleaned:
        return set(), set()
    m = _GREEK_TOKEN_RE.fullmatch(cleaned)
    if m is not None:
        prefix, num, greek = m.group(1), m.group(2), m.group(3)
        abbr = _GREEK_ABBREV[greek.casefold()]
        gene_like = f"{prefix}{num}{abbr}".casefold()
        spaced = f"{prefix}-{num} {greek}".casefold()
        hyphenated = f"{prefix}-{num}{greek}".casefold()
        joined = f"{prefix}{num}{greek}".casefold()
        return {gene_like}, {spaced, hyphenated, joined}
    if "-" in cleaned:
        parts = cleaned.split("-")
        if len(parts) == 2 and parts[0].isalpha() and parts[1].isdigit():
            joined = f"{parts[0]}{parts[1]}".casefold()
            spaced = f"{parts[0]} {parts[1]}".casefold()
            return {joined}, {spaced, joined}
    return set(), set()


def _search_tokens(term: str) -> list[str]:
    cleaned = re.sub(r'["\\\x00-\x1f():^~*?\[\]{}!+&|/<>]', " ", term)
    return [
        token
        for part in cleaned.split()
        if (token := part.strip("-.,;")) and token not in {"AND", "OR", "NOT"}
    ]


def _expand_query_token(token: str) -> str:
    m = _GREEK_TOKEN_RE.fullmatch(token)
    if m is not None:
        prefix, num, greek = m.group(1), m.group(2), m.group(3)
        abbr = _GREEK_ABBREV[greek.lower()].upper()
        gene_like = f"{prefix.upper()}{num}{abbr}"
        spaced = f"{prefix}-{num} {greek}"
        return f"({token} OR ({spaced}) OR {gene_like})"
    return token


def _token_pattern(token: str) -> re.Pattern[str]:
    folded = token.casefold()
    m = _GREEK_TOKEN_RE.fullmatch(folded)
    if m is not None:
        prefix, num, greek = m.group(1), m.group(2), m.group(3)
        abbr = _GREEK_ABBREV[greek]
        alts = [rf"{re.escape(prefix)}[\s\-]?{re.escape(num)}[\s\-]?(?:{greek}|{abbr})"]
        if prefix.isalpha() and 2 <= len(prefix) <= 5:
            acronym = r"\s+".join(rf"{ch}[a-z]+" for ch in prefix)
            alts.append(rf"{acronym}[\s\-]?{re.escape(num)}[\s\-]?(?:{greek}|{abbr})")
        return re.compile(rf"(?<!\w)(?:{'|'.join(alts)})(?!\w)")
    if "-" in folded:
        parts = [p for p in folded.split("-") if p]
        if len(parts) >= 2:
            flex = r"[\s\-]?".join(re.escape(p) for p in parts)
            alts = [flex]
            if (
                len(parts) == 2
                and parts[0].isalpha()
                and 2 <= len(parts[0]) <= 5
                and parts[1].isdigit()
            ):
                acronym = r"\s+".join(rf"{ch}[a-z]+" for ch in parts[0])
                alts.append(rf"{acronym}[\s\-]?{re.escape(parts[1])}")
            return re.compile(rf"(?<!\w)(?:{'|'.join(alts)})(?!\w)")
    return re.compile(rf"(?<!\w){re.escape(folded)}(?!\w)")


def _effective_organism_id(
    term: str, organism_id: int | None
) -> tuple[int | None, str | None, bool]:
    # Never override single-token gene symbols (e.g. human HGNC gene "SARS").
    if (
        organism_id == 9606
        and not re.fullmatch(r"[A-Za-z0-9]+", term)
        and not _EXPLICIT_HUMAN_RE.search(term)
        and _NON_HUMAN_ORGANISM_RE.search(term)
    ):
        return (
            None,
            "Query mentions a non-human organism; ignored default human organism_id=9606.",
            True,
        )
    return organism_id, None, False


def _uniprot_attempts(
    term: str,
    tokens: list[str],
    organism_id: int | None,
    *,
    strict_broad_reviewed: bool = False,
):
    organism = f" AND organism_id:{organism_id}" if organism_id else ""
    reviewed = " AND reviewed:true"
    any_species = "Removed organism filter. Verify the species."
    any_status = "Removed reviewed-only filter."
    unrestricted = "Removed organism and reviewed-only filters. Verify the species."
    greek_match = _GREEK_TOKEN_RE.fullmatch(term)
    if greek_match is None and re.fullmatch("[A-Za-z0-9]+", term):
        expression = f'(gene_exact:{term} OR protein_name:"{term}")'
        yield expression + organism + reviewed, None, False
        yield expression + organism, any_status, False
        if organism:
            yield expression + reviewed, any_species, False
            yield expression, unrestricted, False
        return

    if greek_match is not None:
        prefix, num, greek = (
            greek_match.group(1),
            greek_match.group(2),
            greek_match.group(3),
        )
        abbr = _GREEK_ABBREV[greek.lower()].upper()
        gene_like = f"{prefix.upper()}{num}{abbr}"
        spaced = f"{prefix}-{num} {greek}"
        phrase = f'(gene_exact:{gene_like} OR protein_name:"{term}" OR protein_name:"{spaced}")'
    else:
        parts = term.split("-")
        if (
            " " not in term
            and len(parts) == 2
            and parts[0].isalpha()
            and parts[1].isdigit()
        ):
            joined = f"{parts[0].upper()}{parts[1]}"
            phrase = f'(gene_exact:{joined} OR protein_name:"{term}")'
        else:
            phrase = f'protein_name:"{term}"'
    broad = f"({' '.join(_expand_query_token(token) for token in tokens)})"
    if organism:
        yield phrase + organism + reviewed, None, False
        if tokens:
            yield broad + organism + reviewed, None, True
    warning = any_species if organism else None
    yield phrase + reviewed, warning, False
    if tokens:
        yield broad + reviewed, warning, strict_broad_reviewed
    yield phrase + organism, any_status, False
    if tokens:
        yield broad, unrestricted if organism else any_status, False


def _protein_names(description: dict):
    for group in [description, *(description.get("contains") or [])]:
        for name in [
            group.get("recommendedName") or {},
            *(group.get("alternativeNames") or []),
            *(group.get("submissionNames") or []),
        ]:
            for field in [name.get("fullName"), *(name.get("shortNames") or [])]:
                if field and field.get("value"):
                    yield field["value"].casefold()


def _display_name(description: dict) -> tuple[str | None, bool]:
    recommended = description.get("recommendedName") or {}
    full = (recommended.get("fullName") or {}).get("value")
    if full:
        return full, True
    submitted = (description.get("submissionNames") or [{}])[0]
    return (submitted.get("fullName") or {}).get("value"), False


def _uniprot_score(
    row: dict,
    term: str,
    patterns: list[re.Pattern[str]],
    require_name_match: bool,
    *,
    prefer_non_human: bool = False,
):
    primary_genes = {gene.casefold() for gene in _genes(row)}
    synonym_genes = {
        synonym["value"].casefold()
        for gene in row.get("genes") or []
        for synonym in gene.get("synonyms") or []
        if synonym.get("value")
    }
    description = row.get("proteinDescription") or {}
    proteins = set(_protein_names(description))
    display, has_recommended = _display_name(description)
    full = (display or "").casefold()
    names = "\n".join(primary_genes | synonym_genes | proteins)
    hits = sum(bool(pattern.search(names)) for pattern in patterns)
    organism = row.get("organism") or {}
    org_text = "\n".join(
        [
            organism.get("scientificName") or "",
            organism.get("commonName") or "",
            *(organism.get("synonyms") or []),
        ]
    ).casefold()
    org_hits = sum(bool(pattern.search(org_text)) for pattern in patterns)
    combined = f"{names}\n{org_text}"
    combined_hits = sum(bool(pattern.search(combined)) for pattern in patterns)
    if require_name_match and patterns and (not hits or combined_hits != len(patterns)):
        return None
    sci_name = (organism.get("scientificName") or "").casefold()
    common_name = (organism.get("commonName") or "").casefold()
    is_human_organism = "homo sapiens" in sci_name or (
        common_name == "human" and "virus" not in sci_name
    )
    if prefer_non_human and org_hits == 0 and is_human_organism:
        return None

    gene_aliases, protein_aliases = _query_alias_forms(term)
    gene_targets = {term} | gene_aliases
    protein_targets = {term} | protein_aliases
    primary = bool(gene_targets & primary_genes)
    partner_penalty = 0
    if not primary and patterns and not _PARTNER_QUERY_RE.search(term):
        matching_proteins = [
            name
            for name in proteins
            if any(pattern.search(name) for pattern in patterns)
        ]
        if matching_proteins and all(
            _PARTNER_PROTEIN_RE.search(name) for name in matching_proteins
        ):
            partner_penalty = -60
    score = (
        100 * (bool(gene_targets & synonym_genes) and not primary)
        + 95 * bool(protein_targets & proteins)
        + 40 * org_hits
        + 30 * (term == full)
        + 10 * hits
        + 5 * combined_hits
        + partner_penalty
    )
    words = set(term.split())
    extra = sum(word not in words for word in full.split())
    return primary, score, has_recommended, -extra, -len(full)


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
        term = " ".join(term.split())
        if not term:
            return {}
        tokens = _search_tokens(term)
        selected = [token for token in tokens if len(token) >= 2] or tokens
        patterns = [_token_pattern(token) for token in selected]
        effective_organism_id, organism_override_warning, prefer_non_human = (
            _effective_organism_id(term, req.organism_id)
        )
        attempts = _uniprot_attempts(
            term,
            tokens,
            effective_organism_id,
            strict_broad_reviewed=prefer_non_human,
        )
        for query, warning, require_name_match in attempts:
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
            best = None
            best_score = None
            for row in data.get("results") or []:
                score = _uniprot_score(
                    row,
                    term.casefold(),
                    patterns,
                    require_name_match,
                    prefer_non_human=prefer_non_human and require_name_match,
                )
                if score is not None and (best_score is None or score > best_score):
                    best, best_score = row, score
            if best is not None:
                if organism_override_warning:
                    result.warnings.append(organism_override_warning)
                if warning:
                    result.warnings.append(warning)
                return best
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
            result.protein_name, _ = _display_name(description)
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
            for row in (data.get("data") or {}).get("entries") or []:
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
            ("v6:" + kind + request.model_dump_json()).encode()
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
