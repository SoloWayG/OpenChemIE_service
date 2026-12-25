import asyncio
import json
import os
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from app.config import Settings
from app.errors import ReceptorFetchError, ReceptorNotFoundError
from app.main import create_app
from app.rcsb import AlphaFoldReceptorProvider, CompositeReceptorProvider
from app.receptor_search import ReceptorSearchService, classify_query
from app.schemas import (
    BatchDockingRequest,
    ReceptorSearchRequest,
    ReceptorSearchResponse,
    validate_pdb_id,
    validate_receptor_id,
)

AF = "AF-P00519-F1"
BASE = "https://alphafold.ebi.ac.uk"
MODEL = {"entryId": AF, "globalMetricValue": 95, "cifUrl": BASE + "/files/a.cif"}


@pytest.mark.parametrize(
    ("query", "kind"),
    [
        ("1IEP", "pdb_id"),
        ("P00519", "uniprot_id"),
        (AF, "alphafold_id"),
        ("ABL1", "text"),
        ("EGFR", "text"),
        ("14-3-3 sigma", "text"),
        ("SARS-CoV-2 Mpro", "text"),
    ],
)
def test_query(query, kind):
    assert classify_query(query) == kind


def test_identifiers():
    assert BatchDockingRequest(pdb_id=AF.lower(), smiles_list=["CCO"]).pdb_id == AF
    assert validate_pdb_id("abcd") == "ABCD"
    with pytest.raises(ValueError):
        validate_pdb_id(AF)
    for value in (
        " 1IEP",
        "../X",
        "AF-P00519-F1/",
        "AF-P00519-F",
        "AF-P00519-F１",
        "aßb",
    ):
        with pytest.raises(ValueError):
            validate_receptor_id(value)


def entry(key):
    names = ["HOH", "SO4", "GOL", "MG", "ATP", "HEM", "SM"] + (
        ["STI"] if key == "1IEP" else []
    )
    return {
        "rcsb_id": key,
        "struct": {"title": "ABL kinase"},
        "exptl": [{"method": "X-RAY DIFFRACTION"}],
        "rcsb_entry_info": {"resolution_combined": [2.1 if key == "1IEP" else 1.6]},
        "rcsb_accession_info": {"initial_release_date": "2005-01-01"},
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {
                    "auth_asym_ids": ["A"],
                    "uniprot_ids": ["P00519"],
                }
            }
        ],
        "nonpolymer_entities": [
            {
                "nonpolymer_comp": {
                    "chem_comp": {"id": n, "formula_weight": 110 if n == "SM" else 300}
                }
            }
            for n in names
        ],
    }


@pytest.fixture
def backend(tmp_settings):
    calls = []
    hits = ["2ABC", "1IEP"]

    def handle(request):
        calls.append(request)
        path = request.url.path
        if path.startswith("/uniprotkb"):
            row = {
                "primaryAccession": "P00519",
                "genes": [{"geneName": {"value": "ABL1"}}],
                "organism": {"scientificName": "Homo sapiens"},
                "proteinDescription": {
                    "recommendedName": {"fullName": {"value": "ABL kinase"}}
                },
            }
            if path.endswith("/search"):
                return httpx.Response(
                    200,
                    json={
                        "results": []
                        if "reviewed:true" in request.url.params["query"]
                        else [row]
                    },
                )
            return httpx.Response(200, json=row)
        if path.endswith("/query"):
            assert json.loads(request.content)["return_type"] == "entry"
            if not hits:
                return httpx.Response(204)
            return httpx.Response(
                200, json={"result_set": [{"identifier": i} for i in hits]}
            )
        if path == "/graphql":
            ids = json.loads(request.content)["variables"]["ids"]
            return httpx.Response(
                200, json={"data": {"entries": [entry(i) for i in ids if i in hits]}}
            )
        assert path == "/api/prediction/P00519"
        return httpx.Response(200, json=[MODEL])

    return (
        ReceptorSearchService(tmp_settings, transport=httpx.MockTransport(handle)),
        calls,
        hits,
    )


@pytest.mark.parametrize(
    "status, accession", [(400, "Q9H244"), (404, None), (503, None)]
)
async def test_gene_like_accession(tmp_settings, status, accession):
    def handle(request):
        if request.url.path == "/uniprotkb/P2RY12.json":
            return httpx.Response(status)
        if request.url.path == "/uniprotkb/search":
            assert (
                'gene_exact:P2RY12 OR protein_name:"P2RY12"'
                in request.url.params["query"]
            )
            rows = [{"primaryAccession": accession}] if accession else []
            return httpx.Response(200, json={"results": rows})
        assert request.url.path.endswith("/query")
        query = json.loads(request.content)["query"]
        if query["service"] == "text":
            assert accession and query["parameters"]["value"] == accession
        else:
            assert query["service"] == "full_text"
        return httpx.Response(204)

    service = ReceptorSearchService(tmp_settings, transport=httpx.MockTransport(handle))
    req = ReceptorSearchRequest(query="P2RY12", include_alphafold=False)
    if status == 503:
        with pytest.raises(ReceptorFetchError):
            await service.search(req)
        return
    result = await service.search(req)
    assert result.query_type == "text"
    assert result.uniprot_id == accession


async def test_degraded_search_retries(backend, monkeypatch):
    service, _, _ = backend
    prediction = AsyncMock(side_effect=[ReceptorFetchError("offline"), MODEL])
    monkeypatch.setattr("app.receptor_search.prediction", prediction)
    req = ReceptorSearchRequest(query="P00519")
    first = await service.search(req)
    assert first.candidates and any("unavailable" in msg for msg in first.warnings)
    second = await service.search(req)
    assert not second.cache_hit
    assert any(c.receptor_id == AF for c in second.candidates)
    assert (await service.search(req)).cache_hit


@pytest.mark.parametrize(
    "gene, expected", [("A B", ["A", "B"]), (["A"], ["A"]), (None, [])]
)
async def test_zero_confidence(tmp_settings, gene, expected):
    model = dict(MODEL, globalMetricValue=0.0, gene=gene)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=[model]))
    service = ReceptorSearchService(tmp_settings, transport=transport)
    result = await service.search(ReceptorSearchRequest(query=AF))
    (candidate,) = result.candidates
    assert candidate.gene_names == expected
    assert candidate.mean_plddt == 0.0 and candidate.score == 25


async def test_rank(backend):
    service, calls, hits = backend
    result = await service.search(ReceptorSearchRequest(query="ABL1"))
    assert result.uniprot_id == "P00519" and result.warnings
    assert result.recommended_receptor_id == "1IEP"
    holo, af, apo = result.candidates
    assert holo.score == 71.2 and holo.is_holo and holo.cocrystal_ligands == ["STI"]
    assert holo.chains == ["A"] and holo.gene_names == ["ABL1"]
    assert af.score == 48.75 and af.recommended_pocket_mode == "fpocket"
    assert not apo.is_holo and not apo.cocrystal_ligands
    assert sum(c.url.path == "/graphql" for c in calls) == 1
    other = await service.search(
        ReceptorSearchRequest(
            query="P00519", prefer_holo=False, include_alphafold=False, max_resolution=2
        )
    )
    assert other.recommended_receptor_id == "2ABC" and other.candidates[1].warnings
    hits.clear()
    result = await service.search(ReceptorSearchRequest(query="P00519"))
    assert result.recommended_receptor_id == AF
    result = await service.search(ReceptorSearchRequest(query="ABL1", limit=1))
    assert result.recommended_receptor_id == AF
    assert not any("full-text" in w for w in result.warnings)
    assert not any(
        json.loads(c.content)["query"]["service"] == "full_text"
        for c in calls
        if c.url.path.endswith("/query")
    )
    assert (
        await service.search(ReceptorSearchRequest(query=AF))
    ).query_type == "alphafold_id"
    with pytest.raises(ReceptorNotFoundError):
        await service.get_receptor_info("AF-P00519-F2")


async def test_cache(tmp_settings, backend):
    service, calls, _ = backend
    req = ReceptorSearchRequest(query="1IEP")
    await asyncio.gather(service.search(req), service.search(req))
    assert len(calls) == 1
    second = ReceptorSearchService(tmp_settings, transport=service.transport)
    assert (await second.search(req)).cache_hit
    path = next((tmp_settings.cache_dir / "search_cache").glob("*.json"))
    os.utime(path, (1, 1))
    assert not (await second.search(req)).cache_hit
    path.write_bytes(b"{broken")
    assert not (await second.search(req)).cache_hit
    assert len(calls) == 3 and json.loads(path.read_bytes())["query"] == "1IEP"
    await second.aclose()
    with pytest.raises(RuntimeError):
        await second.search(req)


async def test_routes(tmp_settings, backend):
    service, _, _ = backend
    app = create_app(tmp_settings, search_service=service)
    orch = app.state.orchestrator
    orch.router.startup_probe = AsyncMock()
    orch.dock_single = AsyncMock(return_value=Mock(model_dump=Mock(return_value={})))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        for response in (
            await client.get("/receptors/search?query=ABL1"),
            await client.post("/receptors/search", json={"query": "ABL1"}),
        ):
            assert (
                response.status_code == 200
                and response.json()["data"]["recommended_receptor_id"] == "1IEP"
            )
        for value in ("", " NuLL ", "NONE"):
            query = {"query": "Mpro", "organism_id": value, "max_resolution": value}
            response = await client.get("/receptors/search", params=query)
            assert response.status_code == 200
            post = await client.post(
                "/receptors/search",
                json=dict.fromkeys(("organism_id", "max_resolution"))
                | {"query": "Mpro"},
            )
            assert post.json()["data"]["cache_hit"]
        assert (
            await client.get("/receptors/search?query=Mpro&organism_id=invalid")
        ).status_code == 422
        assert (await client.get("/capabilities")).json()[
            "supported_receptor_sources"
        ] == ["rcsb", "alphafold"]
        assert (await client.get("/receptors/1iep")).json()["data"]["is_holo"]
        assert (await client.get("/receptors/" + AF)).status_code == 200
        assert (await client.get("/receptors/9ZZZ")).status_code == 404
        bad = await client.get("/receptors/..%2Fetc")
        assert bad.status_code == 422 and bad.json()["error_code"] == "invalid_pdb_id"
        assert (
            await client.get("/receptors/search?query=x&limit=21")
        ).status_code == 422
        assert (
            await client.post(
                "/docking/",
                json={"smiles": "CCO", "pdb_id": AF},
                params={"pdb_id": AF.lower()},
            )
        ).status_code == 200
        assert orch.dock_single.await_args.args[0].pdb_id == AF
        assert (
            await client.post("/docking/", json={"smiles": "CCO", "pdb_id": "../X"})
        ).status_code == 422
    assert service._closed


async def test_routing(tmp_settings):
    provider = CompositeReceptorProvider(tmp_settings)
    provider.rcsb.fetch_structure = AsyncMock()
    provider.alphafold.fetch_structure = AsyncMock()
    await provider.fetch_structure("1iep")
    await provider.fetch_structure(AF, force_refresh=True)
    provider.rcsb.fetch_structure.assert_awaited_once_with("1IEP", force_refresh=False)
    provider.alphafold.fetch_structure.assert_awaited_once_with(AF, force_refresh=True)
    await provider.aclose()
    assert provider.rcsb._closed and provider.alphafold._closed


async def test_gemmi_download(tmp_settings, monkeypatch):
    provider = AlphaFoldReceptorProvider(tmp_settings)
    urls = []

    def handler(request):
        urls.append(request.url.path)
        if "/prediction/" in request.url.path:
            return httpx.Response(200, json=[model])
        if request.url.path.endswith(".pdb"):
            return httpx.Response(
                200,
                content=b"ATOM      1  CA  ALA A   1      11.104  13.207  14.500  1.00 20.00           C  \nEND\n",
            )
        return httpx.Response(200, content=b"<html>not a structure</html>")

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )
    model = dict(MODEL)
    with pytest.raises(ReceptorFetchError):
        await provider.fetch_structure(AF)
    assert not (tmp_settings.cache_dir / "raw_structures" / f"{AF}.cif").exists()
    model["pdbUrl"] = BASE + "/files/a.pdb"
    raw = await provider.fetch_structure(AF)
    assert raw.fmt == "pdb" and not raw.cache_hit
    assert (await provider.fetch_structure(AF)).cache_hit and len(urls) == 5
    original = raw.path.read_bytes()
    del model["pdbUrl"]
    with pytest.raises(ReceptorFetchError):
        await provider.fetch_structure(AF, force_refresh=True)
    assert raw.path.read_bytes() == original
    cached, refresh = await asyncio.gather(
        provider.fetch_structure(AF),
        provider.fetch_structure(AF, force_refresh=True),
        return_exceptions=True,
    )
    assert cached.cache_hit
    assert isinstance(refresh, ReceptorFetchError)
    assert raw.path.read_bytes() == original
    assert (await provider.fetch_structure(AF)).cache_hit

    model["pdbUrl"] = BASE + "/files/a.pdb"
    cif = raw.path.with_suffix(".cif")
    cif.write_bytes(b"data_old")
    refreshed = await provider.fetch_structure(AF, force_refresh=True)
    assert refreshed.fmt == "pdb" and not refreshed.cache_hit
    assert not cif.exists()
    await provider.aclose()


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_DOCKING_TESTS") != "1", reason="Requires live databases"
)
async def test_live(tmp_settings):
    service = ReceptorSearchService(tmp_settings)
    provider = AlphaFoldReceptorProvider(tmp_settings)
    try:
        result = await service.search(ReceptorSearchRequest(query="ABL1"))
        assert result.uniprot_id == "P00519"
        assert result.candidates[0].is_holo and result.candidates[0].source == "rcsb"
        assert result.recommended_receptor_id == result.candidates[0].receptor_id
        pdb = (await service.search(ReceptorSearchRequest(query="1IEP"))).candidates[0]
        assert pdb.is_holo and "STI" in pdb.cocrystal_ligands
        raw = await provider.fetch_structure(AF)
        assert raw.fmt == "cif" and raw.path.is_file()
    finally:
        await service.aclose()
        await provider.aclose()


@pytest.mark.parametrize(
    ("status", "payload", "error"),
    [
        (404, {}, ReceptorNotFoundError),
        (200, [], ReceptorNotFoundError),
        (200, [{"entryId": "AF-P00519-F2"}], ReceptorNotFoundError),
        (200, {}, ReceptorFetchError),
        (503, {}, ReceptorFetchError),
        (
            200,
            [{"entryId": AF, "cifUrl": "https://unexpected.invalid/file"}],
            ReceptorFetchError,
        ),
    ],
)
async def test_prediction_failures(tmp_settings, monkeypatch, status, payload, error):
    def respond(request):
        assert request.url.path == "/api/prediction/P00519"
        return httpx.Response(status, json=payload)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    provider = AlphaFoldReceptorProvider(tmp_settings)
    with pytest.raises(error):
        await provider.fetch_structure(AF)
    assert not (tmp_settings.cache_dir / "raw_structures").exists()
    await provider.aclose()


async def test_search_deadline(tmp_settings):
    async def delayed(request):
        await asyncio.sleep(10)
        raise AssertionError("Deadline missed")

    service = ReceptorSearchService(
        tmp_settings.model_copy(update={"receptor_search_timeout_seconds": 0.05}),
        transport=httpx.MockTransport(delayed),
    )
    with pytest.raises(ReceptorFetchError, match="timed out"):
        await service.get_receptor_info("1IEP")
    await service.aclose()
    assert not service._active


@pytest.mark.parametrize("found", [False, True])
async def test_species_fallback_and_warning(
    tmp_settings: Settings, found: bool
) -> None:
    queries: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            queries.append(request.url.params["query"])
            return httpx.Response(200, json={"results": []})
        if request.url.path.endswith("/query"):
            assert json.loads(request.content)["query"]["service"] == "full_text"
            return httpx.Response(
                200, json={"result_set": [{"identifier": "1IEP"}] if found else []}
            )
        return httpx.Response(200, json={"data": {"entries": [entry("1IEP")]}})

    service = ReceptorSearchService(tmp_settings, transport=httpx.MockTransport(handle))
    result = await service.search(ReceptorSearchRequest(query="Mpro"))
    assert len(queries) == 4 and queries[2] == queries[3] + " AND reviewed:true"
    assert "organism_id" not in queries[2] and "organism_id" in queries[1]
    assert any("full-text" in w for w in result.warnings) == found
    assert bool(result.candidates) == found


async def test_heavy_count_precedes_mass(tmp_settings: Settings) -> None:
    row: dict[str, Any] = entry("1IEP")
    for name, count, mass in [
        ("WO4", 5, 247.8),
        ("ABC", 6, 90),
        ("XYZ", None, 120),
        ("HEM", 20, 500),
        ("GOL", 6, 150),
    ]:
        row["nonpolymer_entities"].append(
            {
                "nonpolymer_comp": {
                    "chem_comp": {"id": name, "formula_weight": mass},
                    "rcsb_chem_comp_info": {"atom_count_heavy": count},
                }
            }
        )

    def handle(request: httpx.Request) -> httpx.Response:
        assert "atom_count_heavy" in json.loads(request.content)["query"]
        return httpx.Response(200, json={"data": {"entries": [row]}})

    service = ReceptorSearchService(tmp_settings, transport=httpx.MockTransport(handle))
    result = await service.search(ReceptorSearchRequest(query="1IEP"))
    assert result.candidates[0].cocrystal_ligands == ["ABC", "STI", "XYZ"]


async def test_reviewed_species_match_stops_before_trembl(
    tmp_settings: Settings,
) -> None:
    queries: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            queries.append(request.url.params["query"])
            rows = [{"primaryAccession": "P00519"}] if len(queries) == 3 else []
            return httpx.Response(200, json={"results": rows})
        if request.url.path.endswith("/query"):
            assert json.loads(request.content)["query"]["service"] == "text"
            return httpx.Response(204)
        assert request.url.path == "/api/prediction/P00519"
        return httpx.Response(200, json=[MODEL])

    service = ReceptorSearchService(tmp_settings, transport=httpx.MockTransport(handle))
    result = await service.search(ReceptorSearchRequest(query="Mpro"))
    assert len(queries) == 3 and queries[-1].endswith(" AND reviewed:true")
    assert result.recommended_receptor_id == AF
    assert "Removed organism filter. Verify the species." in result.warnings
    assert "Removed reviewed-only filter." not in result.warnings


def _protein(accession, name, **description):
    return {
        "primaryAccession": accession,
        "proteinDescription": {
            "recommendedName": {"fullName": {"value": name}},
            **description,
        },
    }


async def _lookup(tmp_settings, term, responses, organism_id=9606):
    queries = []

    def handle(request):
        assert request.url.path == "/uniprotkb/search"
        queries.append(request.url.params["query"])
        return httpx.Response(200, json={"results": responses[len(queries) - 1]})

    service = ReceptorSearchService(tmp_settings)
    req = ReceptorSearchRequest(query=term, organism_id=organism_id)
    result = ReceptorSearchResponse(query=term, query_type="text")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            row = await service._uniprot(client, req, result)
    finally:
        await service.aclose()
    return row.get("primaryAccession"), result.warnings, queries


@pytest.mark.parametrize("prefix", ["", "human "])
async def test_prefer_receptor_over_substrate(tmp_settings, prefix):
    name = "Epidermal growth factor receptor"
    rows = [
        _protein("Q12929", name + " kinase substrate 8"),
        _protein("P00533", name),
    ]
    for row in rows:
        row["organism"] = {"scientificName": "Homo sapiens", "commonName": "Human"}
    term = prefix + name.lower()
    accession, warnings, queries = await _lookup(
        tmp_settings, term, [[], rows] if prefix else [rows]
    )
    if prefix:
        assert queries == [
            f'protein_name:"{term}" AND organism_id:9606 AND reviewed:true',
            f"({term}) AND organism_id:9606 AND reviewed:true",
        ]
    assert accession == "P00533" and not warnings


async def test_hyphenated_short_name(tmp_settings):
    target = _protein("P35354", "Prostaglandin G/H synthase 2")
    target["proteinDescription"]["recommendedName"]["shortNames"] = [{"value": "COX-2"}]
    rows = [_protein("P00403", "Cytochrome c oxidase subunit 2"), target]
    assert await _lookup(tmp_settings, "COX-2", [rows]) == (
        "P35354",
        [],
        [
            '(gene_exact:COX2 OR protein_name:"COX-2") AND organism_id:9606 AND reviewed:true'
        ],
    )


async def test_comment_hits_do_not_block_species_fallback(tmp_settings):
    term = "Xyz-9 main protease"
    humans = [
        _protein("P57764", "Gasdermin-D"),
        _protein("Q9NXH9", "tRNA dimethyltransferase"),
        _protein("Q12929", "Domain protease inhibitor"),
    ]
    virus = _protein(
        "P0DTC1",
        "Replicase polyprotein 1a",
        contains=[{"recommendedName": {"fullName": {"value": "Main protease"}}}],
    )
    virus["organism"] = {"synonyms": ["Xyz-9"]}
    assert await _lookup(tmp_settings, term, [[], humans, [], [*humans, virus]]) == (
        "P0DTC1",
        ["Removed organism filter. Verify the species."],
        [
            f'protein_name:"{term}" AND organism_id:9606 AND reviewed:true',
            f"({term}) AND organism_id:9606 AND reviewed:true",
            f'protein_name:"{term}" AND reviewed:true',
            f"({term}) AND reviewed:true",
        ],
    )


async def test_reviewed_tokens_before_unreviewed_phrase(tmp_settings):
    rows = [_protein("Q9Y2G2", "CARD8"), _protein("P03366", "Protease")]
    assert await _lookup(tmp_settings, "HIV-1 protease", [[], rows], None) == (
        "P03366",
        [],
        [
            'protein_name:"HIV-1 protease" AND reviewed:true',
            "(HIV-1 protease) AND reviewed:true",
        ],
    )


async def test_sanitized_fallback_and_last_warning(tmp_settings):
    term = "(-Xyz-9): +protease* OR [test]!"
    accession, warnings, queries = await _lookup(
        tmp_settings, term, [[], [], [], [], [], [{"primaryAccession": "P03366"}]]
    )
    assert accession == "P03366"
    assert warnings == [
        "Removed organism and reviewed-only filters. Verify the species."
    ]
    assert queries[1] == "(Xyz-9 protease test) AND organism_id:9606 AND reviewed:true"
    assert queries[4] == f'protein_name:"{term}" AND organism_id:9606'
    assert queries[5] == "(Xyz-9 protease test)"


async def test_gene_synonym_and_stable_tie(tmp_settings):
    genes = [{"synonyms": [{"value": "MPro"}]}]
    rows = [
        _protein("Q12929", "Mpro partner"),
        {"primaryAccession": "P0DTC1", "genes": genes},
        {"primaryAccession": "P0DTD1", "genes": genes},
    ]
    accession, _, _ = await _lookup(tmp_settings, "Mpro", [rows])
    assert accession == "P0DTC1"


async def test_species_tokens_accept_chain_and_other_names(tmp_settings):
    for field in ("alternativeNames", "submissionNames", "contains"):
        name = {"fullName": {"value": "Main protease"}}
        group = {"recommendedName": name} if field == "contains" else name
        target = _protein("P0DTC1", "Polyprotein", **{field: [group]})
        target["organism"] = {"synonyms": ["SARS-CoV-2"]}
        rows = [_protein("Q12929", "Domain protease inhibitor"), target]
        accession, warnings, queries = await _lookup(
            tmp_settings, "SARS-CoV-2 main protease", [[], rows], 2697049
        )
        assert accession == "P0DTC1" and not warnings and len(queries) == 2


async def test_unrestricted_phrase_fallback_order(tmp_settings):
    assert await _lookup(tmp_settings, "HIV-1 protease", [[], [], [], []], None) == (
        None,
        [],
        [
            'protein_name:"HIV-1 protease" AND reviewed:true',
            "(HIV-1 protease) AND reviewed:true",
            'protein_name:"HIV-1 protease"',
            "(HIV-1 protease)",
        ],
    )


async def test_gene_fallback_order(tmp_settings):
    expression = '(gene_exact:Mpro OR protein_name:"Mpro")'
    assert await _lookup(tmp_settings, "Mpro", [[], [], [], []]) == (
        None,
        [],
        [
            expression + " AND organism_id:9606 AND reviewed:true",
            expression + " AND organism_id:9606",
            expression + " AND reviewed:true",
            expression,
        ],
    )


async def test_non_human_organism_in_query_relaxes_default_human_filter(tmp_settings):
    virus = _protein("P03366", "Protease")
    virus["organism"] = {"synonyms": ["HIV-1"]}
    human_homolog = _protein("Q5VVQ6", "Ubiquitin thioesterase OTU1")
    human_homolog["proteinDescription"]["alternativeNames"] = [
        {"fullName": {"value": "HIV-1-induced protease 7"}}
    ]
    human_homolog["organism"] = {"scientificName": "Homo sapiens"}

    # Even with default organism_id=9606, viral P03366 beats human Q5VVQ6.
    accession, warnings, queries = await _lookup(
        tmp_settings, "HIV-1 protease", [[], [human_homolog, virus]]
    )
    assert accession == "P03366"
    assert warnings == [
        "Query mentions a non-human organism; ignored default human organism_id=9606."
    ]
    assert len(queries) == 2
    assert all("organism_id:9606" not in q for q in queries)
    assert queries[-1] == "(HIV-1 protease) AND reviewed:true"

    # Explicit organism_id=None also ranks viral P03366 above human Q5VVQ6 via organism hit bonus.
    accession_none, warnings_none, _ = await _lookup(
        tmp_settings, "HIV-1 protease", [[], [human_homolog, virus]], organism_id=None
    )
    assert accession_none == "P03366" and not warnings_none

    # Non-human broad+reviewed rejects partial human comment hits and falls back to unreviewed viral hit.
    partial_human = _protein("Q12929", "Domain protease inhibitor")
    partial_human["organism"] = {"scientificName": "Homo sapiens"}
    unreviewed_virus = _protein("P0DTC1", "Main protease")
    unreviewed_virus["organism"] = {"synonyms": ["SARS-CoV-2"]}
    acc_sars, warn_sars, q_sars = await _lookup(
        tmp_settings,
        "SARS-CoV-2 main protease",
        [[], [partial_human], [], [unreviewed_virus]],
    )
    assert acc_sars == "P0DTC1"
    assert (
        "Query mentions a non-human organism; ignored default human organism_id=9606."
        in warn_sars
    )
    assert "Removed reviewed-only filter." in warn_sars
    assert len(q_sars) == 4


async def test_explicit_human_single_gene_and_non_default_organism_preserved(
    tmp_settings,
):
    # Single-word human HGNC gene symbol "SARS" must keep organism_id=9606.
    sars_gene = _protein("P49591", "Serine--tRNA ligase, cytoplasmic")
    sars_gene["genes"] = [{"geneName": {"value": "SARS"}}]
    sars_gene["organism"] = {"scientificName": "Homo sapiens"}
    acc_sars, warn_sars, q_sars = await _lookup(tmp_settings, "SARS", [[sars_gene]])
    assert acc_sars == "P49591" and not warn_sars
    assert q_sars == [
        '(gene_exact:SARS OR protein_name:"SARS") AND organism_id:9606 AND reviewed:true'
    ]

    # Explicit "human" / "H. sapiens" preserves organism_id=9606 even with a viral token.
    human = _protein("Q5VVQ6", "HIV-1-induced protease 7")
    human["organism"] = {"commonName": "Human"}
    accession, warnings, queries = await _lookup(
        tmp_settings, "human HIV-1-induced protease 7", [[], [human]]
    )
    assert accession == "Q5VVQ6" and not warnings
    assert all("organism_id:9606" in q for q in queries)

    human_hs = _protein("Q5VVQ6", "HIV-1-induced protease 7")
    human_hs["organism"] = {"scientificName": "Homo sapiens", "commonName": "Human"}
    acc_hs, warn_hs, q_hs = await _lookup(
        tmp_settings, "H. sapiens HIV-1-induced protease 7", [[], [human_hs]]
    )
    assert acc_hs == "Q5VVQ6" and not warn_hs
    assert all("organism_id:9606" in q for q in q_hs)

    # Explicit non-default organism_id (mouse=10090) is preserved.
    mouse = _protein("Q01279", "Epidermal growth factor receptor")
    mouse["genes"] = [{"geneName": {"value": "Egfr"}}]
    mouse["organism"] = {"commonName": "Mouse"}
    accession_m, warnings_m, queries_m = await _lookup(
        tmp_settings, "mouse EGFR", [[], [mouse]], organism_id=10090
    )
    assert accession_m == "Q01279" and not warnings_m
    assert all("organism_id:10090" in q for q in queries_m)


async def test_two_token_unknown_species_query_rejects_partial_human_hit(tmp_settings):
    human = _protein("Q12929", "Domain protease inhibitor")
    human["organism"] = {"commonName": "Human"}
    other = _protein("P99999", "Protease")
    other["organism"] = {"synonyms": ["T4-phage"]}
    accession, warnings, queries = await _lookup(
        tmp_settings, "T4-phage protease", [[], [human], [], [human, other]]
    )
    assert accession == "P99999"
    assert warnings == ["Removed organism filter. Verify the species."]
    assert len(queries) == 4 and queries[-1] == "(T4-phage protease) AND reviewed:true"


async def test_organism_alone_cannot_match_species_tokens(tmp_settings):
    row = _protein("Q12929", "Unrelated protein")
    row["organism"] = {"scientificName": "Homo sapiens"}
    accession, _, queries = await _lookup(
        tmp_settings, "Homo sapiens", [[], [row], [], [], [], []]
    )
    assert accession is None and len(queries) == 6


async def test_primary_gene_beats_exact_synonym_and_protein(tmp_settings):
    synonym = _protein("Q12929", "EGFR")
    synonym["genes"] = [{"synonyms": [{"value": "EGFR"}]}]
    primary = _protein("P00533", "Epidermal growth factor receptor")
    primary["genes"] = [{"geneName": {"value": "EGFR"}}]
    accession, _, _ = await _lookup(tmp_settings, "egfr", [[synonym, primary]])
    assert accession == "P00533"


async def test_single_character_tokens_match_species(tmp_settings):
    rows = [_protein("P14416", "D(2) dopamine receptor")]
    assert await _lookup(tmp_settings, "D 2", [[], rows, [], [], [], []]) == (
        "P14416",
        [],
        [
            'protein_name:"D 2" AND organism_id:9606 AND reviewed:true',
            "(D 2) AND organism_id:9606 AND reviewed:true",
        ],
    )


async def test_submission_name_ranking(tmp_settings):
    name = "Epidermal growth factor receptor"
    rows = [
        {
            "primaryAccession": accession,
            "proteinDescription": {"submissionNames": [{"fullName": {"value": value}}]},
        }
        for accession, value in [("Q12929", name + " substrate"), ("P00533", name)]
    ]
    # Both rows have an exact name, but only the receptor has an exact submitted name.
    rows[0]["proteinDescription"]["alternativeNames"] = [{"fullName": {"value": name}}]
    accession, warnings, _ = await _lookup(tmp_settings, name, [[], [], [], [], rows])
    assert accession == "P00533" and warnings == ["Removed reviewed-only filter."]
    accession, _, _ = await _lookup(
        tmp_settings, "human " + name, [[], [], [], [], rows]
    )
    assert accession == "P00533"
    recommended = _protein("P00519", name)
    accession, _, _ = await _lookup(tmp_settings, name, [[*rows, recommended]])
    assert accession == "P00519"


async def test_punctuation_and_organism_common_name(tmp_settings):
    target = _protein("P00533", "Epidermal growth factor receptor")
    target["genes"] = [{"geneName": {"value": "EGFR"}}]
    target["organism"] = {"commonName": "Human"}
    accession, warnings, queries = await _lookup(
        tmp_settings, "EGFR, human", [[], [target], [], [], [], []]
    )
    assert accession == "P00533" and not warnings
    assert queries[1] == "(EGFR human) AND organism_id:9606 AND reviewed:true"


async def test_no_empty_token_query(tmp_settings):
    assert await _lookup(tmp_settings, '""', []) == (None, [], [])
    accession, warnings, queries = await _lookup(tmp_settings, "---", [[], [], []])
    assert accession is None and not warnings
    assert len(queries) == 3 and all(
        q.startswith('protein_name:"---"') for q in queries
    )


async def test_http_204_empty_responses_do_not_raise_keyerror(tmp_settings):
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    service = ReceptorSearchService(tmp_settings, transport=httpx.MockTransport(handle))
    try:
        res_text = await service.search(
            ReceptorSearchRequest(query="nonexistent protein", include_alphafold=False)
        )
        assert res_text.candidates == []
        res_pdb = await service.search(
            ReceptorSearchRequest(query="1IEP", include_alphafold=False)
        )
        assert res_pdb.candidates == []
    finally:
        await service.aclose()


async def test_hyphenated_greek_protein_query_gsk3beta(tmp_settings):
    gsk3b = _protein("P49841", "Glycogen synthase kinase-3 beta")
    gsk3b["genes"] = [{"geneName": {"value": "GSK3B"}}]
    gsk3b["proteinDescription"]["recommendedName"]["shortNames"] = [
        {"value": "GSK-3 beta"}
    ]
    gsk3a = _protein("P49840", "Glycogen synthase kinase-3 alpha")
    gsk3a["genes"] = [{"geneName": {"value": "GSK3A"}}]
    gsk3a["proteinDescription"]["recommendedName"]["shortNames"] = [
        {"value": "GSK-3 alpha"}
    ]

    # Positive: broad reviewed hit matches GSK3B and rejects GSK3A
    accession, warnings, queries = await _lookup(
        tmp_settings, "GSK-3beta", [[], [gsk3a, gsk3b]]
    )
    assert accession == "P49841" and not warnings
    assert "GSK3B" in queries[1]

    # Negative: only GSK3A returned on broad reviewed attempt -> must NOT match GSK3A
    acc_neg, _, _ = await _lookup(
        tmp_settings, "GSK-3beta", [[], [gsk3a], [], [], [], []]
    )
    assert acc_neg is None


async def test_gsk3beta_attempt1_beats_interacting_partners_and_keeps_explicit_partner_query(
    tmp_settings,
):
    from app.receptor_search import _search_tokens, _token_pattern, _uniprot_score

    ninein = _protein("Q8N4C6", "Ninein")
    ninein["genes"] = [{"geneName": {"value": "NIN"}}]
    ninein["proteinDescription"]["alternativeNames"] = [
        {"fullName": {"value": "GSK-3beta-interacting protein"}}
    ]
    gskip = _protein("Q9P0R6", "GSK3B-interacting protein")
    gskip["genes"] = [{"geneName": {"value": "GSKIP"}}]
    gskip["proteinDescription"]["alternativeNames"] = [
        {"fullName": {"value": "GSK3beta interaction protein"}}
    ]
    gsk3b = _protein("P49841", "Glycogen synthase kinase-3 beta")
    gsk3b["genes"] = [{"geneName": {"value": "GSK3B"}}]
    gsk3b["proteinDescription"]["recommendedName"]["shortNames"] = [
        {"value": "GSK-3 beta"}
    ]

    # Positive: Attempt 1 expands to gene_exact:GSK3B + spaced alias and ranks GSK3B above Ninein & GSKIP
    accession, warnings, queries = await _lookup(
        tmp_settings, "GSK-3beta", [[ninein, gskip, gsk3b]]
    )
    assert accession == "P49841" and not warnings
    assert queries == [
        (
            '(gene_exact:GSK3B OR protein_name:"GSK-3beta" OR protein_name:"GSK-3 beta")'
            " AND organism_id:9606 AND reviewed:true"
        )
    ]

    # Partner penalty applies to both Ninein ("interacting protein") and GSKIP ("interaction protein")
    gsk_patterns = [_token_pattern(t) for t in _search_tokens("GSK-3beta")]
    gsk3b_no_genes = _protein("P49841", "Glycogen synthase kinase-3 beta")
    gsk3b_no_genes["proteinDescription"]["recommendedName"]["shortNames"] = [
        {"value": "GSK-3 beta"}
    ]
    score_target = _uniprot_score(gsk3b_no_genes, "gsk-3beta", gsk_patterns, False)
    score_ninein = _uniprot_score(ninein, "gsk-3beta", gsk_patterns, False)
    score_gskip = _uniprot_score(gskip, "gsk-3beta", gsk_patterns, False)
    assert (
        score_target is not None
        and score_ninein is not None
        and score_gskip is not None
    )
    assert score_target > score_ninein and score_target > score_gskip
    assert score_ninein[1] < 0 and score_gskip[1] < 0

    # Negative: explicit partner query must NOT penalize Ninein or GSKIP
    partner_query = "GSK-3beta interacting protein"
    partner_patterns = [_token_pattern(t) for t in _search_tokens(partner_query)]
    score_ninein_explicit = _uniprot_score(
        ninein, partner_query.casefold(), partner_patterns, False
    )
    assert score_ninein_explicit is not None
    assert score_ninein_explicit[1] > 0
    acc_partner, _, _ = await _lookup(tmp_settings, partner_query, [[gsk3b, ninein]])
    assert acc_partner == "Q8N4C6"

    # Positive: hyphenated prefix-num token (CDK-2) expands Attempt 1 with gene_exact:CDK2
    cdk2 = _protein("P24941", "Cyclin-dependent kinase 2")
    cdk2["genes"] = [{"geneName": {"value": "CDK2"}}]
    acc_cdk2, _, q_cdk2 = await _lookup(tmp_settings, "CDK-2", [[cdk2]])
    assert acc_cdk2 == "P24941"
    assert q_cdk2 == [
        '(gene_exact:CDK2 OR protein_name:"CDK-2") AND organism_id:9606 AND reviewed:true'
    ]


async def test_gpcr_crystallization_additive_clr_excluded_from_search_ligands(
    tmp_settings: Settings,
) -> None:
    row: dict[str, Any] = entry("2RH1")
    row["nonpolymer_entities"] = [
        {
            "nonpolymer_comp": {
                "chem_comp": {"id": name, "formula_weight": 380},
                "rcsb_chem_comp_info": {"atom_count_heavy": 25},
            }
        }
        for name in ("CLR", "OLC", "DDM", "CAU")
    ]
    service = ReceptorSearchService(
        tmp_settings,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"data": {"entries": [row]}})
        ),
    )
    try:
        res = await service.search(ReceptorSearchRequest(query="2RH1"))
        assert res.candidates[0].cocrystal_ligands == ["CAU"]
    finally:
        await service.aclose()
