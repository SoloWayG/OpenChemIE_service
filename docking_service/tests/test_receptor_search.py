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
