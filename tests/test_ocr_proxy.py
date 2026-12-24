from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import main  # noqa: E402


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a TestClient without loading Torch/OpenChemIE weights."""
    monkeypatch.setattr(main, "molscribe_model", None)
    monkeypatch.setattr(main, "openchemie_model", None)
    monkeypatch.setattr(main, "active_device", None)
    monkeypatch.delenv("OPENCHEMIE_DEVICE", raising=False)
    monkeypatch.delenv("DOCKING_SERVICE_URL", raising=False)
    monkeypatch.delenv("DOCKING_PROXY_TIMEOUT", raising=False)
    return TestClient(main.app)


def _patch_async_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    captured_timeouts: list[Any] | None = None,
) -> None:
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        if captured_timeouts is not None:
            captured_timeouts.append(kwargs.get("timeout"))
        assert kwargs["trust_env"] is False
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(main.httpx, "AsyncClient", _factory)


def test_health_default_unconfigured(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "_is_cuda_available", lambda: False)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "service": "openchemie_ocr",
        "models_loaded": False,
        "device": None,
        "cuda_available": False,
        "docking_proxy_configured": False,
    }


def test_health_reflects_models_and_proxy_config(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "molscribe_model", object())
    monkeypatch.setattr(main, "openchemie_model", object())
    monkeypatch.setattr(main, "active_device", "cuda")
    monkeypatch.setattr(main, "_is_cuda_available", lambda: True)
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking-gpu:8000")

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "service": "openchemie_ocr",
        "models_loaded": True,
        "device": "cuda",
        "cuda_available": True,
        "docking_proxy_configured": True,
    }


@pytest.mark.parametrize(
    ("env_val", "cuda_avail", "device_count", "expected"),
    [
        (None, True, 1, "cuda"),
        (None, False, 0, "cpu"),
        ("auto", True, 1, "cuda"),
        ("auto", False, 0, "cpu"),
        ("cpu", True, 1, "cpu"),
        ("cuda", True, 1, "cuda"),
        ("cuda", False, 0, "cpu"),
        ("cuda:0", True, 1, "cuda:0"),
        ("cuda:00", True, 1, "cuda:0"),
        ("cuda:2", True, 1, "cuda"),
        ("cuda:0", True, 0, "cpu"),
        ("mps", True, 1, "cuda"),
        ("bogus", False, 0, "cpu"),
    ],
)
def test_resolve_device_variants(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str | None,
    cuda_avail: bool,
    device_count: int,
    expected: str,
) -> None:
    from types import SimpleNamespace

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda_avail,
            device_count=lambda: device_count,
            empty_cache=lambda: None,
        ),
        device=lambda s: f"torch.device({s})",
    )
    monkeypatch.setattr(main, "torch", fake_torch)
    if env_val is None:
        monkeypatch.delenv("OPENCHEMIE_DEVICE", raising=False)
    else:
        monkeypatch.setenv("OPENCHEMIE_DEVICE", env_val)

    assert main._resolve_device() == expected


def test_resolve_device_cpu_skips_cuda_probe_and_handles_missing_or_broken_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    probed = False

    def _boom() -> bool:
        nonlocal probed
        probed = True
        raise RuntimeError("driver broken")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=_boom,
            device_count=_boom,
            empty_cache=_boom,
        ),
    )
    monkeypatch.setattr(main, "torch", fake_torch)
    monkeypatch.setenv("OPENCHEMIE_DEVICE", "cpu")
    assert main._resolve_device() == "cpu"
    assert probed is False

    monkeypatch.setenv("OPENCHEMIE_DEVICE", "auto")
    assert main._resolve_device() == "cpu"
    assert probed is True

    monkeypatch.setattr(main, "torch", None)
    assert main._resolve_device() == "cpu"
    assert main._to_torch_device("cpu") == "cpu"


def test_load_models_uses_cuda_and_shares_molscribe_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    captured: dict[str, Any] = {}
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            empty_cache=lambda: None,
        ),
        device=lambda s: ("torch_device", s),
    )

    class FakeMolScribe:
        def __init__(self, ckpt_path: str, device: Any = None) -> None:
            captured["molscribe_ckpt"] = ckpt_path
            captured["molscribe_device"] = device

    class FakeOpenChemIE:
        def __init__(self, device: Any = None) -> None:
            captured["openchemie_device"] = device
            self._molscribe = None

        def init_pdfparser(self, ckpt_path: str | None = None) -> None:
            captured["pdfparser_ckpt"] = ckpt_path

    def fake_hf_download(**kw: Any) -> str:
        return f"/cache/{kw['repo_id']}/{kw['filename']}"

    monkeypatch.setattr(main, "molscribe_model", None)
    monkeypatch.setattr(main, "openchemie_model", None)
    monkeypatch.setattr(main, "active_device", None)
    monkeypatch.setattr(main, "torch", fake_torch)
    monkeypatch.setattr(main, "hf_hub_download", fake_hf_download)
    monkeypatch.setattr(main, "MolScribe", FakeMolScribe)
    monkeypatch.setattr(main, "OpenChemIE", FakeOpenChemIE)
    monkeypatch.setenv("OPENCHEMIE_DEVICE", "auto")

    main.load_models()

    assert main.active_device == "cuda"
    assert (
        captured["molscribe_ckpt"]
        == "/cache/yujieq/MolScribe/swin_base_char_aux_1m.pth"
    )
    assert captured["molscribe_device"] == ("torch_device", "cuda")
    assert captured["openchemie_device"] == ("torch_device", "cuda")
    assert captured["pdfparser_ckpt"] == (
        f"/cache/{main.PUBLAYNET_HF_REPO}/{main.PUBLAYNET_HF_FILENAME}"
    )
    assert main.openchemie_model._molscribe is main.molscribe_model


def test_infer_releases_cuda_cache_after_success_error_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading
    from types import SimpleNamespace

    cache_clears: list[int] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            empty_cache=lambda: cache_clears.append(1),
        ),
    )
    monkeypatch.setattr(main, "torch", fake_torch)
    monkeypatch.setattr(main, "active_device", "cuda")

    async def scenario() -> None:
        assert await main._infer(lambda x: x * 2, 21) == 42
        with pytest.raises(RuntimeError, match="boom"):
            await main._infer(lambda _x: (_ for _ in ()).throw(RuntimeError("boom")), 1)

        started = threading.Event()
        release = threading.Event()

        def _slow(_x: int) -> int:
            started.set()
            assert release.wait(5)
            return 99

        task = asyncio.create_task(main._infer(_slow, 1))
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        monkeypatch.setattr(main, "active_device", "cpu")
        assert await main._infer(lambda x: x + 1, 5) == 6

    asyncio.run(scenario())
    assert len(cache_clears) == 3


def test_docking_unconfigured_returns_503(client: TestClient) -> None:
    resp = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert resp.status_code == 503
    assert resp.json() == {
        "success": False,
        "message": (
            "Docking has been extracted to standalone docking_service; "
            "configure DOCKING_SERVICE_URL or call docking_service directly."
        ),
        "data": None,
        "error": "DOCKING_SERVICE_URL is not configured",
        "error_code": "docking_service_unconfigured",
    }


def test_docking_unconfigured_without_query_params_returns_503(
    client: TestClient,
) -> None:
    resp = client.post("/docking/")
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "docking_service_unconfigured"


def test_docking_proxy_forwards_query_and_json_body(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010/")
    monkeypatch.setenv("DOCKING_PROXY_TIMEOUT", "42.5")

    captured: dict[str, Any] = {}
    timeouts: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["params"] = dict(request.url.params)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        captured["content_type"] = request.headers.get("content-type")
        return httpx.Response(
            200,
            json={
                "success": True,
                "message": "Docking completed",
                "data": {"affinity": -7.4, "visualization": "PGh0bWw+PC9odG1sPg=="},
                "error": None,
            },
        )

    _patch_async_client(monkeypatch, handler, captured_timeouts=timeouts)

    resp = client.post(
        "/docking/",
        params={"smiles": "CCO", "pdb_id": "1hsg"},
        json={"exhaustiveness": 8, "num_modes": 5},
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "success": True,
        "message": "Docking completed",
        "data": {"affinity": -7.4, "visualization": "PGh0bWw+PC9odG1sPg=="},
        "error": None,
    }
    assert captured["method"] == "POST"
    assert captured["url"].startswith("http://docking.internal:8010/docking/?")
    assert captured["params"] == {"smiles": "CCO", "pdb_id": "1hsg"}
    assert captured["body"] == {"exhaustiveness": 8, "num_modes": 5}
    assert "application/json" in (captured["content_type"] or "")
    assert timeouts == [42.5]


def test_docking_proxy_forwards_query_only_without_body(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        captured["content"] = request.content
        captured["content_type"] = request.headers.get("content-type")
        return httpx.Response(
            200,
            json={
                "success": True,
                "message": "ok",
                "data": {"affinity": -5.1},
                "error": None,
            },
        )

    _patch_async_client(monkeypatch, handler)

    resp = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert resp.status_code == 200
    assert captured["params"] == {"smiles": "CCO", "pdb_id": "1hsg"}
    assert captured["content"] == b""
    assert captured["content_type"] is None


def test_docking_proxy_passes_through_upstream_422(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010")

    upstream_error = {
        "success": False,
        "message": "Invalid SMILES",
        "data": None,
        "error": "RDKit could not parse SMILES",
        "error_code": "invalid_smiles",
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=upstream_error)

    _patch_async_client(monkeypatch, handler)

    resp = client.post("/docking/", params={"smiles": "NOT_A_SMILES", "pdb_id": "1hsg"})
    assert resp.status_code == 422
    assert resp.json() == upstream_error


def test_docking_proxy_timeout_returns_504(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream timed out", request=request)

    _patch_async_client(monkeypatch, handler)

    resp = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert resp.status_code == 504
    body = resp.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error_code"] == "docking_proxy_timeout"
    assert "upstream timed out" in body["error"]


def test_docking_proxy_invalid_url_returns_502(client, monkeypatch):
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking-gpu:badport")
    response = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert response.status_code == 502
    assert response.json()["error_code"] == "docking_proxy_error"


def test_docking_proxy_connect_error_returns_502(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _patch_async_client(monkeypatch, handler)

    resp = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert resp.status_code == 502
    body = resp.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error_code"] == "docking_proxy_error"
    assert "connection refused" in body["error"]


def test_docking_proxy_invalid_non_json_upstream_returns_502(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    _patch_async_client(monkeypatch, handler)

    resp = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert resp.status_code == 502
    body = resp.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error_code"] == "docking_proxy_error"


@pytest.mark.parametrize("raw_timeout", ["not-a-number", "0", "-10", "inf", "nan"])
def test_docking_proxy_invalid_timeout_falls_back_to_default(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    raw_timeout: str,
) -> None:
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal:8010")
    monkeypatch.setenv("DOCKING_PROXY_TIMEOUT", raw_timeout)
    timeouts: list[Any] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"success": True, "message": "ok", "data": {}, "error": None},
        )

    _patch_async_client(monkeypatch, handler, captured_timeouts=timeouts)

    resp = client.post("/docking/", params={"smiles": "CCO", "pdb_id": "1hsg"})
    assert resp.status_code == 200
    assert timeouts == [main.DEFAULT_DOCKING_PROXY_TIMEOUT]


def test_ocr_routes_remain_registered() -> None:
    paths = {getattr(route, "path", None) for route in main.app.routes}
    expected = {
        "/",
        "/health",
        "/extract_reactions_from_pdf/",
        "/extract_reactions_from_figure/",
        "/extract_molecules_from_pdf/",
        "/extract_molecules_from_figure/",
        "/convert_image_to_smiles/",
        "/docking/",
    }
    assert expected.issubset(paths)


@pytest.mark.parametrize(
    "route,field,method",
    [
        (
            "extract_reactions_from_pdf",
            "pdf_file",
            "extract_reactions_from_figures_in_pdf",
        ),
        ("extract_reactions_from_figure", "image", "extract_reactions_from_figures"),
        (
            "extract_molecules_from_pdf",
            "pdf_file",
            "extract_molecule_corefs_from_figures_in_pdf",
        ),
        (
            "extract_molecules_from_figure",
            "image",
            "extract_molecule_corefs_from_figures",
        ),
        ("convert_image_to_smiles", "image_file", "predict_image"),
    ],
)
def test_ocr_keeps_event_loop_responsive(
    monkeypatch: pytest.MonkeyPatch, route: str, field: str, method: str
) -> None:
    import asyncio
    import threading
    from unittest.mock import Mock

    started = threading.Event()
    release = threading.Event()

    def predict(argument: object) -> dict[str, str] | list[object]:
        started.set()
        assert release.wait(5)
        if field == "pdf_file":
            assert isinstance(argument, str) and Path(argument).read_bytes() == b"data"
        return {"smiles": "CCO"} if method == "predict_image" else []

    monkeypatch.setattr(main, "cv2", Mock(imdecode=Mock(return_value=object())))
    model = Mock()
    setattr(model, method, predict)
    monkeypatch.setattr(
        main,
        "molscribe_model" if method == "predict_image" else "openchemie_model",
        model,
    )
    upload = (
        ("i.pdf", b"data", "application/pdf")
        if field == "pdf_file"
        else ("i.png", b"data", "image/png")
    )
    monkeypatch.setenv("DOCKING_SERVICE_URL", "http://docking.internal")

    async def scenario() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        ) as api:
            _patch_async_client(
                monkeypatch, lambda _: httpx.Response(200, json={"success": True})
            )
            task = asyncio.create_task(
                api.post(
                    f"/{route}/",
                    files={field: upload},
                )
            )
            try:
                assert await asyncio.to_thread(started.wait, 2)
                async with asyncio.timeout(2):
                    assert (await api.get("/health")).status_code == 200
                    assert (await api.post("/docking/")).status_code == 200
                assert not task.done()
            finally:
                release.set()
            assert (await task).json()["success"]
            setattr(model, method, Mock(side_effect=RuntimeError("inference failed")))
            failure = await api.post(f"/{route}/", files={field: upload})
            assert (
                failure.status_code == 500
                and failure.json()["error"] == "inference failed"
            )

    asyncio.run(scenario())
