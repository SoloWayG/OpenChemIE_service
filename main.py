import asyncio
import logging
import math
import os
import re
import tempfile
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from typing import Annotated, Any, TypeVar

import httpx
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from utils import _clean_molecule_data, _clean_reaction_entities

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None  # type: ignore[assignment]

try:
    from molscribe import MolScribe
except ImportError:
    MolScribe = None  # type: ignore[assignment]

try:
    from openchemie import OpenChemIE
except ImportError:
    OpenChemIE = None  # type: ignore[assignment]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_DOCKING_PROXY_TIMEOUT = 210.0
DEFAULT_OPENCHEMIE_DEVICE = "auto"
PUBLAYNET_HF_REPO = "layoutparser/efficientdet"
PUBLAYNET_HF_FILENAME = (
    "PubLayNet/tf_efficientdet_d1/publaynet-tf_efficientdet_d1.pth.tar"
)
_CUDA_DEVICE_RE = re.compile(r"^cuda(?::([0-9]+))?$")

molscribe_model: Any = None
openchemie_model: Any = None
active_device: str | None = None


def _is_cuda_available() -> bool:
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        logger.warning("Failed to probe torch.cuda.is_available()", exc_info=True)
        return False


def _resolve_device() -> str:
    raw = os.getenv("OPENCHEMIE_DEVICE", DEFAULT_OPENCHEMIE_DEVICE).strip().lower()
    if not raw:
        raw = DEFAULT_OPENCHEMIE_DEVICE

    if raw == "cpu":
        return "cpu"

    cuda_available = _is_cuda_available()
    if raw == "auto":
        return "cuda" if cuda_available else "cpu"

    match = _CUDA_DEVICE_RE.fullmatch(raw)
    if match is not None:
        if not cuda_available:
            logger.warning(
                "OPENCHEMIE_DEVICE=%r requested, but CUDA is unavailable; "
                "falling back to cpu",
                raw,
            )
            return "cpu"
        index_str = match.group(1)
        if index_str is not None:
            index = int(index_str)
            if torch is not None:
                try:
                    count = int(torch.cuda.device_count())
                except Exception:
                    logger.warning(
                        "Failed to query torch.cuda.device_count()", exc_info=True
                    )
                    count = 0
                if count <= 0:
                    logger.warning(
                        "OPENCHEMIE_DEVICE=%r requested, but no CUDA devices "
                        "were reported; falling back to cpu",
                        raw,
                    )
                    return "cpu"
                if index >= count:
                    logger.warning(
                        "OPENCHEMIE_DEVICE=%r out of range (device_count=%d); "
                        "falling back to cuda",
                        raw,
                        count,
                    )
                    return "cuda"
            return f"cuda:{index}"
        return "cuda"

    logger.warning(
        "Invalid OPENCHEMIE_DEVICE=%r; falling back to %s",
        raw,
        DEFAULT_OPENCHEMIE_DEVICE,
    )
    return "cuda" if cuda_available else "cpu"


def _to_torch_device(device_str: str) -> Any:
    if torch is not None:
        return torch.device(device_str)
    return device_str


def _maybe_empty_cuda_cache() -> None:
    if (
        active_device
        and active_device.startswith("cuda")
        and torch is not None
        and _is_cuda_available()
    ):
        with suppress(Exception):
            torch.cuda.empty_cache()


def load_models() -> None:
    """Load MolScribe and OpenChemIE OCR models into module globals."""
    global molscribe_model, openchemie_model, active_device

    if hf_hub_download is None:
        from huggingface_hub import hf_hub_download as _hf_hub_download
    else:
        _hf_hub_download = hf_hub_download

    if MolScribe is None:
        from molscribe import MolScribe as _MolScribe
    else:
        _MolScribe = MolScribe

    if OpenChemIE is None:
        from openchemie import OpenChemIE as _OpenChemIE
    else:
        _OpenChemIE = OpenChemIE

    device_str = _resolve_device()
    device_obj = _to_torch_device(device_str)
    logger.info(
        "Loading OpenChemIE/MolScribe models on device=%s (cuda_available=%s)",
        device_str,
        _is_cuda_available(),
    )
    molscribe_ckpt_path = _hf_hub_download(
        repo_id="yujieq/MolScribe",
        filename="swin_base_char_aux_1m.pth",
    )
    molscribe_model = _MolScribe(molscribe_ckpt_path, device=device_obj)
    openchemie_model = _OpenChemIE(device=device_obj)
    # Reuse the already loaded MolScribe checkpoint to avoid a duplicate GPU/RAM copy.
    if (
        hasattr(openchemie_model, "_molscribe")
        and getattr(openchemie_model, "_molscribe", None) is None
    ):
        openchemie_model._molscribe = molscribe_model
    # LayoutParser's default PubLayNet Dropbox URL returns HTML instead of weights;
    # pre-initialize pdfparser from the official HuggingFace mirror.
    init_pdfparser = getattr(openchemie_model, "init_pdfparser", None)
    if callable(init_pdfparser):
        try:
            pdfparser_ckpt_path = _hf_hub_download(
                repo_id=PUBLAYNET_HF_REPO,
                filename=PUBLAYNET_HF_FILENAME,
            )
            init_pdfparser(ckpt_path=pdfparser_ckpt_path)
        except Exception:
            logger.warning(
                "Failed to pre-initialize PubLayNet PDF parser from HuggingFace",
                exc_info=True,
            )
    active_device = device_str


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    load_models()
    yield


app = FastAPI(lifespan=lifespan)


def _get_docking_service_url() -> str:
    return os.getenv("DOCKING_SERVICE_URL", "").strip()


def _get_docking_proxy_timeout() -> float:
    raw = os.getenv("DOCKING_PROXY_TIMEOUT", "").strip()
    if not raw:
        return DEFAULT_DOCKING_PROXY_TIMEOUT
    try:
        timeout = float(raw)
    except ValueError:
        logger.warning(
            "Invalid DOCKING_PROXY_TIMEOUT=%r; falling back to %.1fs",
            raw,
            DEFAULT_DOCKING_PROXY_TIMEOUT,
        )
        return DEFAULT_DOCKING_PROXY_TIMEOUT
    if not math.isfinite(timeout) or timeout <= 0:
        logger.warning(
            "Non-positive DOCKING_PROXY_TIMEOUT=%r; falling back to %.1fs",
            raw,
            DEFAULT_DOCKING_PROXY_TIMEOUT,
        )
        return DEFAULT_DOCKING_PROXY_TIMEOUT
    return timeout


_ocr_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr")
_T = TypeVar("_T")


async def _infer(method: Callable[[Any], _T], argument: Any) -> _T:
    def _run_and_release() -> _T:
        try:
            return method(argument)
        finally:
            _maybe_empty_cuda_cache()

    concurrent_future = _ocr_worker.submit(_run_and_release)
    loop_future = asyncio.wrap_future(concurrent_future)
    try:
        return await asyncio.shield(loop_future)
    except asyncio.CancelledError:
        # Cancel queued jobs immediately; if already running, wait for the worker
        # thread to finish so temp PDFs stay intact and CUDA cache is released.
        if not concurrent_future.cancel():
            while not loop_future.done():
                try:
                    await asyncio.shield(loop_future)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        raise


@app.get("/")
def index() -> dict[str, str]:
    return {"response": "Chemical tools"}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "openchemie_ocr",
        "models_loaded": bool(molscribe_model and openchemie_model),
        "device": active_device,
        "cuda_available": _is_cuda_available(),
        "docking_proxy_configured": bool(_get_docking_service_url()),
    }


@app.post("/extract_reactions_from_pdf/")
async def extract_reactions_from_pdf(
    pdf_file: Annotated[UploadFile, File(...)],
) -> JSONResponse:
    """Extracts reactions from a PDF file."""
    try:
        if not pdf_file.filename or not pdf_file.filename.lower().endswith(".pdf"):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Invalid file type",
                    "data": None,
                    "error": "File must be a PDF",
                },
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await pdf_file.read())
            tmp_path = tmp.name

        try:
            figure_results = await _infer(
                openchemie_model.extract_reactions_from_figures_in_pdf, tmp_path
            )
            for figure in figure_results:
                for reaction in figure.get("reactions", []):
                    _clean_reaction_entities(reaction.get("reactants", []))
                    _clean_reaction_entities(reaction.get("conditions", []))
                    _clean_reaction_entities(reaction.get("products", []))
                figure.pop("figure", None)
            figure_results = [
                figure
                for figure in figure_results
                if len(figure.get("reactions", [])) > 0
            ]
        finally:
            with suppress(OSError):
                os.unlink(tmp_path)

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": f"Extracted {len(figure_results)} figure(s) with reactions",
                "data": figure_results,
                "error": None,
            },
        )
    except Exception as exc:
        logger.exception("Error extracting reactions from PDF")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to extract reactions from PDF",
                "data": None,
                "error": str(exc),
            },
        )


@app.post("/extract_reactions_from_figure/")
async def extract_reactions_from_figure(
    image: Annotated[UploadFile, File(...)],
) -> JSONResponse:
    """Extracts reactions from an image file."""
    try:
        contents = await image.read()
        image_array = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if image_array is None:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Failed to decode image",
                    "data": None,
                    "error": "Invalid image format or corrupted file",
                },
            )

        figure_results = await _infer(
            openchemie_model.extract_reactions_from_figures, [image_array]
        )
        for figure in figure_results:
            for reaction in figure.get("reactions", []):
                _clean_reaction_entities(reaction.get("reactants", []))
                _clean_reaction_entities(reaction.get("conditions", []))
                _clean_reaction_entities(reaction.get("products", []))
            figure.pop("figure", None)
        figure_results = [
            figure for figure in figure_results if len(figure.get("reactions", [])) > 0
        ]

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": f"Extracted {len(figure_results)} figure(s) with reactions",
                "data": figure_results,
                "error": None,
            },
        )
    except Exception as exc:
        logger.exception("Error extracting reactions from figure")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to extract reactions from figure",
                "data": None,
                "error": str(exc),
            },
        )


@app.post("/extract_molecules_from_pdf/")
async def extract_molecules_from_pdf(
    pdf_file: Annotated[UploadFile, File(...)],
) -> JSONResponse:
    """Extracts molecules with identifiers from a PDF file."""
    try:
        if not pdf_file.filename or not pdf_file.filename.lower().endswith(".pdf"):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Invalid file type",
                    "data": None,
                    "error": "File must be a PDF",
                },
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await pdf_file.read())
            tmp_path = tmp.name

        try:
            figure_results = await _infer(
                openchemie_model.extract_molecule_corefs_from_figures_in_pdf, tmp_path
            )
            for figure in figure_results:
                figure["bboxes"] = [
                    _clean_molecule_data(bbox, False)
                    for bbox in figure.get("bboxes", [])
                ]
        finally:
            with suppress(OSError):
                os.unlink(tmp_path)

        total_molecules = sum(
            len(figure.get("bboxes", [])) for figure in figure_results
        )
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": f"Extracted {total_molecules} molecule(s) from {len(figure_results)} figure(s)",
                "data": figure_results,
                "error": None,
            },
        )
    except Exception as exc:
        logger.exception("Error extracting molecules from PDF")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to extract molecules from PDF",
                "data": None,
                "error": str(exc),
            },
        )


@app.post("/extract_molecules_from_figure/")
async def extract_molecules_from_figure(
    image: Annotated[UploadFile, File(...)],
) -> JSONResponse:
    """Extracts molecules with identifiers from an image file."""
    try:
        contents = await image.read()
        image_array = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
        if image_array is None:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Failed to decode image",
                    "data": None,
                    "error": "Invalid image format or corrupted file",
                },
            )

        figure_results = await _infer(
            openchemie_model.extract_molecule_corefs_from_figures, [image_array]
        )
        for figure in figure_results:
            figure["bboxes"] = [
                _clean_molecule_data(bbox, False) for bbox in figure.get("bboxes", [])
            ]

        total_molecules = sum(
            len(figure.get("bboxes", [])) for figure in figure_results
        )
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": f"Extracted {total_molecules} molecule(s) from {len(figure_results)} figure(s)",
                "data": figure_results,
                "error": None,
            },
        )
    except Exception as exc:
        logger.exception("Error extracting molecules from figure")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to extract molecules from figure",
                "data": None,
                "error": str(exc),
            },
        )


@app.post("/convert_image_to_smiles/")
async def convert_image_to_smiles(
    image_file: Annotated[UploadFile, File(...)],
) -> JSONResponse:
    """Convert image to SMILES."""
    try:
        if not image_file.content_type or not image_file.content_type.startswith(
            "image/"
        ):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Invalid file type",
                    "data": None,
                    "error": "File must be an image",
                },
            )

        contents = await image_file.read()
        image_array = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)

        if image_array is None:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Failed to decode image",
                    "data": None,
                    "error": "Invalid image format or corrupted file",
                },
            )

        output = await _infer(molscribe_model.predict_image, image_array)
        smiles = output.get("smiles", "")

        if not smiles:
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "message": "No SMILES string could be extracted from the image",
                    "data": None,
                    "error": "Could not recognize molecule in image",
                },
            )

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "message": "Successfully converted image to SMILES",
                "data": smiles,
                "error": None,
            },
        )
    except Exception as exc:
        logger.exception("Error converting image to SMILES")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to convert image to SMILES",
                "data": None,
                "error": str(exc),
            },
        )


@app.post("/docking/")
async def docking(
    request: Request,
    smiles: str | None = None,
    pdb_id: str | None = None,
) -> JSONResponse:
    """Reverse-proxy docking requests to standalone docking_service."""
    upstream_base = _get_docking_service_url()
    if not upstream_base:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "message": (
                    "Docking has been extracted to standalone docking_service; "
                    "configure DOCKING_SERVICE_URL or call docking_service directly."
                ),
                "data": None,
                "error": "DOCKING_SERVICE_URL is not configured",
                "error_code": "docking_service_unconfigured",
            },
        )

    target_url = f"{upstream_base.rstrip('/')}/docking/"
    query_params: list[tuple[str, str]] = list(request.query_params.multi_items())
    if smiles is not None and not any(k == "smiles" for k, _ in query_params):
        query_params.append(("smiles", smiles))
    if pdb_id is not None and not any(k == "pdb_id" for k, _ in query_params):
        query_params.append(("pdb_id", pdb_id))

    raw_body = await request.body()
    headers: dict[str, str] = {}
    if raw_body:
        headers["content-type"] = request.headers.get(
            "content-type", "application/json"
        )

    timeout = _get_docking_proxy_timeout()
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            upstream_response = await client.post(
                target_url,
                params=query_params or None,
                content=raw_body or None,
                headers=headers or None,
            )
    except httpx.TimeoutException as exc:
        logger.warning("Docking proxy request to %s timed out: %s", target_url, exc)
        return JSONResponse(
            status_code=504,
            content={
                "success": False,
                "message": "Docking service request timed out",
                "data": None,
                "error": str(exc) or "Upstream docking service timed out",
                "error_code": "docking_proxy_timeout",
            },
        )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        logger.warning("Docking proxy request to %s failed: %s", target_url, exc)
        return JSONResponse(
            status_code=502,
            content={
                "success": False,
                "message": "Failed to reach docking service",
                "data": None,
                "error": str(exc) or "Upstream docking service error",
                "error_code": "docking_proxy_error",
            },
        )

    try:
        payload = upstream_response.json()
    except ValueError:
        logger.warning(
            "Docking service returned non-JSON response (status=%s)",
            upstream_response.status_code,
        )
        return JSONResponse(
            status_code=502,
            content={
                "success": False,
                "message": "Docking service returned an invalid non-JSON response",
                "data": None,
                "error": upstream_response.text[:500] or "Non-JSON upstream response",
                "error_code": "docking_proxy_error",
            },
        )

    return JSONResponse(status_code=upstream_response.status_code, content=payload)
