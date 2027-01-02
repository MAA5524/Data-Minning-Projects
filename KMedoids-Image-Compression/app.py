"""FastAPI backend for K-Medoids (PAM & CLARA) Image Compression Studio."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.image_io import (
    DEFAULT_SAMPLE_NAME,
    array_to_data_url,
    list_sample_images,
    load_image_from_bytes,
    load_image_from_path,
    reconstruct_image,
    resolve_sample_path,
)
from src.kmedoids import ClaraKMedoids
from src.metrics import compute_all_metrics

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "sample_images"
STATIC_DIR = BASE_DIR / "static"

SLIDE_37_KS = [10, 8, 6, 4, 2]
DEFAULT_MAX_DIMENSION = 600

app = FastAPI(
    title="K-Medoids Image Compression Studio",
    description=(
        "Pure NumPy PAM & CLARA K-Medoids Color Quantization / Segmentation "
        "(Chapter 8, Han, Pei, Tong)."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _parse_int(value: Any, default: int, minimum: int, maximum: int, name: str) -> int:
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer for '{name}': {value!r}") from exc
    if parsed < minimum or parsed > maximum:
        raise HTTPException(
            status_code=400,
            detail=f"Parameter '{name}' must be between {minimum} and {maximum}, got {parsed}.",
        )
    return parsed


def _parse_optional_seed(value: Any, default: int = 42) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer for 'random_seed': {value!r}") from exc


def _parse_max_dimension(value: Any) -> int | None:
    if value is None or value == "":
        return DEFAULT_MAX_DIMENSION
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer for 'max_dimension': {value!r}") from exc
    if parsed <= 0:
        return None
    return min(parsed, 2048)


def _parse_metric(value: Any) -> str:
    if value is None or value == "":
        return "euclidean"
    metric = str(value).strip().lower()
    if metric in ("euclidean", "l2"):
        return "euclidean"
    if metric in ("manhattan", "l1"):
        return "manhattan"
    raise HTTPException(
        status_code=400,
        detail=f"Unsupported metric {value!r}. Choose 'euclidean' or 'manhattan'.",
    )


async def _extract_request_params(request: Request) -> tuple[dict[str, Any], bytes | None, str | None]:
    """Extract parameters and optional uploaded file from either JSON or multipart form."""
    content_type = request.headers.get("content-type", "").lower()
    uploaded_bytes: bytes | None = None
    uploaded_filename: str | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        params: dict[str, Any] = {}
        for key, val in form.multi_items():
            if hasattr(val, "read"):
                data = await val.read()
                if data:
                    uploaded_bytes = data
                    uploaded_filename = getattr(val, "filename", "upload.png")
            else:
                params[key] = val
        return params, uploaded_bytes, uploaded_filename

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request JSON body must be an object.")
    return body, None, None


def _load_source_image(
    params: dict[str, Any],
    uploaded_bytes: bytes | None,
    uploaded_filename: str | None,
    max_dimension: int | None,
) -> tuple[np.ndarray, str]:
    """Load RGB image array from uploaded file or sample_name (defaulting to dandelion_ladybug.jpg)."""
    if uploaded_bytes is not None:
        try:
            image_array = load_image_from_bytes(uploaded_bytes, max_dimension=max_dimension)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode uploaded image: {exc}") from exc
        return image_array, uploaded_filename or "uploaded_image"

    sample_name = params.get("sample_name")
    if not sample_name:
        sample_name = DEFAULT_SAMPLE_NAME

    try:
        sample_path = resolve_sample_path(SAMPLES_DIR, str(sample_name))
        image_array = load_image_from_path(sample_path, max_dimension=max_dimension)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load sample image: {exc}") from exc

    return image_array, sample_path.name


def _run_compression(
    image_array: np.ndarray,
    k: int,
    metric: str,
    sample_size: int,
    n_samples: int,
    random_seed: int | None,
) -> dict[str, Any]:
    """Run CLARA K-Medoids compression on an RGB array and assemble JSON-ready result."""
    model = ClaraKMedoids(
        n_clusters=k,
        metric=metric,
        sample_size=sample_size,
        n_samples=n_samples,
        random_seed=random_seed,
    )
    result = model.fit_predict(image_array)
    compressed = reconstruct_image(result.labels, result.medoids, image_array.shape)
    metrics = compute_all_metrics(image_array, compressed, result.medoids, result.labels)

    return {
        "k": metrics["k"],
        "metric": result.metric,
        "sample_size": result.sample_size,
        "n_samples": result.n_samples,
        "iterations": result.iterations,
        "total_cost": round(result.total_cost, 2) if math.isfinite(result.total_cost) else 0.0,
        "trial_costs": result.trial_costs,
        "execution_time_ms": round(result.execution_time_ms, 2),
        "mse": metrics["mse"],
        "psnr_db": metrics["psnr_db"],
        "psnr_is_infinite": metrics["psnr_is_infinite"],
        "unique_colors": metrics["unique_colors"],
        "compression": metrics["compression"],
        "palette": metrics["palette"],
        "compressed_image": array_to_data_url(compressed),
    }


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    """Serve the single-page K-Medoids Image Compression Studio."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(index_path)


@app.get("/api/samples")
async def get_samples() -> dict[str, Any]:
    """Dynamically list all supported sample images in ./sample_images/."""
    samples = list_sample_images(SAMPLES_DIR)
    default_sample = next((s["name"] for s in samples if s["is_default"]), None)
    if default_sample is None and samples:
        default_sample = samples[0]["name"]
    return {
        "default_sample": default_sample,
        "samples": samples,
    }


@app.get("/api/samples/{filename}")
async def get_sample_image(filename: str) -> FileResponse:
    """Safely serve a raw sample image from ./sample_images/."""
    try:
        path = resolve_sample_path(SAMPLES_DIR, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path)


@app.post("/api/compress")
async def compress_image(request: Request) -> dict[str, Any]:
    """Compress a single image using pure NumPy CLARA K-Medoids for a chosen K."""
    params, uploaded_bytes, uploaded_filename = await _extract_request_params(request)

    k = _parse_int(params.get("k"), default=8, minimum=2, maximum=32, name="k")
    metric = _parse_metric(params.get("metric"))
    sample_size = _parse_int(params.get("sample_size"), default=400, minimum=50, maximum=1500, name="sample_size")
    n_samples = _parse_int(params.get("n_samples"), default=5, minimum=1, maximum=15, name="n_samples")
    random_seed = _parse_optional_seed(params.get("random_seed"), default=42)
    max_dimension = _parse_max_dimension(params.get("max_dimension"))

    image_array, source_name = _load_source_image(
        params, uploaded_bytes, uploaded_filename, max_dimension=max_dimension
    )
    payload = _run_compression(
        image_array=image_array,
        k=k,
        metric=metric,
        sample_size=sample_size,
        n_samples=n_samples,
        random_seed=random_seed,
    )
    payload["source_name"] = source_name
    payload["original_image"] = array_to_data_url(image_array)
    payload["random_seed"] = random_seed
    return payload


@app.post("/api/slide37-grid")
async def generate_slide37_grid(request: Request) -> dict[str, Any]:
    """Generate the Chapter 8 Slide 37 comparison grid: Original + K in [10, 8, 6, 4, 2]."""
    params, uploaded_bytes, uploaded_filename = await _extract_request_params(request)

    metric = _parse_metric(params.get("metric"))
    sample_size = _parse_int(params.get("sample_size"), default=400, minimum=50, maximum=1500, name="sample_size")
    n_samples = _parse_int(params.get("n_samples"), default=5, minimum=1, maximum=15, name="n_samples")
    random_seed = _parse_optional_seed(params.get("random_seed"), default=42)
    max_dimension = _parse_max_dimension(params.get("max_dimension"))

    image_array, source_name = _load_source_image(
        params, uploaded_bytes, uploaded_filename, max_dimension=max_dimension
    )
    original_url = array_to_data_url(image_array)
    height, width = image_array.shape[0], image_array.shape[1]

    results: list[dict[str, Any]] = []
    total_runtime_ms = 0.0
    for k in SLIDE_37_KS:
        entry = _run_compression(
            image_array=image_array,
            k=k,
            metric=metric,
            sample_size=sample_size,
            n_samples=n_samples,
            random_seed=random_seed,
        )
        total_runtime_ms += entry["execution_time_ms"]
        results.append(entry)

    return {
        "source_name": source_name,
        "width": width,
        "height": height,
        "metric": metric,
        "sample_size": sample_size,
        "n_samples": n_samples,
        "random_seed": random_seed,
        "original_image": original_url,
        "total_runtime_ms": round(total_runtime_ms, 2),
        "k_values": SLIDE_37_KS,
        "results": results,
    }
