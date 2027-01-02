"""Image I/O, resizing, reconstruction, and PNG/Base64 encoding helpers."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_SAMPLE_NAME = "dandelion_ladybug.jpg"


def _pil_to_rgb_array(image: Image.Image, max_dimension: int | None = 600) -> np.ndarray:
    """Normalize orientation, convert to RGB, optionally downscale, and return uint8 array."""
    image = ImageOps.exif_transpose(image)
    if image.mode != "RGB":
        image = image.convert("RGB")

    if max_dimension is not None and max_dimension > 0:
        width, height = image.size
        longest = max(width, height)
        if longest > max_dimension:
            scale = max_dimension / float(longest)
            new_size = (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            )
            image = image.resize(new_size, Image.Resampling.LANCZOS)

    return np.asarray(image, dtype=np.uint8)


def load_image_from_path(
    path: str | Path,
    max_dimension: int | None = 600,
) -> np.ndarray:
    """Load an image file from disk as an RGB uint8 NumPy array of shape (H, W, 3)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    with Image.open(file_path) as img:
        return _pil_to_rgb_array(img, max_dimension=max_dimension)


def load_image_from_bytes(
    data: bytes,
    max_dimension: int | None = 600,
) -> np.ndarray:
    """Load an image from raw bytes as an RGB uint8 NumPy array of shape (H, W, 3)."""
    if not data:
        raise ValueError("Uploaded image data is empty.")
    with Image.open(io.BytesIO(data)) as img:
        return _pil_to_rgb_array(img, max_dimension=max_dimension)


def reconstruct_image(
    labels: np.ndarray,
    medoids: np.ndarray,
    image_shape: tuple[int, int, int],
) -> np.ndarray:
    """Reconstruct an (H, W, 3) uint8 image by mapping each pixel to its assigned medoid RGB."""
    height, width, channels = image_shape
    if channels != 3:
        raise ValueError(f"Expected RGB image with 3 channels, got {channels}.")

    labels_arr = np.asarray(labels, dtype=np.intp).reshape(-1)
    expected_pixels = height * width
    if labels_arr.size != expected_pixels:
        raise ValueError(
            f"Label count ({labels_arr.size}) does not match image pixels ({expected_pixels})."
        )

    medoids_uint8 = np.asarray(medoids, dtype=np.uint8)
    if medoids_uint8.ndim != 2 or medoids_uint8.shape[1] != 3:
        raise ValueError(f"Medoids must have shape (K, 3), got {medoids_uint8.shape}.")

    reconstructed = medoids_uint8[labels_arr].reshape((height, width, 3))
    return reconstructed


def array_to_png_bytes(image_array: np.ndarray, optimize: bool = True) -> bytes:
    """Encode an (H, W, 3) uint8 NumPy array as PNG bytes."""
    arr = np.asarray(image_array, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected image array of shape (H, W, 3), got {arr.shape}.")
    buffer = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buffer, format="PNG", optimize=optimize)
    return buffer.getvalue()


def array_to_data_url(image_array: np.ndarray, optimize: bool = True) -> str:
    """Encode an (H, W, 3) uint8 NumPy array as a Base64 PNG data URL."""
    png_bytes = array_to_png_bytes(image_array, optimize=optimize)
    encoded = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def list_sample_images(samples_dir: str | Path) -> list[dict[str, Any]]:
    """Scan a directory for supported sample images and return metadata sorted with default first."""
    directory = Path(samples_dir)
    if not directory.is_dir():
        return []

    items: list[dict[str, Any]] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file() or entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            with Image.open(entry) as img:
                width, height = img.size
            file_size_kb = round(entry.stat().st_size / 1024.0, 2)
        except OSError:
            continue

        items.append(
            {
                "name": entry.name,
                "width": width,
                "height": height,
                "file_size_kb": file_size_kb,
                "url": f"/api/samples/{entry.name}",
                "is_default": entry.name == DEFAULT_SAMPLE_NAME,
            }
        )

    items.sort(key=lambda x: (not x["is_default"], x["name"].lower()))
    return items


def resolve_sample_path(samples_dir: str | Path, filename: str) -> Path:
    """Safely resolve a sample image filename inside samples_dir, preventing path traversal."""
    base_dir = Path(samples_dir).resolve()
    candidate = (base_dir / filename).resolve()
    if candidate.parent != base_dir or candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Invalid sample filename: {filename!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Sample image not found: {filename!r}")
    return candidate
