"""Image compression distortion metrics and medoid color palette statistics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_mse(original: np.ndarray, compressed: np.ndarray) -> float:
    """Compute Mean Squared Error (MSE) across all RGB channels."""
    orig = np.asarray(original, dtype=np.float64)
    comp = np.asarray(compressed, dtype=np.float64)
    if orig.shape != comp.shape:
        raise ValueError(f"Shape mismatch: original {orig.shape} vs compressed {comp.shape}.")
    return float(np.mean((orig - comp) ** 2))


def compute_psnr(mse: float, max_pixel: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR in dB) from MSE."""
    if mse < 0.0:
        raise ValueError(f"MSE must be non-negative, got {mse}.")
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((max_pixel * max_pixel) / mse))


def compute_compression_stats(
    image_shape: tuple[int, int, int],
    n_colors: int,
) -> dict[str, Any]:
    """Compute theoretical bit-depth compression ratio and palette overhead statistics."""
    if n_colors < 1:
        raise ValueError(f"n_colors must be >= 1, got {n_colors}.")
    height, width = image_shape[0], image_shape[1]
    total_pixels = height * width
    if total_pixels <= 0:
        raise ValueError(f"Image must have positive pixel count, got shape {image_shape}.")

    original_bpp = 24
    index_bpp = max(1, math.ceil(math.log2(n_colors)))
    original_bits = total_pixels * original_bpp
    palette_overhead_bits = n_colors * 24
    compressed_bits = total_pixels * index_bpp + palette_overhead_bits

    compression_ratio = original_bits / compressed_bits
    space_saving_pct = (1.0 - compressed_bits / original_bits) * 100.0

    return {
        "width": int(width),
        "height": int(height),
        "total_pixels": int(total_pixels),
        "original_bpp": original_bpp,
        "index_bpp": int(index_bpp),
        "palette_overhead_bits": int(palette_overhead_bits),
        "compression_ratio": round(compression_ratio, 3),
        "space_saving_pct": round(space_saving_pct, 2),
        "original_kb": round(original_bits / 8.0 / 1024.0, 2),
        "compressed_kb": round(compressed_bits / 8.0 / 1024.0, 2),
        "palette_kb": round(palette_overhead_bits / 8.0 / 1024.0, 4),
    }


def compute_medoid_palette(
    medoids: np.ndarray,
    labels: np.ndarray,
) -> list[dict[str, Any]]:
    """Return each medoid's RGB, HEX, pixel count, and image percentage sorted by dominance."""
    medoids_uint8 = np.asarray(medoids, dtype=np.uint8)
    labels_arr = np.asarray(labels, dtype=np.intp).reshape(-1)
    k = medoids_uint8.shape[0]
    total_pixels = max(1, labels_arr.size)

    counts = np.bincount(labels_arr, minlength=k)
    palette: list[dict[str, Any]] = []
    for idx in range(k):
        r, g, b = (int(medoids_uint8[idx, 0]), int(medoids_uint8[idx, 1]), int(medoids_uint8[idx, 2]))
        count = int(counts[idx])
        palette.append(
            {
                "index": idx,
                "rgb": [r, g, b],
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "pixel_count": count,
                "percentage": round((count / total_pixels) * 100.0, 2),
            }
        )

    palette.sort(key=lambda item: item["pixel_count"], reverse=True)
    return palette


def compute_all_metrics(
    original: np.ndarray,
    compressed: np.ndarray,
    medoids: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Bundle MSE, PSNR, theoretical compression stats, and dominant medoid palette."""
    mse = compute_mse(original, compressed)
    psnr = compute_psnr(mse)
    k = int(np.asarray(medoids).shape[0])
    compression = compute_compression_stats(original.shape, k)
    palette = compute_medoid_palette(medoids, labels)

    return {
        "k": k,
        "mse": round(mse, 4),
        "psnr_db": round(psnr, 2) if math.isfinite(psnr) else None,
        "psnr_is_infinite": not math.isfinite(psnr),
        "unique_colors": int(np.unique(compressed.reshape(-1, 3), axis=0).shape[0]),
        "compression": compression,
        "palette": palette,
    }
