"""Pure NumPy K-Medoids (PAM & CLARA) Image Compression package."""

from .image_io import (
    DEFAULT_SAMPLE_NAME,
    SUPPORTED_EXTENSIONS,
    array_to_data_url,
    array_to_png_bytes,
    list_sample_images,
    load_image_from_bytes,
    load_image_from_path,
    reconstruct_image,
)
from .kmedoids import ClaraKMedoids, KMedoidsResult, PAMResult, fit_pam
from .metrics import (
    compute_all_metrics,
    compute_compression_stats,
    compute_medoid_palette,
    compute_mse,
    compute_psnr,
)

__all__ = [
    "DEFAULT_SAMPLE_NAME",
    "SUPPORTED_EXTENSIONS",
    "ClaraKMedoids",
    "KMedoidsResult",
    "PAMResult",
    "array_to_data_url",
    "array_to_png_bytes",
    "compute_all_metrics",
    "compute_compression_stats",
    "compute_medoid_palette",
    "compute_mse",
    "compute_psnr",
    "fit_pam",
    "list_sample_images",
    "load_image_from_bytes",
    "load_image_from_path",
    "reconstruct_image",
]
