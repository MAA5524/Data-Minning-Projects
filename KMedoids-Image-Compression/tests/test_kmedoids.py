"""Pytest suite for pure NumPy PAM/CLARA K-Medoids image compression & FastAPI endpoints."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from src.image_io import reconstruct_image
from src.kmedoids import ClaraKMedoids, fit_pam
from src.metrics import (
    compute_all_metrics,
    compute_compression_stats,
    compute_mse,
    compute_psnr,
)


def _row_in_array(row: np.ndarray, matrix: np.ndarray) -> bool:
    return bool(np.any(np.all(matrix == row, axis=1)))


class TestPurePAM:
    def test_medoids_are_exact_input_points_euclidean(self) -> None:
        rng = np.random.default_rng(7)
        cluster_a = rng.normal(loc=[20, 30, 220], scale=4, size=(25, 3))
        cluster_b = rng.normal(loc=[230, 200, 20], scale=4, size=(25, 3))
        cluster_c = rng.normal(loc=[30, 180, 40], scale=4, size=(25, 3))
        X = np.clip(np.vstack([cluster_a, cluster_b, cluster_c]), 0, 255).astype(np.uint8)

        res = fit_pam(X, n_clusters=3, metric="euclidean", max_iter=50, random_seed=42)
        assert res.medoids.shape == (3, 3)
        assert res.labels.shape == (75,)
        assert res.iterations >= 1
        assert res.total_cost > 0.0
        for medoid in res.medoids:
            assert _row_in_array(medoid, X)

    def test_medoids_are_exact_input_points_manhattan(self) -> None:
        X = np.array(
            [
                [0, 0, 0],
                [1, 0, 1],
                [2, 1, 0],
                [250, 250, 250],
                [252, 248, 251],
                [255, 255, 255],
            ],
            dtype=np.uint8,
        )
        res = fit_pam(X, n_clusters=2, metric="manhattan", max_iter=20, random_seed=1)
        assert res.metric == "manhattan"
        assert res.medoids.shape == (2, 3)
        for medoid in res.medoids:
            assert _row_in_array(medoid, X)
        # Points in each tight group should share the same cluster label.
        assert res.labels[0] == res.labels[1] == res.labels[2]
        assert res.labels[3] == res.labels[4] == res.labels[5]
        assert res.labels[0] != res.labels[3]


class TestClaraKMedoids:
    def test_clara_scales_and_keeps_best_trial_cost(self) -> None:
        rng = np.random.default_rng(123)
        palette = np.array(
            [
                [245, 210, 20],
                [210, 35, 30],
                [25, 90, 200],
                [40, 120, 45],
            ],
            dtype=np.uint8,
        )
        chosen = rng.integers(0, len(palette), size=(60, 80))
        noise = rng.integers(-6, 7, size=(60, 80, 3))
        img = np.clip(palette[chosen].astype(np.int16) + noise, 0, 255).astype(np.uint8)

        single = ClaraKMedoids(
            n_clusters=4, metric="euclidean", sample_size=120, n_samples=1, random_seed=42
        ).fit_predict(img)
        multi = ClaraKMedoids(
            n_clusters=4, metric="euclidean", sample_size=120, n_samples=5, random_seed=42
        ).fit_predict(img)

        assert multi.medoids.shape == (4, 3)
        assert multi.medoids.dtype == np.uint8
        assert multi.total_cost <= min(multi.trial_costs) + 1e-3
        assert multi.total_cost <= single.total_cost + 1e-2

        flat_orig = img.reshape(-1, 3)
        for medoid in multi.medoids:
            assert _row_in_array(medoid, flat_orig)

    def test_reconstruction_contains_only_original_colors_and_at_most_k(self) -> None:
        rng = np.random.default_rng(99)
        img = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
        k = 6
        res = ClaraKMedoids(
            n_clusters=k, metric="manhattan", sample_size=150, n_samples=3, random_seed=7
        ).fit_predict(img)
        reconstructed = reconstruct_image(res.labels, res.medoids, img.shape)

        assert reconstructed.shape == img.shape
        assert reconstructed.dtype == np.uint8

        unique_comp = np.unique(reconstructed.reshape(-1, 3), axis=0)
        assert unique_comp.shape[0] <= k
        flat_orig = img.reshape(-1, 3)
        for color in unique_comp:
            assert _row_in_array(color, flat_orig)


class TestMetrics:
    def test_mse_and_psnr_exact_values(self) -> None:
        a = np.full((10, 10, 3), 100, dtype=np.uint8)
        b = np.full((10, 10, 3), 110, dtype=np.uint8)

        assert compute_mse(a, a) == 0.0
        assert math.isinf(compute_psnr(0.0))

        mse = compute_mse(a, b)
        assert mse == pytest.approx(100.0)
        expected_psnr = 10.0 * math.log10((255.0**2) / 100.0)
        assert compute_psnr(mse) == pytest.approx(expected_psnr)

    def test_compression_ratio_and_palette_stats(self) -> None:
        stats = compute_compression_stats((100, 100, 3), n_colors=8)
        # index_bpp = ceil(log2(8)) = 3 bits; palette = 8 * 24 = 192 bits.
        expected_orig_bits = 100 * 100 * 24
        expected_comp_bits = 100 * 100 * 3 + 8 * 24
        assert stats["index_bpp"] == 3
        assert stats["compression_ratio"] == pytest.approx(
            expected_orig_bits / expected_comp_bits, rel=1e-3
        )
        assert stats["space_saving_pct"] > 80.0

        img = np.zeros((4, 4, 3), dtype=np.uint8)
        img[:3, :, :] = [255, 0, 0]
        medoids = np.array([[0, 0, 0], [255, 0, 0]], dtype=np.uint8)
        labels = np.array([1] * 12 + [0] * 4, dtype=np.int32)
        bundle = compute_all_metrics(img, img, medoids, labels)
        assert bundle["psnr_is_infinite"] is True
        assert bundle["palette"][0]["hex"] == "#FF0000"
        assert bundle["palette"][0]["percentage"] == pytest.approx(75.0)
        assert bundle["palette"][1]["hex"] == "#000000"
        assert bundle["palette"][1]["percentage"] == pytest.approx(25.0)


class TestFastAPIEndpoints:
    def test_root_and_samples_endpoint(self) -> None:
        client = TestClient(app)
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "K-Medoids Compression Studio" in root_resp.text

        samples_resp = client.get("/api/samples")
        assert samples_resp.status_code == 200
        payload = samples_resp.json()
        assert payload["default_sample"] == "dandelion_ladybug.jpg"
        assert any(s["name"] == "dandelion_ladybug.jpg" for s in payload["samples"])

    def test_compress_json_and_upload(self) -> None:
        client = TestClient(app)
        resp = client.post(
            "/api/compress",
            json={
                "sample_name": "dandelion_ladybug.jpg",
                "k": 6,
                "metric": "euclidean",
                "sample_size": 150,
                "n_samples": 2,
                "random_seed": 42,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["k"] == 6
        assert data["compressed_image"].startswith("data:image/png;base64,")
        assert data["original_image"].startswith("data:image/png;base64,")
        assert len(data["palette"]) == 6
        assert data["compression"]["compression_ratio"] > 1.0

        # Multipart custom upload test
        img = Image.new("RGB", (48, 36), color=(20, 140, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        upload_resp = client.post(
            "/api/compress",
            files={"file": ("tiny.png", buf.getvalue(), "image/png")},
            data={"k": "4", "metric": "manhattan", "sample_size": "100", "n_samples": "2"},
        )
        assert upload_resp.status_code == 200
        up_data = upload_resp.json()
        assert up_data["source_name"] == "tiny.png"
        assert up_data["metric"] == "manhattan"
        assert up_data["k"] == 4

    def test_slide37_grid_endpoint(self) -> None:
        client = TestClient(app)
        resp = client.post(
            "/api/slide37-grid",
            json={
                "sample_name": "dandelion_ladybug.jpg",
                "metric": "euclidean",
                "sample_size": 120,
                "n_samples": 2,
                "random_seed": 42,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["k_values"] == [10, 8, 6, 4, 2]
        assert len(data["results"]) == 5
        returned_ks = [item["k"] for item in data["results"]]
        assert returned_ks == [10, 8, 6, 4, 2]
        assert data["original_image"].startswith("data:image/png;base64,")
