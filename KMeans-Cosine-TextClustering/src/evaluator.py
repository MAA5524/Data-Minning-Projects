"""Evaluation metrics, top keywords, 2D SVD projection, and Elbow curve."""

from __future__ import annotations

import numpy as np

from .spherical_kmeans import SphericalKMeans


def cosine_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute the exact mean Cosine Silhouette Score in pure NumPy.

    Distance definition: ``d(i, j) = 1 - (x_hat_i . x_hat_j)``.
    Returns 0.0 when there are fewer than 2 clusters or samples.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_samples = X_arr.shape[0]
    unique_labels = np.unique(y)

    if n_samples < 3 or len(unique_labels) < 2 or len(unique_labels) >= n_samples:
        return 0.0

    # Pairwise cosine distance matrix: 1 - dot product
    sim_matrix = X_arr @ X_arr.T
    dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
    np.fill_diagonal(dist_matrix, 0.0)

    silhouettes = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        own_label = y[i]
        own_mask = (y == own_label)
        own_count = int(np.sum(own_mask))

        # Mean intra-cluster distance (excluding self)
        if own_count <= 1:
            silhouettes[i] = 0.0
            continue
        a_i = float(np.sum(dist_matrix[i, own_mask]) / (own_count - 1))

        # Minimum mean distance to any other cluster
        b_i = np.inf
        for other_label in unique_labels:
            if other_label == own_label:
                continue
            other_mask = (y == other_label)
            if not np.any(other_mask):
                continue
            mean_dist = float(np.mean(dist_matrix[i, other_mask]))
            if mean_dist < b_i:
                b_i = mean_dist

        denom = max(a_i, b_i)
        silhouettes[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0

    return float(np.mean(silhouettes))


def extract_top_keywords(
    centroids: np.ndarray,
    feature_names: list[str],
    top_n: int = 6,
) -> list[list[dict[str, float | str]]]:
    """Extract top_n highest-weight TF-IDF terms for each cluster centroid."""
    if centroids.size == 0 or not feature_names:
        return [[] for _ in range(centroids.shape[0])]

    all_keywords: list[list[dict[str, float | str]]] = []
    for k in range(centroids.shape[0]):
        weights = centroids[k]
        top_indices = np.argsort(weights)[::-1][:top_n]
        keywords = [
            {"term": feature_names[int(idx)], "weight": round(float(weights[idx]), 4)}
            for idx in top_indices
            if weights[idx] > 1e-9
        ]
        all_keywords.append(keywords)
    return all_keywords


def project_to_2d_svd(
    X: np.ndarray,
    centroids: np.ndarray,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Project L2-normalized document vectors and centroids to 2D via numpy.linalg.svd."""
    X_arr = np.asarray(X, dtype=np.float64)
    C_arr = np.asarray(centroids, dtype=np.float64)

    n_samples, n_features = X_arr.shape
    if n_samples == 0 or n_features == 0:
        return (
            [{"x": 0.0, "y": 0.0} for _ in range(n_samples)],
            [{"x": 0.0, "y": 0.0} for _ in range(C_arr.shape[0])],
        )

    # Center documents for PCA-like truncated SVD variance directions
    mean_vec = np.mean(X_arr, axis=0, keepdims=True)
    X_centered = X_arr - mean_vec
    C_centered = C_arr - mean_vec

    _, _, vt = np.linalg.svd(X_centered, full_matrices=False)

    if vt.shape[0] >= 2:
        basis = vt[:2].T  # (n_features, 2)
        docs_2d = X_centered @ basis
        centroids_2d = C_centered @ basis
    else:
        docs_1d = (X_centered @ vt[0]).reshape(-1, 1)
        cent_1d = (C_centered @ vt[0]).reshape(-1, 1)
        docs_2d = np.hstack([docs_1d, np.zeros_like(docs_1d)])
        centroids_2d = np.hstack([cent_1d, np.zeros_like(cent_1d)])

    doc_coords = [
        {"x": round(float(docs_2d[i, 0]), 5), "y": round(float(docs_2d[i, 1]), 5)}
        for i in range(n_samples)
    ]
    centroid_coords = [
        {
            "x": round(float(centroids_2d[k, 0]), 5),
            "y": round(float(centroids_2d[k, 1]), 5),
        }
        for k in range(C_arr.shape[0])
    ]
    return doc_coords, centroid_coords


def compute_elbow_curve(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int | None = None,
    n_init: int = 3,
    random_seed: int = 42,
) -> list[dict[str, float | int]]:
    """Evaluate K in [2, min(8, N - 1)] for average cosine similarity & silhouette."""
    n_samples = X.shape[0]
    if n_samples < 3:
        return []

    upper = min(8, n_samples - 1) if k_max is None else min(k_max, n_samples - 1)
    if upper < k_min:
        return []

    results: list[dict[str, float | int]] = []
    for k in range(k_min, upper + 1):
        model = SphericalKMeans(
            n_clusters=k,
            max_iter=100,
            tol=1e-4,
            n_init=n_init,
            random_seed=random_seed,
        )
        labels = model.fit_predict(X)
        sil = cosine_silhouette_score(X, labels)
        results.append(
            {
                "k": k,
                "avg_intra_similarity": round(model.avg_intra_similarity_, 4),
                "avg_cosine_inertia": round(1.0 - model.avg_intra_similarity_, 4),
                "silhouette_score": round(sil, 4),
            }
        )
    return results
