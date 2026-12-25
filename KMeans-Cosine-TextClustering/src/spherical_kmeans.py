"""Pure NumPy Spherical K-Means (K-Means with Cosine Similarity)."""

from __future__ import annotations

import numpy as np


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize every row of a 2D array safely."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("Input matrix must be 2D.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    result = arr.copy()
    mask = norms.squeeze(axis=1) > 1e-12
    result[mask] = result[mask] / norms[mask]
    result[~mask] = 0.0
    return result


class SphericalKMeans:
    """Spherical K-Means clustering using Cosine Similarity from scratch.

    Features:
        - Cosine K-Means++ initialization
        - Cosine similarity assignment (dot product of unit vectors)
        - L2-normalized centroid updates
        - Empty-cluster recovery via the lowest-similarity document
        - Multiple restarts (``n_init``) keeping the highest total similarity
    """

    def __init__(
        self,
        n_clusters: int = 4,
        max_iter: int = 100,
        tol: float = 1e-4,
        n_init: int = 5,
        random_seed: int = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        if n_init < 1:
            raise ValueError("n_init must be >= 1.")

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_seed = random_seed

        self.centroids_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.similarities_: np.ndarray | None = None
        self.avg_intra_similarity_: float = 0.0
        self.n_iter_: int = 0
        self.convergence_history_: list[float] = []

    def _init_centroids_kmeans_pp(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Cosine K-Means++ seeding with probability proportional to (1 - max_sim)^2."""
        n_samples, n_features = X.shape
        centroids = np.zeros((self.n_clusters, n_features), dtype=np.float64)

        first_idx = int(rng.integers(0, n_samples))
        centroids[0] = X[first_idx]

        for c in range(1, self.n_clusters):
            sims = X @ centroids[:c].T  # (n_samples, c)
            max_sims = np.max(sims, axis=1)
            cos_dist = np.clip(1.0 - max_sims, 0.0, 2.0)
            weights = cos_dist ** 2
            total_weight = float(np.sum(weights))

            if total_weight <= 1e-12:
                # All remaining points are identical or zero; pick uniformly
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = weights / total_weight
                next_idx = int(rng.choice(n_samples, p=probs))
            centroids[c] = X[next_idx]

        return _l2_normalize_rows(centroids)

    def _fit_single_run(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, list[float]]:
        n_samples = X.shape[0]
        centroids = self._init_centroids_kmeans_pp(X, rng)
        labels = np.zeros(n_samples, dtype=np.int64)
        history: list[float] = []
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration
            # Assignment step: c_i = argmax_k (x_hat_i . mu_k)
            sim_matrix = X @ centroids.T  # (n_samples, K)
            new_labels = np.argmax(sim_matrix, axis=1)
            assigned_sims = sim_matrix[np.arange(n_samples), new_labels]

            # Update step: sum unit vectors in C_k and L2-normalize
            new_centroids = np.zeros_like(centroids)
            for k in range(self.n_clusters):
                members = X[new_labels == k]
                if members.shape[0] == 0:
                    # Empty cluster handling: re-init to document with lowest similarity
                    worst_idx = int(np.argmin(assigned_sims))
                    new_centroids[k] = X[worst_idx]
                    # Prevent picking the same document twice if multiple empty clusters
                    assigned_sims[worst_idx] = np.inf
                else:
                    centroid_sum = np.sum(members, axis=0)
                    norm = float(np.linalg.norm(centroid_sum))
                    if norm > 1e-12:
                        new_centroids[k] = centroid_sum / norm
                    else:
                        worst_idx = int(np.argmin(assigned_sims))
                        new_centroids[k] = X[worst_idx]
                        assigned_sims[worst_idx] = np.inf

            # Recompute similarity with updated centroids for convergence tracking
            updated_sims = X @ new_centroids.T
            updated_labels = np.argmax(updated_sims, axis=1)
            doc_sims = updated_sims[np.arange(n_samples), updated_labels]
            avg_sim = float(np.mean(doc_sims))
            history.append(round(avg_sim, 6))

            # Check centroid shift + label stability
            centroid_shift = float(
                np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            )
            labels_unchanged = np.array_equal(new_labels, labels)
            centroids = new_centroids
            labels = new_labels

            if centroid_shift < self.tol or (labels_unchanged and iteration > 1):
                break

        final_sim_matrix = X @ centroids.T
        final_labels = np.argmax(final_sim_matrix, axis=1)
        final_sims = final_sim_matrix[np.arange(n_samples), final_labels]
        total_sim = float(np.sum(final_sims))
        return centroids, final_labels, final_sims, total_sim, n_iter, history

    def fit(self, X: np.ndarray) -> "SphericalKMeans":
        """Fit Spherical K-Means on an L2-normalized feature matrix."""
        X_norm = _l2_normalize_rows(X)
        n_samples = X_norm.shape[0]
        if n_samples == 0:
            raise ValueError("Cannot cluster an empty dataset.")
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot exceed number of samples ({n_samples})."
            )

        master_rng = np.random.default_rng(self.random_seed)
        best_total_sim = -np.inf
        best_result = None

        for _ in range(self.n_init):
            run_seed = int(master_rng.integers(0, 2**32 - 1))
            run_rng = np.random.default_rng(run_seed)
            result = self._fit_single_run(X_norm, run_rng)
            if result[3] > best_total_sim:
                best_total_sim = result[3]
                best_result = result

        assert best_result is not None
        (
            self.centroids_,
            self.labels_,
            self.similarities_,
            _,
            self.n_iter_,
            self.convergence_history_,
        ) = best_result
        self.avg_intra_similarity_ = float(np.mean(self.similarities_))
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit the model and return cluster labels."""
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_
