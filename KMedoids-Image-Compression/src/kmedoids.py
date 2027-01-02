"""Pure NumPy K-Medoids implementation: PAM (Partitioning Around Medoids) and CLARA.

No external clustering libraries (scikit-learn, scikit-learn-extra, scipy, cv2) are used.
References: Han, Pei, Tong — Data Mining: Concepts and Techniques, Chapter 8, Slides 27–29.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

DistanceMetric = Literal["euclidean", "manhattan"]


@dataclass
class PAMResult:
    """Result returned by pure PAM clustering on a sample matrix."""

    medoids: np.ndarray
    medoid_indices: np.ndarray
    labels: np.ndarray
    total_cost: float
    iterations: int
    metric: DistanceMetric
    execution_time_ms: float


@dataclass
class KMedoidsResult:
    """Result returned by scalable CLARA K-Medoids clustering."""

    medoids: np.ndarray
    labels: np.ndarray
    total_cost: float
    iterations: int
    metric: DistanceMetric
    sample_size: int
    n_samples: int
    execution_time_ms: float
    trial_costs: list[float] = field(default_factory=list)
    medoid_indices: np.ndarray | None = None


def _validate_metric(metric: str) -> DistanceMetric:
    normalized = metric.strip().lower()
    if normalized in ("euclidean", "l2"):
        return "euclidean"
    if normalized in ("manhattan", "l1"):
        return "manhattan"
    raise ValueError(f"Unsupported metric {metric!r}. Choose 'euclidean' or 'manhattan'.")


def compute_pairwise_distances(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    metric: DistanceMetric = "euclidean",
) -> np.ndarray:
    """Compute pairwise distance matrix between rows of X (N, D) and Y (M, D)."""
    X_f = np.asarray(X, dtype=np.float32)
    Y_f = X_f if Y is None else np.asarray(Y, dtype=np.float32)

    if metric == "euclidean":
        x_sq = np.sum(X_f * X_f, axis=1, keepdims=True)
        y_sq = np.sum(Y_f * Y_f, axis=1, keepdims=True).T
        dist_sq = x_sq + y_sq - 2.0 * (X_f @ Y_f.T)
        np.maximum(dist_sq, 0.0, out=dist_sq)
        return np.sqrt(dist_sq, dtype=np.float32)

    if metric == "manhattan":
        n_rows = X_f.shape[0]
        m_rows = Y_f.shape[0]
        # Compute in chunks when pairwise tensor would be large.
        if n_rows * m_rows * X_f.shape[1] <= 4_000_000:
            return np.sum(np.abs(X_f[:, None, :] - Y_f[None, :, :]), axis=2, dtype=np.float32)
        out = np.empty((n_rows, m_rows), dtype=np.float32)
        step = max(1, 2_000_000 // max(1, m_rows * X_f.shape[1]))
        for start in range(0, n_rows, step):
            end = min(start + step, n_rows)
            out[start:end] = np.sum(
                np.abs(X_f[start:end, None, :] - Y_f[None, :, :]),
                axis=2,
                dtype=np.float32,
            )
        return out

    raise ValueError(f"Unsupported metric: {metric!r}")


def _init_medoids_plus_plus(
    dist_matrix: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """K-Medoids++ (probabilistic farthest-first) seeding over a precomputed distance matrix."""
    n_points = dist_matrix.shape[0]
    selected = np.empty(n_clusters, dtype=np.intp)
    selected[0] = int(rng.integers(0, n_points))

    chosen_mask = np.zeros(n_points, dtype=bool)
    chosen_mask[selected[0]] = True
    min_dists = dist_matrix[:, selected[0]].copy()

    for k in range(1, n_clusters):
        weights = min_dists.astype(np.float64)
        weights[chosen_mask] = 0.0
        # Squared distances favor well-separated representative pixels.
        weights_sq = weights * weights
        total = float(weights_sq.sum())

        if total > 0.0 and np.isfinite(total):
            probs = weights_sq / total
            next_idx = int(rng.choice(n_points, p=probs))
        else:
            candidates = np.flatnonzero(~chosen_mask)
            next_idx = int(rng.choice(candidates))

        selected[k] = next_idx
        chosen_mask[next_idx] = True
        np.minimum(min_dists, dist_matrix[:, next_idx], out=min_dists)

    return selected


def fit_pam(
    X: np.ndarray,
    n_clusters: int,
    metric: str = "euclidean",
    max_iter: int = 50,
    random_seed: int | None = 42,
) -> PAMResult:
    """Run pure NumPy PAM (Partitioning Around Medoids) on feature matrix X of shape (N, D).

    Every returned medoid is guaranteed to be an exact row from X.
    """
    t0 = time.perf_counter()
    metric_norm = _validate_metric(metric)

    X_arr = np.asarray(X)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array X of shape (N, D), got {X_arr.shape}.")

    n_points = X_arr.shape[0]
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}.")
    if n_clusters > n_points:
        raise ValueError(
            f"n_clusters ({n_clusters}) cannot exceed number of points ({n_points})."
        )

    rng = np.random.default_rng(random_seed)
    dist_matrix = compute_pairwise_distances(X_arr, metric=metric_norm)

    medoid_indices = _init_medoids_plus_plus(dist_matrix, n_clusters, rng)
    labels = np.argmin(dist_matrix[:, medoid_indices], axis=1)
    iterations = 0

    for step in range(1, max(1, max_iter) + 1):
        iterations = step
        new_medoids = medoid_indices.copy()

        # Assign points to closest current medoid.
        dists_to_medoids = dist_matrix[:, medoid_indices]
        labels = np.argmin(dists_to_medoids, axis=1)

        # Update step: for each cluster, pick the member minimizing total intra-cluster distance.
        for k in range(n_clusters):
            members = np.flatnonzero(labels == k)
            if members.size == 0:
                # Re-seed empty cluster with the point farthest from current medoids.
                min_d = np.min(dist_matrix[:, new_medoids], axis=1)
                min_d[new_medoids] = -1.0
                new_medoids[k] = int(np.argmax(min_d))
                continue

            sub_dists = dist_matrix[np.ix_(members, members)]
            intra_costs = np.sum(sub_dists, axis=1)
            best_local = int(np.argmin(intra_costs))
            new_medoids[k] = members[best_local]

        if np.array_equal(new_medoids, medoid_indices):
            break
        medoid_indices = new_medoids

    # Final assignment and exact total cost with converged medoids.
    final_dists = dist_matrix[:, medoid_indices]
    labels = np.argmin(final_dists, axis=1)
    total_cost = float(np.sum(final_dists[np.arange(n_points), labels]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PAMResult(
        medoids=X_arr[medoid_indices].copy(),
        medoid_indices=medoid_indices.copy(),
        labels=labels.astype(np.int32),
        total_cost=total_cost,
        iterations=iterations,
        metric=metric_norm,
        execution_time_ms=elapsed_ms,
    )


def _assign_and_cost_chunked(
    X: np.ndarray,
    medoids: np.ndarray,
    metric: DistanceMetric,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, float]:
    """Assign every row of X to its closest medoid in chunks and return (labels, total_cost)."""
    n_points = X.shape[0]
    labels = np.empty(n_points, dtype=np.int32)
    total_cost = 0.0

    medoids_f = np.asarray(medoids, dtype=np.float32)

    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        chunk_dists = compute_pairwise_distances(X[start:end], medoids_f, metric=metric)
        chunk_labels = np.argmin(chunk_dists, axis=1)
        labels[start:end] = chunk_labels
        total_cost += float(np.sum(chunk_dists[np.arange(end - start), chunk_labels]))

    return labels, total_cost


class ClaraKMedoids:
    """CLARA (Clustering LARge Applications) K-Medoids using pure NumPy PAM subsampling.

    Draws `n_samples` random subsamples of size `sample_size`, runs pure PAM on each,
    evaluates every candidate medoid set across the full dataset, and returns the
    candidate with the lowest total distance cost.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        metric: str = "euclidean",
        sample_size: int = 400,
        n_samples: int = 5,
        max_iter: int = 50,
        random_seed: int | None = 42,
        chunk_size: int = 8192,
    ) -> None:
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}.")
        if sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

        self.n_clusters = int(n_clusters)
        self.metric: DistanceMetric = _validate_metric(metric)
        self.sample_size = int(sample_size)
        self.n_samples = int(n_samples)
        self.max_iter = int(max_iter)
        self.random_seed = random_seed
        self.chunk_size = int(chunk_size)

    def fit_predict(self, data: np.ndarray) -> KMedoidsResult:
        """Cluster 2D feature array (N, D) or 3D RGB image (H, W, 3) into K real medoids."""
        t0 = time.perf_counter()
        arr = np.asarray(data)
        orig_dtype = arr.dtype

        if arr.ndim == 3:
            X = arr.reshape(-1, arr.shape[2])
        elif arr.ndim == 2:
            X = arr
        else:
            raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")

        n_points = X.shape[0]
        if n_points == 0:
            raise ValueError("Cannot cluster an empty array.")

        effective_k = min(self.n_clusters, n_points)
        effective_sample = min(max(self.sample_size, effective_k), n_points)
        rng = np.random.default_rng(self.random_seed)

        # If the entire dataset fits inside sample_size, one pure PAM run is optimal/exact.
        trials = 1 if effective_sample == n_points else self.n_samples

        best_cost = float("inf")
        best_medoids: np.ndarray | None = None
        best_labels: np.ndarray | None = None
        best_iterations = 0
        best_indices: np.ndarray | None = None
        trial_costs: list[float] = []

        for _ in range(trials):
            if effective_sample == n_points:
                sample_idx = np.arange(n_points, dtype=np.intp)
                sample_X = X
            else:
                sample_idx = rng.choice(n_points, size=effective_sample, replace=False)
                sample_X = X[sample_idx]

            trial_seed = int(rng.integers(0, 2**31 - 1))
            pam_res = fit_pam(
                sample_X,
                n_clusters=effective_k,
                metric=self.metric,
                max_iter=self.max_iter,
                random_seed=trial_seed,
            )

            full_labels, full_cost = _assign_and_cost_chunked(
                X,
                pam_res.medoids,
                metric=self.metric,
                chunk_size=self.chunk_size,
            )
            trial_costs.append(round(full_cost, 4))

            if full_cost < best_cost:
                best_cost = full_cost
                best_medoids = pam_res.medoids.astype(orig_dtype, copy=True)
                best_labels = full_labels
                best_iterations = pam_res.iterations
                best_indices = sample_idx[pam_res.medoid_indices]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert best_medoids is not None and best_labels is not None

        return KMedoidsResult(
            medoids=best_medoids,
            labels=best_labels,
            total_cost=float(best_cost),
            iterations=best_iterations,
            metric=self.metric,
            sample_size=effective_sample,
            n_samples=trials,
            execution_time_ms=elapsed_ms,
            trial_costs=trial_costs,
            medoid_indices=best_indices,
        )
