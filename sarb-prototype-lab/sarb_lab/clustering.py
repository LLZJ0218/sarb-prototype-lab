from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


@dataclass(frozen=True)
class FitResult:
    method: str
    centroids: np.ndarray
    assignments: np.ndarray
    success: bool = True
    message: str = ""


def fit_kmeans(features: np.ndarray, n_clusters: int, seed: int, n_init: int = 20) -> FitResult:
    features = np.asarray(features, dtype=float)
    model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed)
    model.fit(features)
    return FitResult(
        method="kmeans",
        centroids=model.cluster_centers_.astype(float),
        assignments=model.labels_.astype(int),
    )


def fit_gmm(
    features: np.ndarray,
    n_components: int,
    seed: int,
    regularization: float,
    covariance_type: str = "full",
    n_init: int = 3,
    max_iter: int = 300,
) -> FitResult | None:
    features = np.asarray(features, dtype=float)
    if len(features) <= n_components:
        return None
    try:
        model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            reg_covar=max(float(regularization), 1e-8),
            n_init=n_init,
            max_iter=max_iter,
            random_state=seed,
        )
        model.fit(features)
        if not np.isfinite(model.means_).all():
            return None
        if covariance_type == "full":
            for covariance in model.covariances_:
                eigenvalues = np.linalg.eigvalsh(covariance)
                minimum = float(eigenvalues.min())
                maximum = float(eigenvalues.max())
                condition_number = maximum / minimum if minimum > 0 else float("inf")
                if minimum <= 1e-8 or not np.isfinite(condition_number) or condition_number > 1e12:
                    return FitResult(
                        method="gmm-full",
                        centroids=np.zeros((0, features.shape[1])),
                        assignments=np.zeros(len(features), dtype=int),
                        success=False,
                        message="ill-conditioned covariance",
                    )
        return FitResult(
            method=f"gmm-{covariance_type}",
            centroids=model.means_.astype(float),
            assignments=model.predict(features).astype(int),
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return FitResult(
            method=f"gmm-{covariance_type}",
            centroids=np.zeros((0, features.shape[1])),
            assignments=np.zeros(len(features), dtype=int),
            success=False,
            message=str(error),
        )


def fit_adaptive_prototypes(
    features: np.ndarray,
    n_clusters: int,
    seed: int,
    regularization: float,
    min_samples: int = 200,
) -> FitResult:
    """Use GMM only when the sample count supports a full covariance fit."""
    features = np.asarray(features, dtype=float)
    if len(features) < min_samples:
        return fit_kmeans(features, n_clusters=n_clusters, seed=seed)

    full = fit_gmm(
        features,
        n_components=n_clusters,
        seed=seed,
        regularization=regularization,
        covariance_type="full",
    )
    if full is not None and full.success:
        full_named = FitResult(
            method="adaptive-gmm-full",
            centroids=full.centroids,
            assignments=full.assignments,
        )
        return full_named

    diagonal = fit_gmm(
        features,
        n_components=n_clusters,
        seed=seed,
        regularization=regularization,
        covariance_type="diag",
    )
    if diagonal is not None and diagonal.success:
        return FitResult(
            method="adaptive-gmm-diag",
            centroids=diagonal.centroids,
            assignments=diagonal.assignments,
        )
    return fit_kmeans(features, n_clusters=n_clusters, seed=seed)


def matched_centroid_rmse(estimated: np.ndarray, truth: np.ndarray) -> float:
    """Match cluster centers to generating means before measuring coordinate RMSE."""
    estimated = np.asarray(estimated, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if estimated.shape != truth.shape:
        raise ValueError("estimated and truth must have identical shapes")
    if len(truth) <= 8:
        cost = ((estimated[:, None, :] - truth[None, :, :]) ** 2).sum(axis=2)
        best = min(sum(cost[i, order[i]] for i in range(len(order))) for order in permutations(range(len(truth))))
        return float(np.sqrt(best / estimated.size))
    rows, columns = linear_sum_assignment(((estimated[:, None, :] - truth[None, :, :]) ** 2).mean(axis=2))
    return float(np.sqrt(((estimated[rows] - truth[columns]) ** 2).mean()))


def principal_projection(features: np.ndarray, centroids: np.ndarray | None = None, truth: np.ndarray | None = None) -> dict:
    features = np.asarray(features, dtype=float)
    center = features.mean(axis=0, keepdims=True)
    centered = features - center
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    axes = components[:2]
    if axes.shape[0] == 1:
        axes = np.vstack([axes, np.zeros((1, axes.shape[1]))])

    def project(values: np.ndarray) -> list[list[float]]:
        projected = (np.asarray(values, dtype=float) - center) @ axes.T
        return np.round(projected, 5).tolist()

    payload = {"points": project(features)}
    if centroids is not None and len(centroids):
        payload["centroids"] = project(centroids)
    if truth is not None:
        payload["truth"] = project(truth)
    return payload
