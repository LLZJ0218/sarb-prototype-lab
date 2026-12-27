from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import numpy as np

from .clustering import (
    fit_adaptive_prototypes,
    fit_gmm,
    fit_kmeans,
    matched_centroid_rmse,
    principal_projection,
)
from .synthetic import make_mixture, sample_mixture


DEFAULT_SAMPLE_SIZES = (100, 200, 400, 800)


def _rounded(value: float) -> float:
    return round(float(value), 6)


def run_controlled_experiment(
    *,
    dimension: int = 12,
    sample_sizes: tuple[int, ...] | list[int] = DEFAULT_SAMPLE_SIZES,
    repeats: int = 12,
    reg_low: float = 0.01,
    reg_high: float = 0.05,
    adaptive_min_samples: int = 200,
    seed: int = 20261223,
) -> dict:
    dimension = int(dimension)
    repeats = int(repeats)
    sample_sizes = tuple(sorted({int(value) for value in sample_sizes}))
    if dimension < 2 or dimension > 64:
        raise ValueError("dimension must be between 2 and 64")
    if repeats < 1 or repeats > 100:
        raise ValueError("repeats must be between 1 and 100")
    if not sample_sizes or any(size < 8 or size > 4000 for size in sample_sizes):
        raise ValueError("sample sizes must be between 8 and 4000")
    if reg_low <= 0 or reg_high <= 0:
        raise ValueError("regularization values must be positive")

    distribution = make_mixture(seed=seed, dimension=dimension)
    rows = []
    method_totals: dict[str, list[float]] = {
        "kmeans": [],
        "gmm_low": [],
        "gmm_high": [],
        "adaptive": [],
    }
    started = perf_counter()

    for sample_size in sample_sizes:
        scores: dict[str, list[float]] = {key: [] for key in method_totals}
        for repeat in range(repeats):
            run_seed = seed + sample_size * 100 + repeat
            features, _ = sample_mixture(distribution, sample_size=sample_size, seed=run_seed)
            kmeans = fit_kmeans(features, n_clusters=4, seed=run_seed)
            gmm_low = fit_gmm(features, n_components=4, seed=run_seed, regularization=reg_low)
            gmm_high = fit_gmm(features, n_components=4, seed=run_seed, regularization=reg_high)
            adaptive = fit_adaptive_prototypes(
                features,
                n_clusters=4,
                seed=run_seed,
                regularization=reg_low,
                min_samples=adaptive_min_samples,
            )
            if gmm_low is None or not gmm_low.success or gmm_high is None or not gmm_high.success:
                raise RuntimeError("GMM fitting failed during the controlled experiment")
            scores["kmeans"].append(matched_centroid_rmse(kmeans.centroids, distribution.means))
            scores["gmm_low"].append(matched_centroid_rmse(gmm_low.centroids, distribution.means))
            scores["gmm_high"].append(matched_centroid_rmse(gmm_high.centroids, distribution.means))
            scores["adaptive"].append(matched_centroid_rmse(adaptive.centroids, distribution.means))

        available = [value for values in scores.values() for value in values]
        if not np.isfinite(available).all():
            raise RuntimeError("Non-finite score produced")
        row = {"sample_size": sample_size}
        for key, values in scores.items():
            row[key] = _rounded(np.mean(values))
            method_totals[key].extend(values)
        row["gmm_change_pct"] = _rounded((row["gmm_low"] / row["kmeans"] - 1.0) * 100.0)
        rows.append(row)

    eligible_changes = [
        (row["kmeans"] - row["gmm_low"]) / row["kmeans"] * 100.0
        for row in rows
        if row["sample_size"] >= adaptive_min_samples
    ]

    visual_size = min(sample_sizes, key=lambda value: abs(value - 200))
    visual_seed = seed + visual_size * 100 + 91
    visual_features, visual_labels = sample_mixture(distribution, visual_size, visual_seed)
    visual_kmeans = fit_kmeans(visual_features, n_clusters=4, seed=visual_seed)
    visual_gmm = fit_gmm(visual_features, n_components=4, seed=visual_seed, regularization=reg_low)
    visual_adaptive = fit_adaptive_prototypes(
        visual_features,
        n_clusters=4,
        seed=visual_seed,
        regularization=reg_low,
        min_samples=adaptive_min_samples,
    )
    if visual_gmm is None or not visual_gmm.success:
        raise RuntimeError("Unable to fit the visualization run")

    projection = principal_projection(
        visual_features,
        centroids=visual_gmm.centroids,
        truth=distribution.means,
    )
    return {
        "kind": "controlled-synthetic",
        "config": {
            "dimension": dimension,
            "sample_sizes": list(sample_sizes),
            "repeats": repeats,
            "reg_low": reg_low,
            "reg_high": reg_high,
            "adaptive_min_samples": adaptive_min_samples,
            "seed": seed,
        },
        "table": rows,
        "summary": {
            "kmeans_mean_rmse": _rounded(np.mean(method_totals["kmeans"])),
            "gmm_mean_rmse": _rounded(np.mean(method_totals["gmm_low"])),
            "adaptive_mean_rmse": _rounded(np.mean(method_totals["adaptive"])),
            "eligible_gmm_improvement_pct": _rounded(np.mean(eligible_changes)) if eligible_changes else 0.0,
            "elapsed_ms": round((perf_counter() - started) * 1000.0, 2),
        },
        "visual": {
            "sample_size": visual_size,
            "points_2d": projection["points"],
            "labels": visual_labels.tolist(),
            "truth_2d": projection["truth"],
            "gmm_centroids_2d": projection["centroids"],
            "kmeans_centroids_2d": principal_projection(
                visual_features, centroids=visual_kmeans.centroids
            )["centroids"],
            "adaptive_centroids_2d": principal_projection(
                visual_features, centroids=visual_adaptive.centroids
            )["centroids"],
            "adaptive_method": visual_adaptive.method,
        },
    }


def run_uploaded_clustering(
    *,
    features: list[list[float]],
    n_clusters: int = 4,
    regularization: float = 0.01,
    regularization_alt: float = 0.05,
    adaptive_min_samples: int = 200,
    seed: int = 20261223,
    supplied_labels: list[int] | None = None,
) -> dict:
    matrix = np.asarray(features, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 4 or matrix.shape[1] < 2:
        raise ValueError("CSV must contain at least 4 rows and 2 numeric feature columns")
    if matrix.shape[0] > 5000 or matrix.shape[1] > 64:
        raise ValueError("CSV exceeds the demo limit of 5000 rows or 64 feature columns")
    if not np.isfinite(matrix).all():
        raise ValueError("CSV contains missing or non-finite values")
    n_clusters = int(n_clusters)
    if n_clusters < 2 or n_clusters > min(10, len(matrix) - 1):
        raise ValueError("number of clusters is invalid for the uploaded data")

    kmeans = fit_kmeans(matrix, n_clusters=n_clusters, seed=seed)
    gmm_low = fit_gmm(matrix, n_components=n_clusters, seed=seed, regularization=regularization)
    gmm_high = fit_gmm(matrix, n_components=n_clusters, seed=seed, regularization=regularization_alt)
    adaptive = fit_adaptive_prototypes(
        matrix,
        n_clusters=n_clusters,
        seed=seed,
        regularization=regularization,
        min_samples=adaptive_min_samples,
    )
    if gmm_low is None or not gmm_low.success or gmm_high is None or not gmm_high.success:
        raise ValueError("GMM fitting failed for the uploaded data")

    base_projection = principal_projection(matrix)
    projection = principal_projection(
        matrix,
        centroids=gmm_low.centroids,
    )
    return {
        "kind": "uploaded-features",
        "sample_count": int(matrix.shape[0]),
        "dimension": int(matrix.shape[1]),
        "n_clusters": n_clusters,
        "adaptive_method": adaptive.method,
        "points_2d": base_projection["points"],
        "labels": supplied_labels[: len(matrix)] if supplied_labels else kmeans.assignments.tolist(),
        "centroids_2d": {
            "kmeans": principal_projection(matrix, centroids=kmeans.centroids)["centroids"],
            "gmm_low": projection["centroids"],
            "gmm_high": principal_projection(matrix, centroids=gmm_high.centroids)["centroids"],
            "adaptive": principal_projection(matrix, centroids=adaptive.centroids)["centroids"],
        },
        "centroids": {
            "kmeans": np.round(kmeans.centroids, 5).tolist(),
            "gmm_low": np.round(gmm_low.centroids, 5).tolist(),
            "gmm_high": np.round(gmm_high.centroids, 5).tolist(),
            "adaptive": np.round(adaptive.centroids, 5).tolist(),
        },
    }
