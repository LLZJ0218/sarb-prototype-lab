from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticDistribution:
    means: np.ndarray
    covariances: np.ndarray
    weights: np.ndarray
    dimension: int


def make_mixture(seed: int = 20261223, dimension: int = 12) -> SyntheticDistribution:
    """Build the anisotropic, unequal-weight mixture used by the paper."""
    if dimension < 2:
        raise ValueError("dimension must be at least 2")

    rng = np.random.default_rng(seed)
    means = np.zeros((4, dimension), dtype=float)
    means[:, :2] = np.array(
        [
            [-2.2, -1.0],
            [1.5, -1.4],
            [0.2, 2.0],
            [3.3, 1.3],
        ]
    )
    weights = np.array([0.50, 0.27, 0.16, 0.07], dtype=float)
    scales = np.array([1.35, 0.75, 0.45, 0.22], dtype=float)

    rotation, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    eigenvalues = np.geomspace(3.2, 0.18, dimension)
    covariances = np.stack(
        [rotation @ np.diag(eigenvalues * scale**2) @ rotation.T for scale in scales]
    )
    return SyntheticDistribution(
        means=means,
        covariances=covariances,
        weights=weights,
        dimension=dimension,
    )


def sample_mixture(
    distribution: SyntheticDistribution,
    sample_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if sample_size < 4:
        raise ValueError("sample_size must be at least the number of components")

    rng = np.random.default_rng(seed)
    labels = rng.choice(
        len(distribution.weights),
        size=sample_size,
        p=distribution.weights,
    )
    features = np.empty((sample_size, distribution.dimension), dtype=float)
    for component in range(len(distribution.weights)):
        indices = np.flatnonzero(labels == component)
        if len(indices):
            features[indices] = rng.multivariate_normal(
                distribution.means[component],
                distribution.covariances[component],
                size=len(indices),
            )
    return features, labels
