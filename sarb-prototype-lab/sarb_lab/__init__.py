"""Controlled prototype estimation tools for partial-label multi-label recognition."""

from .clustering import fit_adaptive_prototypes, fit_gmm, fit_kmeans
from .experiment import run_controlled_experiment
from .synthetic import make_mixture, sample_mixture

__all__ = [
    "fit_adaptive_prototypes",
    "fit_gmm",
    "fit_kmeans",
    "make_mixture",
    "run_controlled_experiment",
    "sample_mixture",
]
