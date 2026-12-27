from __future__ import annotations

import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen

import numpy as np

import app
from sarb_lab.clustering import fit_adaptive_prototypes, fit_gmm, fit_kmeans, matched_centroid_rmse
from sarb_lab.experiment import run_controlled_experiment
from sarb_lab.synthetic import make_mixture, sample_mixture


class PrototypeAlgorithmTests(unittest.TestCase):
    def test_synthetic_distribution_shapes(self) -> None:
        distribution = make_mixture()
        features, labels = sample_mixture(distribution, sample_size=120, seed=1)
        self.assertEqual(features.shape, (120, 12))
        self.assertEqual(labels.shape, (120,))
        self.assertEqual(distribution.covariances.shape, (4, 12, 12))
        np.testing.assert_allclose(distribution.weights.sum(), 1.0)

    def test_all_clusterers_return_four_centroids(self) -> None:
        distribution = make_mixture()
        features, _ = sample_mixture(distribution, sample_size=240, seed=2)
        kmeans = fit_kmeans(features, n_clusters=4, seed=2)
        gmm = fit_gmm(features, n_components=4, seed=2, regularization=0.01)
        adaptive = fit_adaptive_prototypes(features, n_clusters=4, seed=2, regularization=0.01)
        self.assertEqual(kmeans.centroids.shape, (4, 12))
        self.assertIsNotNone(gmm)
        self.assertEqual(gmm.centroids.shape, (4, 12))
        self.assertEqual(adaptive.centroids.shape, (4, 12))
        self.assertGreater(matched_centroid_rmse(kmeans.centroids, distribution.means), 0.0)

    def test_adaptive_uses_kmeans_for_small_sample(self) -> None:
        features = np.random.default_rng(3).normal(size=(100, 12))
        result = fit_adaptive_prototypes(features, n_clusters=4, seed=3, regularization=0.01)
        self.assertEqual(result.method, "kmeans")

    def test_controlled_experiment_summary(self) -> None:
        result = run_controlled_experiment(sample_sizes=[100, 200], repeats=1)
        self.assertEqual([row["sample_size"] for row in result["table"]], [100, 200])
        self.assertEqual(result["table"][0]["adaptive"], result["table"][0]["kmeans"])
        self.assertEqual(len(result["visual"]["truth_2d"]), 4)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.DemoHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_health_endpoint(self) -> None:
        with urlopen(f"{self.base_url}/api/health", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertEqual(payload["status"], "ok")

    def test_experiment_endpoint(self) -> None:
        payload = json.dumps({"sample_sizes": [100, 200], "repeats": 1}).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/experiment",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
        self.assertEqual(result["kind"], "controlled-synthetic")
        self.assertEqual(len(result["table"]), 2)


if __name__ == "__main__":
    unittest.main()
