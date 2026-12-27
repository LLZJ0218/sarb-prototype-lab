from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sarb_lab.experiment import (
    DEFAULT_SAMPLE_SIZES,
    run_controlled_experiment,
    run_uploaded_clustering,
)


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MAX_REQUEST_BYTES = 6 * 1024 * 1024


class DemoHandler(SimpleHTTPRequestHandler):
    server_version = "SARBPrototypeLab/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("invalid Content-Length") from error
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("request body is empty or exceeds the 6 MB demo limit")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("request body must be valid UTF-8 JSON") from error
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self.send_json({"status": "ok", "service": "sarb-prototype-lab"})
            return
        if self.path == "/api/defaults":
            self.send_json(
                {
                    "dimension": 12,
                    "sample_sizes": list(DEFAULT_SAMPLE_SIZES),
                    "repeats": 12,
                    "reg_low": 0.01,
                    "reg_high": 0.05,
                    "adaptive_min_samples": 200,
                }
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path not in {"/api/experiment", "/api/cluster"}:
            self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            payload = self.read_json()
            if self.path == "/api/experiment":
                result = run_controlled_experiment(
                    dimension=_bounded_int(payload.get("dimension", 12), "dimension", 2, 64),
                    sample_sizes=payload.get("sample_sizes", DEFAULT_SAMPLE_SIZES),
                    repeats=_bounded_int(payload.get("repeats", 12), "repeats", 1, 100),
                    reg_low=_bounded_float(payload.get("reg_low", 0.01), "reg_low", 1e-8, 10.0),
                    reg_high=_bounded_float(payload.get("reg_high", 0.05), "reg_high", 1e-8, 10.0),
                    adaptive_min_samples=_bounded_int(
                        payload.get("adaptive_min_samples", 200),
                        "adaptive_min_samples",
                        4,
                        4000,
                    ),
                    seed=_bounded_int(payload.get("seed", 20261223), "seed", 1, 2_147_483_647),
                )
            else:
                labels = payload.get("labels")
                if labels is not None:
                    labels = [int(value) for value in labels]
                result = run_uploaded_clustering(
                    features=payload.get("features", []),
                    supplied_labels=labels,
                    n_clusters=_bounded_int(payload.get("n_clusters", 4), "n_clusters", 2, 10),
                    regularization=_bounded_float(
                        payload.get("regularization", 0.01), "regularization", 1e-8, 10.0
                    ),
                    regularization_alt=_bounded_float(
                        payload.get("regularization_alt", 0.05),
                        "regularization_alt",
                        1e-8,
                        10.0,
                    ),
                    adaptive_min_samples=_bounded_int(
                        payload.get("adaptive_min_samples", 200),
                        "adaptive_min_samples",
                        4,
                        5000,
                    ),
                    seed=_bounded_int(payload.get("seed", 20261223), "seed", 1, 2_147_483_647),
                )
            self.send_json(result)
        except (ValueError, TypeError) as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:  # Keep the local demo responsive and report actionable context.
            self.send_json(
                {"error": f"experiment failed: {type(error).__name__}: {error}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, format: str, *args) -> None:
        print(f"[web] {self.address_string()} - {format % args}")


def _bounded_int(value, name: str, minimum: int, maximum: int) -> int:
    number = int(value)
    if number < minimum or number > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return number


def _bounded_float(value, name: str, minimum: float, maximum: float) -> float:
    number = float(value)
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local SARB prototype lab")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"SARB Prototype Lab: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
