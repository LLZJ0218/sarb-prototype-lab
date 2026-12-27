from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sarb_lab.experiment import run_controlled_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the controlled prototype RMSE experiment")
    parser.add_argument("--dimension", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()

    result = run_controlled_experiment(
        dimension=args.dimension,
        repeats=args.repeats,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "controlled_experiment.json"
    csv_path = args.output_dir / "prototype_rmse.csv"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = ["sample_size", "kmeans", "gmm_low", "gmm_high", "adaptive", "gmm_change_pct"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result["table"])

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
