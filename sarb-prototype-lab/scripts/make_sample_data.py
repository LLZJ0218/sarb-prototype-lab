from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sarb_lab.synthetic import make_mixture, sample_mixture


def main() -> None:
    output = ROOT / "sample_data" / "demo_features.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    distribution = make_mixture()
    features, labels = sample_mixture(distribution, sample_size=320, seed=20261224)
    headers = ["id"] + [f"feature_{index + 1}" for index in range(distribution.dimension)] + ["cluster"]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for index, (row, label) in enumerate(zip(features, labels), start=1):
            writer.writerow([index, *[f"{value:.6f}" for value in row], int(label)])
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
