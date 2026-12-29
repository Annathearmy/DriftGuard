"""Generate one synthetic stream and save CSV data plus ground-truth metadata."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from driftguard.data import generate_synthetic_stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drift-type", choices=["abrupt", "gradual", "incremental", "recurring"], default="abrupt")
    parser.add_argument("--n-samples", type=int, default=6000)
    parser.add_argument("--n-features", type=int, default=4)
    parser.add_argument("--anomaly-fraction", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stream = generate_synthetic_stream(
        n_samples=args.n_samples,
        n_features=args.n_features,
        drift_type=args.drift_type,
        anomaly_fraction=args.anomaly_fraction,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{args.drift_type}_seed_{args.seed}.csv"
    metadata_path = args.output_dir / f"{args.drift_type}_seed_{args.seed}_metadata.json"

    header = ["time_index", *stream.feature_names, "anomaly_label", "regime_id"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, row in enumerate(stream.X):
            writer.writerow(
                [index, *[f"{value:.10f}" for value in row], int(stream.anomaly_labels[index]), int(stream.regime_ids[index])]
            )

    metadata = {
        "description": "Synthetic multivariate stream; not real industrial sensor data.",
        "drift_type": stream.drift_type,
        "n_samples": stream.n_samples,
        "n_features": stream.n_features,
        "seed": stream.seed,
        "anomaly_count": int(stream.anomaly_labels.sum()),
        "anomaly_fraction_requested": args.anomaly_fraction,
        "feature_names": list(stream.feature_names),
        "drift_events": [event.to_dict() for event in stream.drift_events],
        "label_usage_warning": (
            "anomaly_label and regime_id are ground truth for evaluation only; do not feed them into detectors or updates."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved stream:   {csv_path}")
    print(f"Saved metadata:{metadata_path}")
    print(f"Shape: {stream.X.shape}; anomalies: {int(stream.anomaly_labels.sum())}")
    print(f"Drift events: {[event.to_dict() for event in stream.drift_events]}")


if __name__ == "__main__":
    main()
