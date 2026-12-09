"""Print the snap threshold measured on stage 4's locked training split."""

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from comp309.predictor.snap import choose_threshold, measure

TRAIN_FILE: Final = Path("data/processed/train.csv.gz")
COORDINATES: Final = ["LAT_WGS84", "LONG_WGS84"]


def main() -> None:
    """Print the chosen threshold and measurement table for the modeling notes."""
    if not TRAIN_FILE.is_file():
        raise SystemExit(f"{TRAIN_FILE} not found; run `uv run comp309-predictor split` first")
    train = pd.read_csv(TRAIN_FILE)
    node_counts = train.groupby(COORDINATES).size()
    coordinates = node_counts.index.to_frame(index=False).to_numpy(dtype=np.float64)
    counts = node_counts.to_numpy(dtype=np.int64)
    spacing, measurements = measure(coordinates, counts)
    chosen = choose_threshold(spacing, measurements)
    print(f"Training collisions: {len(train):,}")
    print(f"95th-percentile nearest-distinct-node spacing: {spacing:.1f} m")
    print(f"Selected N: {chosen.minimum_count}")
    print("| N | Eligible nodes | 95th-percentile movement (m) |")
    print("| --- | --- | --- |")
    for row in measurements:
        print(f"| {row.minimum_count} | {row.eligible_nodes:,} | {row.p95_metres:.1f} |")


if __name__ == "__main__":
    main()
