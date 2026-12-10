"""Print the snap threshold measured on stage 4's locked training split."""

from typing import Final, cast

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR
from comp309.predictor.snap import choose_threshold, measure_counts
from comp309.predictor.stages.split import TRAIN_FILE

TRAIN_PATH: Final = PROCESSED_DIR / TRAIN_FILE
COORDINATES: Final = ["LAT_WGS84", "LONG_WGS84"]


def main() -> None:
    """Print the chosen threshold and measurement table for the modeling notes."""
    if not TRAIN_PATH.is_file():
        raise SystemExit(f"{TRAIN_PATH} not found; run `uv run comp309-predictor split` first")
    train = pd.read_csv(TRAIN_PATH)
    node_counts = cast("pd.Series", train.groupby(COORDINATES).size())
    spacing, measurements = measure_counts(node_counts)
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
