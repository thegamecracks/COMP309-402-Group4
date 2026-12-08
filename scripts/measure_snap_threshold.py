"""Derive the map snap threshold from the cleaned temporal training partition."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from comp309.predictor.data import load_raw
from comp309.predictor.stages.clean import clean
from sklearn.neighbors import BallTree

TRAIN_END_YEAR = 2024  # docs/data/dataset.md §3.8
COORDINATES = ["LAT_WGS84", "LONG_WGS84"]
EARTH_RADIUS_M = 6_371_000
TAIL_PERCENTILE = 95


@dataclass(frozen=True)
class Measurement:
    """Coverage and movement when the client uses a given minimum collision count."""

    minimum_count: int
    eligible_nodes: int
    p95_metres: float


def measure(
    coordinates: npt.NDArray[np.float64],
    counts: npt.NDArray[np.int64],
) -> tuple[float, list[Measurement]]:
    """Measure each threshold through the first one exceeding upper-tail node spacing."""
    nodes = np.radians(coordinates)
    # The first neighbour is the node itself. The second gives the spacing to another node.
    neighbour_distances, _ = BallTree(nodes, metric="haversine").query(nodes, k=2)
    spacing = float(np.percentile(neighbour_distances[:, 1], TAIL_PERCENTILE) * EARTH_RADIUS_M)

    measurements = []
    for minimum_count in range(1, int(counts.max()) + 1):
        eligible = nodes[counts >= minimum_count]
        distances, _ = BallTree(eligible, metric="haversine").query(nodes, k=1)
        p95_metres = float(np.percentile(distances[:, 0], TAIL_PERCENTILE) * EARTH_RADIUS_M)
        measurements.append(Measurement(minimum_count, len(eligible), p95_metres))
        # Increasing N can only remove eligible nodes and increase nearest-node distances.
        if p95_metres > spacing:
            break
    return spacing, measurements


def main() -> None:
    """Print the chosen threshold and measurement table for the modeling notes."""
    cleaned, _ = clean(load_raw())
    train = cleaned.loc[cleaned["OCC_YEAR"] <= TRAIN_END_YEAR]
    node_counts = train.groupby(COORDINATES).size()
    coordinates = node_counts.index.to_frame(index=False).to_numpy(dtype=np.float64)
    spacing, measurements = measure(coordinates, node_counts.to_numpy(dtype=np.int64))
    chosen = max(
        (row for row in measurements if row.p95_metres <= spacing),
        key=lambda row: row.minimum_count,
    )
    print(f"Training collisions: {len(train):,}")
    print(f"95th-percentile nearest-distinct-node spacing: {spacing:.1f} m")
    print(f"Selected N: {chosen.minimum_count}")
    print("| N | Eligible nodes | 95th-percentile movement (m) |")
    print("| --- | --- | --- |")
    for row in measurements:
        print(f"| {row.minimum_count} | {row.eligible_nodes:,} | {row.p95_metres:.1f} |")


if __name__ == "__main__":
    main()
