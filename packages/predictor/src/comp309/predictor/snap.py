"""The snap threshold measurement behind the client's node list.

The measurement is a C5 figure: ``modeling.md`` cites it and stage 5 stores the
nodes it selects. It reads the locked training split, so it never re-derives the
split (ADR 0004).
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.neighbors import BallTree

__all__ = (
    "EARTH_RADIUS_M",
    "TAIL_PERCENTILE",
    "Measurement",
    "choose_threshold",
    "measure",
    "measure_counts",
)

EARTH_RADIUS_M: Final = 6_371_000
TAIL_PERCENTILE: Final = 95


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
    if counts.size == 0:
        raise ValueError("no training nodes to measure")
    if coordinates.shape[0] < 2:
        raise ValueError("need at least two training nodes to measure spacing")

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


def measure_counts(counts: pd.Series) -> tuple[float, list[Measurement]]:
    """Measure node spacing and movement from per-node collision counts."""
    coordinates = counts.index.to_frame(index=False).to_numpy(dtype=np.float64)
    return measure(coordinates, counts.to_numpy(dtype=np.int64))


def choose_threshold(spacing: float, measurements: list[Measurement]) -> Measurement:
    """Return the largest minimum count whose movement stays within the spacing."""
    within = [row for row in measurements if row.p95_metres <= spacing]
    if not within:
        raise ValueError("no minimum count stays within the measured node spacing")
    return max(within, key=lambda row: row.minimum_count)
