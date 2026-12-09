"""The snap threshold measurement and its stopping rule."""

import numpy as np
import pytest
from comp309.predictor.snap import Measurement, choose_threshold, measure


def _line(counts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Nodes about 111 m apart along a meridian, with the given collision counts."""
    coordinates = np.column_stack(
        [np.full(len(counts), 43.0), np.arange(len(counts)) * 0.001 - 79.0],
    )
    return coordinates.astype(np.float64), np.asarray(counts, dtype=np.int64)


def test_first_threshold_keeps_every_node_and_moves_nothing() -> None:
    """N=1 is the reference row: every node is eligible, so no click moves."""
    coordinates, counts = _line([5, 4, 4, 1])
    spacing, measurements = measure(coordinates, counts)

    assert spacing > 0
    assert measurements[0].minimum_count == 1
    assert measurements[0].eligible_nodes == 4
    assert measurements[0].p95_metres == 0.0


def test_measurement_stops_at_the_first_threshold_past_spacing() -> None:
    """Stop at the first N over spacing; every earlier row is within it and loses nodes."""
    coordinates, counts = _line([5, 4, 4, 1])
    spacing, measurements = measure(coordinates, counts)

    assert measurements[-1].p95_metres > spacing
    assert all(row.p95_metres <= spacing for row in measurements[:-1])
    eligible = [row.eligible_nodes for row in measurements]
    assert eligible == sorted(eligible, reverse=True)


def test_choose_threshold_returns_the_largest_fitting_count() -> None:
    """Pick the largest N that still fits, not the first one that fits."""
    measurements = [
        Measurement(1, 4, 0.0),
        Measurement(2, 3, 50.0),
        Measurement(3, 2, 150.0),
    ]

    assert choose_threshold(100.0, measurements).minimum_count == 2


def test_choose_threshold_rejects_a_table_with_no_fitting_count() -> None:
    """Fail with a message rather than a bare max() on an empty sequence."""
    measurements = [Measurement(1, 4, 10.0)]

    with pytest.raises(ValueError, match="no minimum count"):
        choose_threshold(5.0, measurements)


def test_measure_rejects_an_empty_node_list() -> None:
    """An empty training frame has no spacing to measure against."""
    with pytest.raises(ValueError, match="no training nodes"):
        measure(np.empty((0, 2)), np.empty(0, dtype=np.int64))
