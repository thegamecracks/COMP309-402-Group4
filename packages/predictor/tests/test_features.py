"""Stage 3's feature selection, its node rule, and its two written artifacts."""

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.stages import STAGES
from comp309.predictor.stages.clean import CLEAN_FILE, COLUMN_ORDER, write as write_clean
from comp309.predictor.stages.features import (
    COORDINATE_COLUMNS,
    FEATURES_FILE,
    MIN_NODE_COLLISIONS,
    SNAP_NODES_FILE,
    features,
    nodes,
    run,
    write,
)

DOCUMENTED_FEATURES = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
"""`dataset.md` §3.7 and ADR 0003, written out rather than imported.

Naming the five here rather than asserting against `FEATURE_COLUMNS` is the
point: an edited constant would edit the expectation with it.
"""

SNAPSHOT_ROWS = 699_821
"""`cleaning.md`'s kept-row count, which the matrix must reproduce row for row."""


def _row(**overrides: str) -> dict[str, str]:
    """One cleaned row, in the text form stage 3 reads out of `clean.csv.gz`."""
    row: dict[str, str] = {
        "EVENT_UNIQUE_ID": "GO-1",
        "OCC_DATE": "2024-01-01",
        "OCC_YEAR": "2024",
        "OCC_MONTH": "January",
        "OCC_DOW": "Monday",
        "OCC_HOUR": "8",
        "DIVISION": "D11",
        "NEIGHBOURHOOD_158": "A (1)",
        "LAT_WGS84": "43.70000",
        "LONG_WGS84": "-79.40000",
        LABEL: "0",
        SECONDARY_LABEL: "0",
    }
    row.update(overrides)
    return row


def _cleaned(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return a cleaned frame with stage 2's columns, in stage 2's order."""
    return pd.DataFrame(rows).loc[:, list(COLUMN_ORDER)]


def _matrix_and_nodes(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[tuple[float, float]]]:
    cleaned = _cleaned(rows)
    return features(cleaned), nodes(cleaned)


def test_the_matrix_carries_exactly_the_documented_features() -> None:
    """The issue's "no extras": five inputs, and nothing else rides along."""
    matrix, _ = _matrix_and_nodes([_row()])

    assert tuple(matrix.columns) == DOCUMENTED_FEATURES


def test_the_matrix_keeps_the_cleaned_rows_and_their_text() -> None:
    """Rows stay in cleaned order, and coordinates are not reformatted by a round trip."""
    matrix, _ = _matrix_and_nodes(
        [
            _row(EVENT_UNIQUE_ID="GO-1", OCC_HOUR="8", LAT_WGS84="43.70000"),
            _row(EVENT_UNIQUE_ID="GO-2", OCC_HOUR="17", LAT_WGS84="43.8", LONG_WGS84="-79.1"),
        ],
    )

    assert matrix["OCC_HOUR"].to_list() == ["8", "17"]
    assert matrix["LAT_WGS84"].to_list() == ["43.70000", "43.8"]


def test_a_pair_below_the_minimum_count_is_not_a_node() -> None:
    """`modeling.md` §Map snap threshold: keep the pairs with at least N collisions."""
    assert MIN_NODE_COLLISIONS >= 2, "the fixture needs a count below the minimum to leave out"
    rows = [_row(EVENT_UNIQUE_ID=f"GO-{index}") for index in range(MIN_NODE_COLLISIONS)]
    rows += [
        _row(EVENT_UNIQUE_ID=f"GO-quiet-{index}", LAT_WGS84="43.9", LONG_WGS84="-79.9")
        for index in range(MIN_NODE_COLLISIONS - 1)
    ]

    _, snap_nodes = _matrix_and_nodes(rows)

    assert {tuple(pair) for pair in snap_nodes} == {(43.7, -79.4)}


def test_a_rerun_writes_the_same_bytes(tmp_path: Path) -> None:
    """C5: an artifact that changes between runs cannot be cited."""
    matrix, snap_nodes = _matrix_and_nodes([_row()])

    first = write(matrix, snap_nodes, tmp_path / "first")
    second = write(matrix, snap_nodes, tmp_path / "second")

    for left, right in zip(first, second, strict=True):
        assert left.name == right.name
        assert left.read_bytes() == right.read_bytes()


def test_the_artifacts_round_trip(tmp_path: Path) -> None:
    """Both files are artifacts the next stage reads, not in-memory objects."""
    matrix, snap_nodes = _matrix_and_nodes(
        [_row(EVENT_UNIQUE_ID=f"GO-{index}") for index in range(MIN_NODE_COLLISIONS)],
    )
    out_dir = tmp_path / "processed"

    written = write(matrix, snap_nodes, out_dir)

    assert [path.name for path in written] == [FEATURES_FILE, SNAP_NODES_FILE]
    with gzip.open(out_dir / FEATURES_FILE) as handle:
        reloaded = pd.read_csv(handle, dtype=str, keep_default_na=False)
    assert tuple(reloaded.columns) == DOCUMENTED_FEATURES
    assert reloaded.to_dict("records") == matrix.to_dict("records")
    stored = json.loads((out_dir / SNAP_NODES_FILE).read_text())
    assert {tuple(pair) for pair in stored} == {tuple(pair) for pair in snap_nodes}


def test_a_missing_cleaned_file_names_the_stage_to_run_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail with the stage that produces the input, not with a bare path error."""
    monkeypatch.setattr("comp309.predictor.stages.features.PROCESSED_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="comp309-predictor clean"):
        run()


def test_features_is_registered_after_clean() -> None:
    """Stage 3 reads stage 2's artifact, so the chain runs it second."""
    names = [stage.name for stage in STAGES]

    assert names.index("clean") < names.index("features")


def test_the_artifacts_are_built_from_the_committed_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleaned_snapshot: tuple[pd.DataFrame, Any],
) -> None:
    """The wiring from `clean.csv.gz` to both artifacts, over the real rows."""
    frame, stats = cleaned_snapshot
    write_clean(frame, stats, tmp_path)
    monkeypatch.setattr("comp309.predictor.stages.features.PROCESSED_DIR", tmp_path)

    run()

    matrix = pd.read_csv(tmp_path / FEATURES_FILE, dtype=str, keep_default_na=False)
    assert tuple(matrix.columns) == DOCUMENTED_FEATURES
    assert len(matrix) == len(frame) == SNAPSHOT_ROWS
    # The matrix is the cleaned file's five columns, value for value: the stage
    # selects and reorders rows, it does not reformat what stage 2 wrote.
    cleaned_text = pd.read_csv(tmp_path / CLEAN_FILE, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(matrix, cleaned_text.loc[:, list(DOCUMENTED_FEATURES)])

    snap_nodes = json.loads((tmp_path / SNAP_NODES_FILE).read_text())
    counts = frame.groupby(list(COORDINATE_COLUMNS)).size()
    pairs = {tuple(pair) for pair in snap_nodes}
    # Every node is a real pair, and every node really clears the minimum.
    assert pairs <= {tuple(pair) for pair in counts.index}
    for pair in pairs:
        assert counts[pair] >= MIN_NODE_COLLISIONS
    # The rule has to bite: the busiest pair qualifies, and the list is not the
    # whole network. Neither claim recomputes the filtered list.
    busiest = counts.idxmax()
    assert isinstance(busiest, tuple)
    assert busiest in pairs
    assert len(pairs) < len(counts)
