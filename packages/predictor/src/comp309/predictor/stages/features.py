"""Stage 3 — select the model inputs and generate training snap nodes.

The matrix keeps the cleaned file's values as text. Rewriting the coordinates as
floats would reformat them, and the node list groups by the exact pair, so a
reformatted pair would no longer match the cleaned frame it came from. The dtypes
``dataset.md`` §3.1 names come back in the ``Pipeline``'s ``clean`` step, which
coerces every row stage 5 fits or scores, so no reader has to trust the CSV text.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.stages.clean import CLEAN_FILE, PROCESSED_DIR

COORDINATE_COLUMNS: Final = ("LAT_WGS84", "LONG_WGS84")
"""The exact pair the snap nodes group by; both are model inputs."""

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", *COORDINATE_COLUMNS)
FEATURES_FILE: Final = "features.csv.gz"
SNAP_NODES_FILE: Final = "snap_nodes.json"
TRAIN_END_YEAR: Final = 2024  # docs/data/dataset.md §3.8
MIN_NODE_COLLISIONS: Final = 3  # docs/build/modeling.md#map-snap-threshold


def run() -> None:
    """Write the five raw features in cleaned row order and the eligible training nodes."""
    source = PROCESSED_DIR / CLEAN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor clean` first.")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    columns = list(FEATURE_COLUMNS)
    # Preserve the cleaned CSV values exactly, including coordinate precision
    # (module docstring).
    cleaned = pd.read_csv(source, usecols=[*columns, "OCC_YEAR"], dtype=str, keep_default_na=False)
    features = cleaned.loc[:, columns]
    coordinate_columns = list(COORDINATE_COLUMNS)
    training_rows = cleaned["OCC_YEAR"].astype(int) <= TRAIN_END_YEAR
    training_coordinates = cleaned.loc[training_rows, coordinate_columns].astype(float)
    counts = training_coordinates.groupby(coordinate_columns, sort=True).size()
    nodes = counts[counts >= MIN_NODE_COLLISIONS].index.tolist()

    destination = PROCESSED_DIR / FEATURES_FILE
    node_destination = PROCESSED_DIR / SNAP_NODES_FILE
    with TemporaryDirectory(dir=PROCESSED_DIR) as directory:
        temporary_file = Path(directory) / FEATURES_FILE
        temporary_nodes = Path(directory) / SNAP_NODES_FILE
        features.to_csv(
            temporary_file,
            index=False,
            lineterminator="\n",
            compression={"method": "gzip", "mtime": 0},
        )
        temporary_nodes.write_text(json.dumps(nodes, allow_nan=False) + "\n", encoding="utf-8")
        temporary_file.replace(destination)
        temporary_nodes.replace(node_destination)
    print(f"features: {len(features):,} rows, {len(columns)} columns; {destination}")
    print(f"snap nodes: {len(nodes):,} training nodes; {node_destination}")
