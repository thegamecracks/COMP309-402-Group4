"""Stage 3 — select the model inputs and generate training snap nodes.

The matrix keeps the cleaned file's values as text rather than re-deriving them
from inferred dtypes. The node list groups by the exact pair, so the matrix has to
stay comparable to the cleaned file it came from character for character, and
reading the coordinates as floats would make that depend on pandas' float
formatting round-tripping: a property of the current snapshot, not of the
pipeline. The dtypes ``dataset.md`` §3.1 names come back in the ``Pipeline``'s
``clean`` step, which coerces every row stage 5 fits or scores, so no reader has
to trust the CSV text.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, write_gzip_csv
from comp309.predictor.stages.clean import CLEAN_FILE

COORDINATE_COLUMNS: Final = ("LAT_WGS84", "LONG_WGS84")
"""The exact pair the snap nodes group by; both are model inputs."""

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", *COORDINATE_COLUMNS)
FEATURES_FILE: Final = "features.csv.gz"
SNAP_NODES_FILE: Final = "snap_nodes.json"
TRAIN_END_YEAR: Final = 2024  # docs/data/dataset.md §3.8
MIN_NODE_COLLISIONS: Final = 3  # docs/build/modeling.md#map-snap-threshold


def run() -> None:
    """Read ``clean.csv.gz`` and write the matrix and the eligible training nodes."""
    source = PROCESSED_DIR / CLEAN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor clean` first.")

    columns = list(FEATURE_COLUMNS)
    # Preserve the cleaned CSV values exactly, including coordinate precision
    # (module docstring).
    cleaned = pd.read_csv(source, usecols=[*columns, "OCC_YEAR"], dtype=str, keep_default_na=False)
    matrix = features(cleaned)
    snap_nodes = nodes(cleaned)
    written = write(matrix, snap_nodes, PROCESSED_DIR)
    print(f"features: {len(matrix):,} rows, {len(columns)} columns; {written[0]}")
    print(f"snap nodes: {len(snap_nodes):,} training nodes; {written[1]}")


def features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Return the five model inputs in cleaned row order, keeping the cleaned text."""
    return cleaned.loc[:, list(FEATURE_COLUMNS)]


def nodes(cleaned: pd.DataFrame) -> list[tuple[float, float]]:
    """Return the training coordinate pairs with at least the minimum collision count."""
    coordinates = list(COORDINATE_COLUMNS)
    training_rows = cleaned["OCC_YEAR"].astype(int) <= TRAIN_END_YEAR
    training = cleaned.loc[training_rows, coordinates].astype(float)
    counts = training.groupby(coordinates, sort=True).size()
    return counts[counts >= MIN_NODE_COLLISIONS].index.tolist()


def write(
    matrix: pd.DataFrame,
    snap_nodes: list[tuple[float, float]],
    out_dir: Path,
) -> list[Path]:
    """Write both artifacts under ``out_dir``, byte-identically on a rerun.

    The temporary directory is the reason the two land together: a matrix
    written without the node list it was grouped from would describe a
    different network than the one the client snaps to.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = out_dir / FEATURES_FILE
    nodes_path = out_dir / SNAP_NODES_FILE
    with TemporaryDirectory(dir=out_dir) as directory:
        temporary_matrix = Path(directory) / FEATURES_FILE
        temporary_nodes = Path(directory) / SNAP_NODES_FILE
        write_gzip_csv(matrix, temporary_matrix)
        temporary_nodes.write_text(
            json.dumps(snap_nodes, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary_matrix.replace(matrix_path)
        temporary_nodes.replace(nodes_path)
    return [matrix_path, nodes_path]
