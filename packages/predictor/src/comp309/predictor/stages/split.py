"""Stage 4 — write and lock the train and test partitions before fitting."""

import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.label import LABEL
from comp309.predictor.stages.clean import NATURAL_KEY, PROCESSED_DIR
from comp309.predictor.stages.features import (
    FEATURE_COLUMNS,
    FEATURES_FILE,
    SPLIT_COLUMNS,
    YEAR_COLUMN,
    write_gzip_csv,
)
from sklearn.model_selection import StratifiedShuffleSplit

TRAIN_FILE: Final = "train.csv.gz"
TEST_FILE: Final = "test.csv.gz"
SPLIT_METADATA_FILE: Final = "split_metadata.json"
SNAP_NODES_FILE: Final = "snap_nodes.json"
TEST_FRACTION: Final = 0.2
RANDOM_STATE: Final = 42
STRATIFY_COLUMNS: Final = (YEAR_COLUMN, LABEL)
COORDINATE_COLUMNS: Final = ("LAT_WGS84", "LONG_WGS84")
MIN_NODE_COLLISIONS: Final = 3  # docs/build/modeling.md#map-snap-threshold


def run() -> None:
    """Split the stage 3 feature frame and derive snap nodes from training rows."""
    source = PROCESSED_DIR / FEATURES_FILE
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} is missing. Run `uv run comp309-predictor features` first.",
        )

    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    missing = {*FEATURE_COLUMNS, *SPLIT_COLUMNS} - set(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing {sorted(missing)}. Rerun the features stage.")
    keys = frame[NATURAL_KEY].str.strip().str.upper()
    if keys.eq("").any() or keys.duplicated().any():
        raise ValueError(f"{source} must have one nonempty {NATURAL_KEY} per collision.")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(splitter.split(frame, frame.loc[:, list(STRATIFY_COLUMNS)]))
    train, test = frame.iloc[train_indices], frame.iloc[test_indices]

    coordinates = train.loc[:, list(COORDINATE_COLUMNS)].astype(float)
    counts = coordinates.groupby(list(COORDINATE_COLUMNS), sort=True).size()
    nodes = counts[counts >= MIN_NODE_COLLISIONS].index.tolist()

    with TemporaryDirectory(dir=PROCESSED_DIR) as directory:
        temporary = Path(directory)
        write_gzip_csv(train, temporary / TRAIN_FILE)
        write_gzip_csv(test, temporary / TEST_FILE)
        checksums = {}
        for filename in (TRAIN_FILE, TEST_FILE):
            with (temporary / filename).open("rb") as artifact:
                checksums[filename] = file_digest(artifact, "sha256").hexdigest()
        metadata = {
            "method": type(splitter).__name__,
            "n_splits": splitter.n_splits,
            "random_state": RANDOM_STATE,
            "stratify_columns": STRATIFY_COLUMNS,
            "train_fraction": 1 - TEST_FRACTION,
            "test_fraction": TEST_FRACTION,
            "train_rows": len(train),
            "test_rows": len(test),
            "sha256": checksums,
        }
        
        manifest = json.dumps(metadata, indent=2) + "\n"
        lock = PROCESSED_DIR / SPLIT_METADATA_FILE
        
        if lock.exists():
            if lock.read_text(encoding="utf-8") != manifest:
                raise RuntimeError(f"The proposed split differs from the locked split in {lock}.")
        else:
            if any((PROCESSED_DIR / name).exists() for name in (TRAIN_FILE, TEST_FILE)):
                raise RuntimeError(f"Existing partitions have no split metadata in {lock}.")
            (temporary / SPLIT_METADATA_FILE).write_text(manifest, encoding="utf-8")
            # Record the expected outputs before publishing either partition so a rerun
            # can complete an interrupted write without replacing the held-out file.
            (temporary / SPLIT_METADATA_FILE).rename(lock)

        for filename in (TRAIN_FILE, TEST_FILE):
            destination = PROCESSED_DIR / filename
            if not destination.exists():
                (temporary / filename).rename(destination)

        (temporary / SNAP_NODES_FILE).write_text(
            json.dumps(nodes, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (temporary / SNAP_NODES_FILE).replace(PROCESSED_DIR / SNAP_NODES_FILE)

    print(f"split: {len(train):,} train rows, {len(test):,} test rows; {lock}")
    print(f"snap nodes: {len(nodes):,} training nodes; {PROCESSED_DIR / SNAP_NODES_FILE}")
