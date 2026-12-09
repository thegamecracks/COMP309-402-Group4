"""Stage 3 — select model inputs and carry the metadata needed by stage 4."""

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.label import LABEL
from comp309.predictor.stages.clean import CLEAN_FILE, NATURAL_KEY, PROCESSED_DIR

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
FEATURES_FILE: Final = "features.csv.gz"
YEAR_COLUMN: Final = "OCC_YEAR"
SPLIT_COLUMNS: Final = (NATURAL_KEY, YEAR_COLUMN, LABEL)


def write_gzip_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write gzip with a fixed mtime and no embedded name for byte-identical reruns."""
    with (
        path.open("wb") as handle,
        gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=9, mtime=0) as archive,
    ):
        frame.to_csv(archive, index=False, lineterminator="\n")


def run() -> None:
    """Write the model inputs and split metadata in cleaned row order."""
    source = PROCESSED_DIR / CLEAN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor clean` first.")

    columns = [*FEATURE_COLUMNS, *SPLIT_COLUMNS]
    # Preserve the cleaned CSV values exactly, including coordinate precision.
    cleaned = pd.read_csv(source, usecols=columns, dtype=str, keep_default_na=False)
    features = cleaned.loc[:, columns]
    destination = PROCESSED_DIR / FEATURES_FILE
    with TemporaryDirectory(dir=PROCESSED_DIR) as directory:
        temporary_file = Path(directory) / FEATURES_FILE
        write_gzip_csv(features, temporary_file)
        temporary_file.replace(destination)
    print(f"features: {len(features):,} rows, {len(FEATURE_COLUMNS)} model inputs; {destination}")
