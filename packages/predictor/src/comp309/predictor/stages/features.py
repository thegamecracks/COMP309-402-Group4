"""Stage 3 — select the five model inputs from the cleaned snapshot."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.stages.clean import CLEAN_FILE, PROCESSED_DIR

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
FEATURES_FILE: Final = "features.csv.gz"


def run() -> None:
    """Write unencoded features in model input order, preserving the cleaned row order."""
    source = PROCESSED_DIR / CLEAN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor clean` first.")

    columns = list(FEATURE_COLUMNS)
    # Preserve the cleaned CSV values exactly, including coordinate precision.
    cleaned = pd.read_csv(source, usecols=columns, dtype=str, keep_default_na=False)
    features = cleaned.loc[:, columns]
    destination = PROCESSED_DIR / FEATURES_FILE
    with TemporaryDirectory(dir=PROCESSED_DIR) as directory:
        temporary_file = Path(directory) / FEATURES_FILE
        features.to_csv(
            temporary_file,
            index=False,
            lineterminator="\n",
            compression={"method": "gzip", "mtime": 0},
        )
        temporary_file.replace(destination)
    print(f"features: {len(features):,} rows, {len(columns)} columns; {destination}")
