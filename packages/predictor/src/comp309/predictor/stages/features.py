"""Stage 3 — select model inputs and carry both labels and the row key.

The matrix keeps the cleaned file's values as text rather than re-deriving them
from inferred dtypes. Stage 4 stratifies on a label and joins on the row key, so
the matrix has to stay comparable to the cleaned file it came from character for
character, and reading the values back as floats would make that depend on pandas'
float formatting round-tripping: a property of the current snapshot, not of the
pipeline. The dtypes ``dataset.md`` §3.1 names come back in the ``Pipeline``'s
``clean`` step, which coerces every row stage 5 fits or scores, so no reader has
to trust the CSV text.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, write_gzip_csv
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.stages.clean import CLEAN_FILE, NATURAL_KEY

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
"""The five model inputs `dataset.md` §3.7 and ADR 0003 fix."""

SPLIT_COLUMNS: Final = (NATURAL_KEY, LABEL, SECONDARY_LABEL)
"""What stage 4 joins on and stratifies by; not model inputs (`modeling.md`)."""

FEATURES_FILE: Final = "features.csv.gz"
MATRIX_COLUMNS: Final = (*FEATURE_COLUMNS, *SPLIT_COLUMNS)


def run() -> None:
    """Write the model inputs, both labels, and the row key in cleaned row order."""
    source = PROCESSED_DIR / CLEAN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor clean` first.")

    # Preserve the cleaned CSV values exactly, including coordinate precision
    # (module docstring).
    cleaned = pd.read_csv(
        source,
        usecols=list(MATRIX_COLUMNS),
        dtype=str,
        keep_default_na=False,
    )
    matrix = features(cleaned)
    destination = write(matrix, PROCESSED_DIR)
    print(f"features: {len(matrix):,} rows, {len(FEATURE_COLUMNS)} model inputs; {destination}")


def features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Return the model inputs, both labels, and the row key in cleaned row order."""
    return cleaned.loc[:, list(MATRIX_COLUMNS)]


def write(matrix: pd.DataFrame, out_dir: Path) -> Path:
    """Write the matrix under ``out_dir``, byte-identically on a rerun."""
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / FEATURES_FILE
    with TemporaryDirectory(dir=out_dir) as directory:
        temporary_file = Path(directory) / FEATURES_FILE
        write_gzip_csv(matrix, temporary_file)
        temporary_file.replace(destination)
    return destination
