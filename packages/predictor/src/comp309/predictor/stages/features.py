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

import logging
from pathlib import Path
from time import perf_counter
from typing import Final

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, staging_dir, write_gzip_csv
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.stages.clean import CLEAN_FILE, NATURAL_KEY

log = logging.getLogger(__name__)

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
"""The five model inputs `dataset.md` §3.7 and ADR 0003 fix."""

SPLIT_COLUMNS: Final = (NATURAL_KEY, LABEL, SECONDARY_LABEL)
"""What stage 4 joins on and stratifies by; not model inputs (`modeling.md`)."""

FEATURES_FILE: Final = "features.csv.gz"
MATRIX_COLUMNS: Final = (*FEATURE_COLUMNS, *SPLIT_COLUMNS)


def run(*, processed_dir: Path = PROCESSED_DIR) -> None:
    """Write the model inputs, both labels, and the row key in cleaned row order."""
    started = perf_counter()
    source = processed_dir / CLEAN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor clean` first.")

    log.info("features: reading %s", source)
    # Preserve the cleaned CSV values exactly, including coordinate precision
    # (module docstring).
    cleaned = pd.read_csv(
        source,
        usecols=list(MATRIX_COLUMNS),
        dtype=str,
        keep_default_na=False,
    )
    matrix = features(cleaned)
    log.debug(
        "features: %s model inputs, %s split columns, %s rows",
        len(FEATURE_COLUMNS),
        len(SPLIT_COLUMNS),
        f"{len(matrix):,}",
    )
    destination = write(matrix, processed_dir)
    log.info(
        "features: %s rows, %s model inputs; %s in %.1fs",
        f"{len(matrix):,}",
        len(FEATURE_COLUMNS),
        destination,
        perf_counter() - started,
    )


def features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Return the model inputs, both labels, and the row key in cleaned row order."""
    return cleaned.loc[:, list(MATRIX_COLUMNS)]


def write(matrix: pd.DataFrame, out_dir: Path) -> Path:
    """Write the matrix under ``out_dir``, byte-identically on a rerun."""
    destination = out_dir / FEATURES_FILE
    with staging_dir(out_dir) as directory:
        write_gzip_csv(matrix, directory / FEATURES_FILE)
        (directory / FEATURES_FILE).replace(destination)
    # The gzip write is the stage's slow part, so the artifact names itself as it lands.
    log.info("features: wrote %s", destination)
    return destination
