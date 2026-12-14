"""The dataset's column names, in the one module every stage reads them from.

A column name is a fact about ``dataset.md``, not about the stage that happened
to need it first. Stage 2 writes the cleaned file, stage 3 selects the model
inputs from it, stage 4 joins and stratifies on the row key, and stages 5 and 6
fit and score those same five inputs, so a name that lived in one stage module
would make the chain's order the import graph. It lives here instead, and every
stage imports downward.

``docs/data/dataset.md`` §3.7 and ADR 0003 fix the model inputs, and
``docs/build/modeling.md`` says why the row key and the labels travel beside
them without being inputs.
"""

from typing import Final

from comp309.predictor.label import LABEL, SECONDARY_LABEL

__all__ = (
    "COLUMN_ORDER",
    "COORDINATE_COLUMNS",
    "FEATURE_COLUMNS",
    "MATRIX_COLUMNS",
    "NATURAL_KEY",
    "SPLIT_COLUMNS",
)

NATURAL_KEY: Final = "EVENT_UNIQUE_ID"
"""`dataset.md` §3.3: unique per occurrence, and compared case-insensitively."""

COLUMN_ORDER: Final = (
    NATURAL_KEY,
    "OCC_DATE",
    "OCC_YEAR",
    "OCC_MONTH",
    "OCC_DOW",
    "OCC_HOUR",
    "DIVISION",
    "NEIGHBOURHOOD_158",
    "LAT_WGS84",
    "LONG_WGS84",
    LABEL,
    SECONDARY_LABEL,
)
"""The cleaned file's columns, in order. Stage 3 selects its five from here."""

FEATURE_COLUMNS: Final = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
"""The five model inputs `dataset.md` §3.7 and ADR 0003 fix."""

COORDINATE_COLUMNS: Final = ("LAT_WGS84", "LONG_WGS84")
"""The two inputs that place a collision, as `(latitude, longitude)` (ADR 0003)."""

SPLIT_COLUMNS: Final = (NATURAL_KEY, LABEL, SECONDARY_LABEL)
"""What stage 4 joins on and stratifies by; not model inputs (`modeling.md`)."""

MATRIX_COLUMNS: Final = (*FEATURE_COLUMNS, *SPLIT_COLUMNS)
"""The feature frame stage 3 writes: the inputs, both labels, and the row key."""
