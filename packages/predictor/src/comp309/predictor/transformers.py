"""Stateless transformers the stages and the fitted Pipeline share.

``docs/build/pipeline.md`` requires custom steps to be importable classes beside
``model.py``: pickle stores a class by reference, so a class defined in a stage
module or a notebook cannot be unpickled by the API.

Nothing here learns a statistic. Imputing, encoding, and scaling belong to the
``Pipeline`` that stage 5 fits, after stage 4 has written the split.
"""

from collections.abc import Sequence
from typing import Final, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from comp309.predictor.label import PARTICIPANTS
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import validate_data

__all__ = (
    "DATE_FORMAT",
    "FLOAT_COLUMNS",
    "INTEGER_COLUMNS",
    "MONTHS",
    "TEXT_COLUMNS",
    "UNKNOWN_TOKENS",
    "WEEKDAYS",
    "CollisionCleaner",
    "CyclicTimeEncoder",
    "canonical_token",
    "canonical_values",
)

DATE_FORMAT: Final = "%m/%d/%Y %I:%M:%S %p"
"""`dataset.md` §3.4: a bare ``to_datetime`` guesses on this column."""

INTEGER_COLUMNS: Final = ("OCC_YEAR", "OCC_HOUR")
FLOAT_COLUMNS: Final = ("LAT_WGS84", "LONG_WGS84", "x", "y")
TEXT_COLUMNS: Final = ("DIVISION", "HOOD_158", "NEIGHBOURHOOD_158", *PARTICIPANTS)

UNKNOWN_TOKENS: Final = {"n/r": "N/R", "nsa": "NSA"}
"""Placeholder spellings, lowercased for comparison, mapped to their canonical form."""

WEEKDAYS: Final = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
"""The ordinal weekday categories `CyclicTimeEncoder` expects."""

MONTHS: Final = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
"""The ordinal month categories `CyclicTimeEncoder` expects."""


class CollisionCleaner(BaseEstimator, TransformerMixin):
    """Coerce a collision frame to the dtypes the rest of the pipeline expects.

    Stateless, and deliberately blind to the row count: stage 2 runs it over the
    snapshot and stage 5 puts it first in the fitted ``Pipeline``, so a served
    row goes through the same code as a training row. Row exclusion and label
    derivation live in ``comp309.predictor.label`` instead, because they remove
    rows, which a step inside ``fit`` must not do.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> Self:  # noqa: N803 - sklearn's API
        """Return ``self``; there is nothing to learn."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803 - sklearn's API
        """Return a copy with parsed dates, numeric dtypes, and canonical tokens."""
        frame = X.copy()
        if "OCC_DATE" in frame:
            frame["OCC_DATE"] = _occurrence_date(frame["OCC_DATE"])
        for column in INTEGER_COLUMNS:
            if column in frame:
                frame[column] = pd.to_numeric(frame[column], errors="raise").astype("int16")
        for column in FLOAT_COLUMNS:
            if column in frame:
                frame[column] = pd.to_numeric(frame[column], errors="raise").astype("float64")
        for column in TEXT_COLUMNS:
            if column in frame:
                frame[column] = _canonical_unknowns(frame[column])
        return frame


class CyclicTimeEncoder(TransformerMixin, BaseEstimator):
    """Encode ordinal hour, weekday, and month values as sine and cosine pairs."""

    def fit(self, X: npt.ArrayLike, y: object = None) -> Self:  # noqa: N803 - sklearn's API
        """Validate the three ordinal time columns."""
        values = validate_data(self, X, dtype=np.float64)
        if values.shape[1] != 3:
            raise ValueError("cyclic time encoding needs hour, weekday, and month in that order")
        return self

    def transform(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:  # noqa: N803 - sklearn's API
        """Preserve the hour, weekday, and month cycles across their boundaries."""
        values = validate_data(self, X, dtype=np.float64, reset=False)
        angles = values * (2 * np.pi / np.array([24, 7, 12]))
        return np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape(-1, 6)

    def get_feature_names_out(
        self,
        input_features: Sequence[str] | None = None,
    ) -> npt.NDArray[np.str_]:
        """Name each encoded column for stage 6's feature-importance report."""
        names = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH") if input_features is None else input_features
        return np.array([f"{name}_{wave}" for name in names for wave in ("sin", "cos")])


def _occurrence_date(series: pd.Series) -> pd.Series:
    """Parse with the documented format and drop the clock.

    The clock component is local midnight rendered in UTC, always ``04:00`` or
    ``05:00`` (`dataset.md` §3.4), so it carries no time of day. ``OCC_HOUR`` is
    the only usable source of that.
    """
    parsed = pd.to_datetime(series, format=DATE_FORMAT, errors="raise")
    return parsed.dt.normalize()


def _canonical_unknowns(series: pd.Series) -> pd.Series:
    """Strip surrounding whitespace and settle the spelling of the placeholder tokens.

    The rewrite is a pure function of the value, so it runs over the distinct
    values rather than every row: a snapshot column repeats a few hundred
    spellings across hundreds of thousands of rows.
    """
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return series
    if series.empty:
        return series
    return series.map(canonical_values(series))


def canonical_values(series: pd.Series) -> dict[str, str]:
    """Map each distinct value of a text column to the spelling the cleaner settles on."""
    return {value: canonical_token(value) for value in pd.unique(series.dropna())}


def canonical_token(value: str) -> str:
    """Strip one value and settle it to the canonical spelling of its placeholder."""
    stripped = value.strip()
    return UNKNOWN_TOKENS.get(stripped.lower(), stripped)
