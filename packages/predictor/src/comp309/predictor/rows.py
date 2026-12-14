"""Stage 6's sample of the locked test partition, and the rows the API serves.

A client offers held-out rows so a reader can predict one and see the decision beside
the row's true label (`docs/build/api.md`). Those rows travel in ``models/test-rows.json``
rather than being read from ``data/processed/``, because that directory is not shipped:
a checkout that can serve a model can serve the rows it was measured on, or it can serve
neither.

The file carries the split's own record instead of a second copy of it. ``test`` is the
:class:`~comp309.predictor.evaluation.LockedTest` the manifest holds, and the registry
loader refuses a directory where the two disagree, so a table of rows and a table of
scores cannot describe different partitions.

Nothing here names a location beyond the offset road-intersection coordinates the dataset
releases, so a served row stays inside what `docs/brief/scope.md` C1 allows.
"""

from pathlib import Path
from typing import Final, Self

import numpy as np
import pandas as pd
from comp309.predictor.artifacts import Artifact, Count
from comp309.predictor.columns import FEATURE_COLUMNS
from comp309.predictor.evaluation import LockedTest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import RANDOM_STATE
from pydantic import model_validator

__all__ = (
    "LABELS",
    "SAMPLE_SIZE",
    "SampleRow",
    "TestRows",
    "read_test_rows",
    "sample_rows",
)

LABELS: Final = (LABEL, SECONDARY_LABEL)
"""Both true labels a row carries, in the order :class:`SampleRow` reports them."""

SAMPLE_SIZE: Final = 250
"""How many rows the artifact holds: enough to scroll through, small enough for one response."""


class SampleRow(Artifact):
    """One held-out row: the five model inputs, and both of its true labels.

    The five fields are ``POST /api/decisions/all``'s own, so a client fills the request
    by copying the row and nothing is lost between the artifact and the prediction it
    reproduces. The labels are booleans keyed by the manifest's label names, so a caller
    compares one against the candidate's ``label`` rather than parsing a decision string.
    """

    index: Count
    """The row's position in the locked test partition, so a reader can find it again."""

    OCC_HOUR: int
    OCC_DOW: str
    OCC_MONTH: str
    LAT_WGS84: float
    LONG_WGS84: float

    VRU: bool
    BICYCLE: bool


class TestRows(Artifact):
    """The sample, and the split it was drawn from.

    ``test`` is the manifest's own summary, so the client can caption the table with the
    digest its scores were measured on, and the registry loader can refuse a sample that
    came from anywhere else.
    """

    __test__ = False
    # pytest collects classes whose name starts with ``Test``; this is an artifact.

    test: LockedTest
    seed: int
    """The seed the draw used, so the file explains how to reproduce it."""
    sampled: Count
    """How many rows were drawn; equal to ``len(rows)``, which the schema checks."""
    rows: tuple[SampleRow, ...]

    @model_validator(mode="after")
    def _ordered_and_inside_the_split(self) -> Self:
        indices = [row.index for row in self.rows]
        if len(self.rows) != self.sampled:
            raise ValueError(f"sampled is {self.sampled}, but the file holds {len(self.rows)} rows")
        if len(indices) != len(set(indices)):
            raise ValueError("rows repeat an index")
        if indices != sorted(indices):
            raise ValueError("rows are not ordered by index")
        if indices and indices[-1] >= self.test.rows:
            raise ValueError(f"index {indices[-1]} is outside the {self.test.rows} test rows")
        return self


def sample_rows(
    frame: pd.DataFrame,
    *,
    count: int = SAMPLE_SIZE,
    seed: int = RANDOM_STATE,
) -> tuple[SampleRow, ...]:
    """Draw an even share of positive and negative rows from the locked test partition.

    ``VRU`` is positive on 4.6% of the split, so an unbiased draw would leave a reader
    clicking through mostly negatives to find a collision worth showing. Half the sample
    is positive instead, which makes the label a fact about the sample rather than a rate
    the table would otherwise imply it measured.

    The draw is deterministic for a given frame, count, and seed, and the rows are returned
    ordered by ``index`` so a rerun rewrites the file identically (C5).

    :param frame: The test partition, read from the file stage 4 locked. A row's
        ``index`` is its position in this frame, which is why a filtered or reordered
        frame must not be passed.
    :param count: How many rows to draw, split evenly between the two outcomes.
    :param seed: The seed of the draw.
    :returns: The sampled rows, ordered by index.
    :raises ValueError: When the count is not positive, or the frame lacks a column.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, not {count}")
    missing = {*FEATURE_COLUMNS, *LABELS} - set(frame.columns)
    if missing:
        raise ValueError(f"the frame is missing {sorted(missing)}")

    labels = frame.loc[:, list(LABELS)].to_numpy(dtype=bool)
    positive = np.flatnonzero(labels[:, 0])
    negative = np.flatnonzero(~labels[:, 0])
    draw = np.random.default_rng(seed)
    chosen = [
        *draw.choice(positive, size=min(count // 2, len(positive)), replace=False),
        *draw.choice(negative, size=min(count - count // 2, len(negative)), replace=False),
    ]
    return tuple(
        _sample_row(frame.iloc[position], int(position), labels[position])
        for position in sorted(int(position) for position in chosen)
    )


def read_test_rows(path: Path) -> TestRows:
    """Read the sample stage 6 published.

    :raises pydantic.ValidationError: When the file is not the schema above.
    """
    return TestRows.model_validate_json(path.read_bytes())


def _sample_row(record: pd.Series, index: int, labels: np.ndarray) -> SampleRow:
    """Build one row from the frame's record and its position."""
    return SampleRow(
        index=index,
        OCC_HOUR=int(record["OCC_HOUR"]),
        OCC_DOW=str(record["OCC_DOW"]),
        OCC_MONTH=str(record["OCC_MONTH"]),
        LAT_WGS84=float(record["LAT_WGS84"]),
        LONG_WGS84=float(record["LONG_WGS84"]),
        VRU=bool(labels[0]),
        BICYCLE=bool(labels[1]),
    )
