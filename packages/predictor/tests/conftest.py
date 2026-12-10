"""Fixtures shared by the predictor's tests."""

import pandas as pd
import pytest
from comp309.predictor.data import load_raw
from comp309.predictor.stages.clean import CleanStats, clean


@pytest.fixture(scope="session")
def raw_snapshot() -> pd.DataFrame:
    """Read the committed snapshot once, for every test that asserts against it.

    Parsing 841k rows is the cost of these tests rather than the behaviour they
    check, so the tests share one read. Treat the frame as read-only.
    """
    return load_raw()


@pytest.fixture(scope="session")
def cleaned_snapshot(raw_snapshot: pd.DataFrame) -> tuple[pd.DataFrame, CleanStats]:
    """Clean the committed snapshot once, for every test that starts from stage 2.

    Stage 2's counts, stage 3's artifacts, and the doc checks all read the same
    841k rows, so each of them cleaning it again would only repeat that work.
    Treat the frame as read-only.
    """
    return clean(raw_snapshot)
