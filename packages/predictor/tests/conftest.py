"""Fixtures shared by the predictor's tests."""

import pandas as pd
import pytest
from comp309.predictor.data import load_raw


@pytest.fixture(scope="session")
def raw_snapshot() -> pd.DataFrame:
    """Read the committed snapshot once, for every test that asserts against it.

    Parsing 841k rows is the cost of these tests rather than the behaviour they
    check, so the tests share one read. Treat the frame as read-only.
    """
    return load_raw()
