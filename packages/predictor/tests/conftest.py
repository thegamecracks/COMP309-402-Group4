"""Fixtures shared by the predictor's tests."""

import logging
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager

import pandas as pd
import pytest
from comp309.predictor.data import load_raw
from comp309.predictor.stages.clean import CleanStats, clean


class _Recorder(logging.Handler):
    """Keep every record it is given, at any level, for a test to read."""

    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(logging.DEBUG)
        self.records = records

    def emit(self, record: logging.LogRecord) -> None:
        """Append the record to the list the caller passed in."""
        self.records.append(record)


@contextmanager
def _recording(logger: logging.Logger) -> Generator[list[logging.LogRecord]]:
    """Collect the records ``logger`` emits while the caller's block runs.

    ``caplog`` is function-scoped, so a module-scoped fixture that runs a stage
    once for several tests cannot use it. This attaches its own handler and
    lowers the logger's level instead, then leaves both as they were.
    """
    records: list[logging.LogRecord] = []
    handler = _Recorder(records)
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        logger.setLevel(previous)
        logger.removeHandler(handler)


@pytest.fixture(scope="session")
def recording() -> Callable[[logging.Logger], AbstractContextManager[list[logging.LogRecord]]]:
    """Return a context manager that collects one logger's records, at any level."""
    return _recording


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
