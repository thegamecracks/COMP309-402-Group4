"""The test-row sample: how it is drawn, and the schema the API reads it through."""

from pathlib import Path

import pandas as pd
import pytest
from comp309.predictor.evaluation import LabelSummary, LockedTest
from comp309.predictor.rows import SampleRow, TestRows, read_test_rows, sample_rows
from pydantic import ValidationError

SHA256 = "a" * 64


def _frame() -> pd.DataFrame:
    """Six rows whose values and labels are written out here, so a draw can be read by eye.

    VRU is positive at positions 0, 2, and 5, and BICYCLE at 2 and 5, so a stratified draw
    of four rows must take two of the three positives and two of the three negatives.
    """
    return pd.DataFrame(
        {
            "OCC_HOUR": [3, 8, 17, 22, 0, 11],
            "OCC_DOW": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
            "OCC_MONTH": ["January", "February", "March", "April", "May", "June"],
            "LAT_WGS84": [43.60, 43.61, 43.62, 43.63, 43.64, 43.65],
            "LONG_WGS84": [-79.50, -79.51, -79.52, -79.53, -79.54, -79.55],
            "VRU": [1, 0, 1, 0, 0, 1],
            "BICYCLE": [0, 0, 1, 0, 0, 1],
        },
    )


def _test_summary(rows: int = 6) -> LockedTest:
    """Return the split summary the sample must sit inside."""
    return LockedTest(
        rows=rows,
        sha256=SHA256,
        labels={
            "VRU": LabelSummary(positives=3, rate=0.5),
            "BICYCLE": LabelSummary(positives=2, rate=2 / 6),
        },
    )


def _sample(rows: tuple[SampleRow, ...], *, sampled: int | None = None) -> TestRows:
    """Wrap rows in the document the stage writes."""
    return TestRows(
        test=_test_summary(),
        seed=42,
        sampled=len(rows) if sampled is None else sampled,
        rows=rows,
    )


def test_half_the_sample_is_positive() -> None:
    """VRU is 4.6% positive on the split, so an even share is the artifact's own choice."""
    rows = sample_rows(_frame(), count=4, seed=42)

    assert len(rows) == 4
    assert sum(1 for row in rows if row.VRU) == 2
    assert sum(1 for row in rows if not row.VRU) == 2


def test_sample_is_ordered_by_index() -> None:
    """A rerun that redraws the same rows must write the same file, so the order is fixed."""
    rows = sample_rows(_frame(), count=4, seed=42)

    assert [row.index for row in rows] == sorted(row.index for row in rows)


def test_sample_is_reproducible_for_a_seed() -> None:
    """C5: the file is an artifact, so two draws with the same seed are the same rows."""
    assert sample_rows(_frame(), count=4, seed=42) == sample_rows(_frame(), count=4, seed=42)


def test_every_row_carries_its_frame_values() -> None:
    """The row is the request's own five fields, so a copied row must predict its row."""
    frame = _frame()
    rows = sample_rows(frame, count=6, seed=42)

    assert [row.index for row in rows] == [0, 1, 2, 3, 4, 5]
    for row in rows:
        record = frame.iloc[row.index]
        assert (
            record["OCC_HOUR"],
            record["OCC_DOW"],
            record["OCC_MONTH"],
        ) == (row.OCC_HOUR, row.OCC_DOW, row.OCC_MONTH)
        assert (record["LAT_WGS84"], record["LONG_WGS84"]) == (row.LAT_WGS84, row.LONG_WGS84)
        assert (bool(record["VRU"]), bool(record["BICYCLE"])) == (row.VRU, row.BICYCLE)


def test_sample_stops_at_the_rows_it_has() -> None:
    """A count larger than the partition returns the partition rather than failing."""
    rows = sample_rows(_frame(), count=10, seed=42)

    assert len(rows) == 6


def test_sample_refuses_a_count_that_is_not_positive() -> None:
    """A draw of nothing is a caller error, not an empty artifact."""
    with pytest.raises(ValueError, match="count must be positive"):
        sample_rows(_frame(), count=0)


def test_sample_refuses_a_frame_without_the_inputs() -> None:
    """The sampler names what it needs rather than failing on a column later."""
    with pytest.raises(ValueError, match="missing"):
        sample_rows(_frame().drop(columns=["OCC_HOUR"]), count=4)


def test_sampled_must_match_the_rows() -> None:
    """The header's count is what a reader trusts before scrolling."""
    rows = sample_rows(_frame(), count=4, seed=42)

    with pytest.raises(ValidationError, match="sampled is 5"):
        _sample(rows, sampled=5)


def test_rows_must_be_ordered_and_unique() -> None:
    """Two readers of the same file must see the same table in the same order."""
    rows = sample_rows(_frame(), count=4, seed=42)

    with pytest.raises(ValidationError, match="not ordered by index"):
        _sample(tuple(reversed(rows)))
    with pytest.raises(ValidationError, match="repeat an index"):
        _sample((rows[0], rows[0]))


def test_rows_must_come_from_the_split() -> None:
    """An index the partition does not have is a sample of some other file."""
    rows = (
        SampleRow(
            index=6,
            OCC_HOUR=1,
            OCC_DOW="Monday",
            OCC_MONTH="January",
            LAT_WGS84=43.6,
            LONG_WGS84=-79.5,
            VRU=True,
            BICYCLE=False,
        ),
    )

    with pytest.raises(ValidationError, match="outside the 6 test rows"):
        _sample(rows)


def test_file_round_trips(tmp_path: Path) -> None:
    """The stage writes the document, and the API reads it back through the same schema."""
    artifact = _sample(sample_rows(_frame(), count=4, seed=42))
    path = tmp_path / "test-rows.json"
    path.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")

    assert read_test_rows(path) == artifact
