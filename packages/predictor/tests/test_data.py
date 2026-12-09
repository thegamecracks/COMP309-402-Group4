"""The snapshot loader's root-relative contract."""

from pathlib import Path

import pandas as pd
import pytest
from comp309.predictor.data import load_raw, raw_dir

DOCUMENTED_DTYPES: dict[str, str] = {
    "OBJECTID": "int64",
    "EVENT_UNIQUE_ID": "str",
    "OCC_DATE": "str",
    "OCC_MONTH": "str",
    "OCC_DOW": "str",
    "OCC_YEAR": "int64",
    "OCC_HOUR": "int64",
    "DIVISION": "str",
    "FATALITIES": "int64",
    "INJURY_COLLISIONS": "str",
    "FTR_COLLISIONS": "str",
    "PD_COLLISIONS": "str",
    "HOOD_158": "str",
    "NEIGHBOURHOOD_158": "str",
    "LONG_WGS84": "float64",
    "LAT_WGS84": "float64",
    "AUTOMOBILE": "str",
    "MOTORCYCLE": "str",
    "PASSENGER": "str",
    "BICYCLE": "str",
    "PEDESTRIAN": "str",
    "x": "float64",
    "y": "float64",
}
"""`docs/data/dataset.md` §3.1: "`dtype` is what pandas 3 reads without hints"."""


def test_load_raw_reads_the_snapshot_with_the_documented_dtypes(
    raw_snapshot: pd.DataFrame,
) -> None:
    """Pin §3.1's dtypes, which every stage reads the frame without hints assuming.

    pandas infers by chunk by default, and the loader no longer forces the
    whole-file read that ``low_memory=False`` bought. This is the assertion that
    the cheaper read still lands on the dtypes the schema documents.
    """
    assert raw_snapshot.dtypes.astype(str).to_dict() == DOCUMENTED_DTYPES


def test_raw_dir_requires_the_repository_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail outside the repository root, where relative data paths would resolve elsewhere."""
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="repository root"):
        raw_dir()


def test_load_raw_rejects_a_raw_dir_without_the_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Name the missing snapshot instead of returning an empty or wrong frame."""
    (tmp_path / "data" / "raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="no snapshot"):
        load_raw()
