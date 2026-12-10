"""Stage 3's feature selection and its written artifact."""

import gzip
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.stages import STAGES
from comp309.predictor.stages.clean import (
    CLEAN_FILE,
    COLUMN_ORDER,
    NATURAL_KEY,
    write as write_clean,
)
from comp309.predictor.stages.features import (
    FEATURES_FILE,
    features,
    run,
    write,
)

DOCUMENTED_FEATURES = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
"""`dataset.md` §3.7 and ADR 0003, written out rather than imported.

Naming the five here rather than asserting against `FEATURE_COLUMNS` is the
point: an edited constant would edit the expectation with it.
"""

STAGE_4_COLUMNS = (NATURAL_KEY, LABEL, SECONDARY_LABEL)
"""The row key and both labels: stage 4 joins on one and stratifies by the other."""

SNAPSHOT_ROWS = 699_821
"""`cleaning.md`'s kept-row count, which the matrix must reproduce row for row."""


def _row(**overrides: str) -> dict[str, str]:
    """Return one cleaned row, in the text form stage 3 reads out of `clean.csv.gz`."""
    row: dict[str, str] = {
        NATURAL_KEY: "GO-1",
        "OCC_DATE": "2024-01-01",
        "OCC_YEAR": "2024",
        "OCC_MONTH": "January",
        "OCC_DOW": "Monday",
        "OCC_HOUR": "8",
        "DIVISION": "D11",
        "NEIGHBOURHOOD_158": "A (1)",
        "LAT_WGS84": "43.70000",
        "LONG_WGS84": "-79.40000",
        LABEL: "0",
        SECONDARY_LABEL: "0",
    }
    row.update(overrides)
    return row


def _cleaned(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Return a cleaned frame with stage 2's columns, in stage 2's order."""
    return pd.DataFrame(rows).loc[:, list(COLUMN_ORDER)]


def test_the_matrix_carries_the_documented_features_and_stage_4_s_columns() -> None:
    """The issue's "no extras", with the row key and labels stage 4 needs beside them."""
    matrix = features(_cleaned([_row()]))

    assert tuple(matrix.columns) == (*DOCUMENTED_FEATURES, *STAGE_4_COLUMNS)


def test_the_matrix_keeps_the_cleaned_rows_and_their_text() -> None:
    """Rows stay in cleaned order, and values are not reformatted by a round trip."""
    matrix = features(
        _cleaned(
            [
                _row(OCC_HOUR="8", LAT_WGS84="43.70000"),
                _row(**{NATURAL_KEY: "GO-2"}, OCC_HOUR="17", LAT_WGS84="43.8", LONG_WGS84="-79.1"),
            ],
        ),
    )

    assert matrix[NATURAL_KEY].to_list() == ["GO-1", "GO-2"]
    assert matrix["OCC_HOUR"].to_list() == ["8", "17"]
    assert matrix["LAT_WGS84"].to_list() == ["43.70000", "43.8"]


def test_a_rerun_writes_the_same_bytes(tmp_path: Path) -> None:
    """C5: an artifact that changes between runs cannot be cited."""
    matrix = features(_cleaned([_row()]))

    first = write(matrix, tmp_path / "first")
    second = write(matrix, tmp_path / "second")

    assert first.name == second.name == FEATURES_FILE
    assert first.read_bytes() == second.read_bytes()


def test_the_artifact_round_trips(tmp_path: Path) -> None:
    """The file is an artifact the next stage reads, not an in-memory frame."""
    matrix = features(_cleaned([_row(), _row(**{NATURAL_KEY: "GO-2"}, OCC_HOUR="17")]))
    out_dir = tmp_path / "processed"

    written = write(matrix, out_dir)

    with gzip.open(written) as handle:
        reloaded = pd.read_csv(handle, dtype=str, keep_default_na=False)
    assert tuple(reloaded.columns) == (*DOCUMENTED_FEATURES, *STAGE_4_COLUMNS)
    assert reloaded.to_dict("records") == matrix.to_dict("records")


def test_write_reports_the_artifact(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Announce the file as it lands, since the gzip write is the stage's slow part."""
    matrix = features(_cleaned([_row()]))

    with caplog.at_level(logging.INFO, logger="comp309.predictor.stages.features"):
        written = write(matrix, tmp_path / "processed")

    assert caplog.messages == [f"features: wrote {written}"]


def test_run_reports_the_read_the_columns_and_the_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Trace the stage from its input to its output, naming what it carried across."""
    with gzip.open(tmp_path / CLEAN_FILE, "wt", newline="") as handle:
        _cleaned([_row(), _row(**{NATURAL_KEY: "GO-2"}, OCC_HOUR="17")]).to_csv(
            handle,
            index=False,
        )
    monkeypatch.setattr("comp309.predictor.stages.features.PROCESSED_DIR", tmp_path)

    with caplog.at_level(logging.DEBUG, logger="comp309.predictor.stages.features"):
        run()

    assert caplog.messages[:3] == [
        f"features: reading {tmp_path / CLEAN_FILE}",
        "features: 5 model inputs, 3 split columns, 2 rows",
        f"features: wrote {tmp_path / FEATURES_FILE}",
    ]
    assert re.fullmatch(
        rf"features: 2 rows, 5 model inputs; {re.escape(str(tmp_path / FEATURES_FILE))} "
        rf"in \d+\.\ds",
        caplog.messages[3],
    )


def test_a_missing_cleaned_file_names_the_stage_to_run_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail with the stage that produces the input, not with a bare path error."""
    monkeypatch.setattr("comp309.predictor.stages.features.PROCESSED_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="comp309-predictor clean"):
        run()


def test_features_is_registered_between_clean_and_split() -> None:
    """Stage 3 reads stage 2's artifact and feeds stage 4's, so the chain runs it second."""
    names = [stage.name for stage in STAGES]

    assert names.index("clean") < names.index("features") < names.index("split")


@pytest.mark.slow
def test_the_artifact_is_built_from_the_committed_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleaned_snapshot: tuple[pd.DataFrame, Any],
) -> None:
    """The wiring from `clean.csv.gz` to the artifact, over the real rows."""
    frame, stats = cleaned_snapshot
    write_clean(frame, stats, tmp_path)
    monkeypatch.setattr("comp309.predictor.stages.features.PROCESSED_DIR", tmp_path)

    run()

    matrix = pd.read_csv(tmp_path / FEATURES_FILE, dtype=str, keep_default_na=False)
    assert tuple(matrix.columns) == (*DOCUMENTED_FEATURES, *STAGE_4_COLUMNS)
    assert len(matrix) == len(frame) == SNAPSHOT_ROWS
    # The matrix is the cleaned file's columns, value for value: the stage selects
    # and reorders columns, it does not reformat what stage 2 wrote.
    cleaned_text = pd.read_csv(tmp_path / CLEAN_FILE, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(
        matrix,
        cleaned_text.loc[:, [*DOCUMENTED_FEATURES, *STAGE_4_COLUMNS]],
    )
