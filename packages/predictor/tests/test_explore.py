"""The exploration stage's compute seam and written artifacts."""

import json
import logging
import re
import subprocess
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import pytest
from comp309.predictor.stages import STAGES, explore as explore_module
from comp309.predictor.stages.explore import (
    CramersVStats,
    ExplorationStats,
    KeptStats,
    PearsonStats,
    RawStats,
    column_missing,
    cramers_v,
    explore,
    kept_frame,
    missingness,
    numeric_corr,
    rate_table,
    render_field_table_md,
    v_matrix,
)
from comp309.predictor.transformers import MONTHS
from pydantic import ValidationError

FIGURE_FILES = (
    "field_table.md",
    "field_table.png",
    "missingness.png",
    "numeric_corr.png",
    "cramers_v.png",
    "vru_by_hour.png",
    "vru_by_month.png",
    "collisions_by_year.png",
    "vru_by_neighbourhood.png",
    "exploration_stats.json",
)


def _raw() -> pd.DataFrame:
    """Eleven rows covering every exclusion branch of ADR 0001's rule."""
    rows = [
        # kept, VRU-positive via BICYCLE
        _row(
            1,
            "A (1)",
            "D11",
            "January",
            "Monday",
            2024,
            8,
            "YES",
            "NO",
            "NO",
            "NO",
            "NO",
            fatalities=1,
        ),
        # kept, VRU-positive via PEDESTRIAN
        _row(2, "B (2)", "D55", "June", "Friday", 2025, 21, "NO", "YES", "NO", "NO", "NO"),
        # kept, negative
        _row(3, "A (1)", "D11", "January", "Monday", 2024, 8, "NO", "NO", "NO", "NO", "YES"),
        _row(4, "B (2)", "D55", "June", "Friday", 2025, 21, "NO", "NO", "NO", "NO", "YES"),
        _row(9, "A (1)", "D11", "February", "Sunday", 2024, 3, "NO", "NO", "YES", "NO", "NO"),
        # kept, VRU-positive via both
        _row(10, "B (2)", "D55", "June", "Friday", 2025, 21, "YES", "YES", "NO", "NO", "NO"),
        _row(11, "B (2)", "D55", "February", "Sunday", 2024, 3, "NO", "NO", "NO", "NO", "NO"),
        # N/R participant flag: excluded
        _row(5, "A (1)", "D11", "January", "Monday", 2024, 8, "N/R", "NO", "NO", "NO", "NO"),
        # null participant flag: excluded
        _row(6, "B (2)", "D55", "June", "Friday", 2025, 21, "NO", None, "NO", "NO", "NO"),
        # NSA neighbourhood without coordinates: excluded
        _row(7, "NSA", "NSA", "January", "Monday", 2024, 8, "NO", "NO", "NO", "NO", "NO"),
        # NSA neighbourhood, still carries a division: excluded
        _row(8, "NSA", "D11", "June", "Friday", 2025, 21, "YES", "NO", "NO", "NO", "NO"),
    ]
    return pd.DataFrame(rows)


def _row(
    objectid: int,
    hood: str,
    division: str,
    month: str,
    dow: str,
    year: int,
    hour: int,
    bicycle: str | None,
    pedestrian: str | None,
    motorcycle: str | None,
    passenger: str | None,
    injury: str,
    fatalities: int = 0,
) -> dict[str, object]:
    located = hood != "NSA"
    return {
        "OBJECTID": objectid,
        "EVENT_UNIQUE_ID": f"GO-{objectid}",
        "OCC_DATE": f"1/{objectid}/2024 12:00:00 AM",
        "OCC_MONTH": month,
        "OCC_DOW": dow,
        "OCC_YEAR": year,
        "OCC_HOUR": hour,
        "DIVISION": division,
        "FATALITIES": fatalities,
        "INJURY_COLLISIONS": injury,
        "FTR_COLLISIONS": "NO",
        "PD_COLLISIONS": "NO",
        "HOOD_158": "NSA" if hood == "NSA" else hood.split(" (", 1)[0].zfill(3),
        "NEIGHBOURHOOD_158": hood,
        "LONG_WGS84": -79.4 if located else 0.0,
        "LAT_WGS84": 43.7 if located else 0.0,
        "AUTOMOBILE": "NO",
        "MOTORCYCLE": motorcycle,
        "PASSENGER": passenger,
        "BICYCLE": bicycle,
        "PEDESTRIAN": pedestrian,
        "x": -8840000.0 if located else 0.0,
        "y": 5410000.0 if located else 0.0,
    }


@dataclass(frozen=True)
class Exploration:
    """One module-wide ``explore()`` run, its artifacts, and the records it logged."""

    payload: ExplorationStats
    out_dir: Path
    records: tuple[logging.LogRecord, ...]


@pytest.fixture(scope="module")
def exploration(
    tmp_path_factory: pytest.TempPathFactory,
    recording: Callable[[logging.Logger], AbstractContextManager[list[logging.LogRecord]]],
) -> Exploration:
    """Run ``explore()`` once for the tests that each assert a different facet of it."""
    out_dir = tmp_path_factory.mktemp("exploration")
    with recording(explore_module.log) as records:
        payload = explore(_raw(), out_dir, hood_min_rows=1)
    return Exploration(payload, out_dir, tuple(records))


def test_stage_import_leaves_the_matplotlib_backend_alone() -> None:
    """The stage must not force a backend on anything that imports it.

    It used to call ``mpl.use("Agg")`` at import time, which silently killed the
    inline backend in any notebook that imported these helpers. This has to be a
    subprocess: pytest imports this module, and the stage with it, during
    collection, so an in-process check would always see the module imported
    already. The probe sets a backend and then imports the stage, so a forced
    backend shows up as the wrong name rather than as a missing import.
    """
    probe = (
        "import matplotlib as mpl; mpl.use('pdf'); "
        "import comp309.predictor.stages.explore; "
        "print(mpl.get_backend().lower())"
    )

    result = subprocess.run(  # noqa: S603 - fixed interpreter and a literal probe
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "pdf", f"importing the stage set {result.stdout.strip()}"


def test_explore_is_the_first_registered_stage() -> None:
    """Guard the registry order: the pipeline and docs name exploration as the first stage."""
    assert STAGES[0].name == "explore"


def test_kept_frame_applies_the_exclusion_rule_and_derives_the_label() -> None:
    """Drop every exclusion branch and derive the VRU label from the participant flags."""
    kept = kept_frame(_raw())

    assert len(kept) == 7
    assert kept["VRU"].tolist() == [1, 1, 0, 0, 0, 1, 0]
    assert (kept["BICYCLE"] == "N/R").sum() == 0
    assert (kept["NEIGHBOURHOOD_158"] == "NSA").sum() == 0


def test_missingness_counts_sentinels_and_their_overlap() -> None:
    """Count nulls, N/R, NSA, and zero coordinates, including where the sentinels overlap."""
    miss = missingness(_raw())

    assert miss.null_cells == 1
    assert miss.null_rows == 1
    assert miss.nr_rows == 1
    assert miss.nsa_rows == 2
    assert miss.nsa_share == pytest.approx(2 / 11)
    assert miss.coord_zero_rows == 2
    assert miss.nsa_rows_with_real_coords == 0
    assert miss.nsa_rows_with_division == 1
    assert miss.nr_injury_share == pytest.approx(0.0)
    assert miss.overall_injury_share == pytest.approx(2 / 11)


def test_column_missing_assigns_sentinels_to_their_columns() -> None:
    """Attribute each sentinel to its own column, so one column cannot inflate another's count."""
    per_column = column_missing(_raw()).set_index("column")

    assert per_column.loc["BICYCLE", "not_reported"] == 1
    assert per_column.loc["PEDESTRIAN", "not_reported"] == 0
    assert per_column.loc["PEDESTRIAN", "nulls"] == 1
    assert per_column.loc["HOOD_158", "placeholder"] == 2
    assert per_column.loc["LONG_WGS84", "placeholder"] == 2
    assert per_column.loc["x", "placeholder"] == 2
    assert per_column.loc["y", "placeholder"] == 2
    assert per_column.loc["OCC_HOUR", "nulls"] == 0


def test_rate_table_orders_categories_and_drops_absent_ones() -> None:
    """Follow the calendar order passed in, and leave out categories the frame never holds."""
    table = rate_table(kept_frame(_raw()), "OCC_MONTH", order=MONTHS)

    assert table.index.tolist() == ["January", "February", "June"]
    assert table.loc["January", "size"] == 2
    assert table.loc["June", "mean"] == pytest.approx(2 / 3)


def test_cramers_v_bounds() -> None:
    """Pin both bounds, since the heatmap's colour scale reads the raw value."""
    tied = pd.Series(["a", "a", "b", "b", "a", "b", "a", "b"])
    mirrored = pd.Series(["p", "p", "q", "q", "p", "q", "p", "q"])
    independent_x = pd.Series(["a"] * 50 + ["b"] * 50)
    independent_y = pd.Series(["p", "q"] * 50)

    assert cramers_v(tied, mirrored) == pytest.approx(1.0)
    assert cramers_v(independent_x, independent_y) == pytest.approx(0.0)


def test_v_matrix_is_symmetric_with_a_unit_diagonal() -> None:
    """Keep the matrix square and symmetric, so the heatmap shows each pair exactly once."""
    vmat = v_matrix(kept_frame(_raw()))

    assert vmat.shape == (6, 6)
    assert vmat.index.tolist() == vmat.columns.tolist()
    assert (vmat.to_numpy().diagonal() == 1.0).all()
    assert (vmat.to_numpy() == vmat.to_numpy().T).all()


def test_explore_writes_every_figure_and_a_serializable_stats_file(
    exploration: Exploration,
) -> None:
    """Write every declared figure and round-trip the stats file through the same model."""
    payload = exploration.payload

    written = sorted(path.name for path in exploration.out_dir.iterdir())
    assert written == sorted(FIGURE_FILES)
    assert len(payload.figures) == 9
    assert payload.kept.rows == 7
    assert payload.kept.vru_positive == 3
    assert payload.kept.vru_rate == pytest.approx(3 / 7, abs=1e-6)
    assert payload.raw.rows == 11

    text = (exploration.out_dir / "exploration_stats.json").read_text()
    assert ExplorationStats.model_validate_json(text) == payload
    stats = json.loads(text)
    assert stats["kept"]["vru_rate"] == payload.kept.vru_rate
    assert stats["vru_rate_by_hour"]["8"] == pytest.approx(0.5)
    assert stats["vru_rate_by_hour"]["21"] == pytest.approx(2 / 3)
    assert stats["figures"] == payload.figures


def test_explore_reports_each_phase_and_artifact(exploration: Exploration) -> None:
    """Name every artifact as it lands, so the stage's slowest work visibly progresses."""
    assert [record.getMessage() for record in exploration.records] == [
        "explore: 11 rows x 23 columns",
        "explore: kept 7 of 11 rows (42.86% VRU)",
        "explore: hood table keeps 2 of 2 neighbourhoods (1+ collisions)",
        "explore: strongest Cramér's V is hour x day of week at 1.000",
        "explore: 1 null cells, 1 N/R rows, 2 NSA rows",
        *(f"explore: wrote {exploration.out_dir / name}" for name in FIGURE_FILES),
    ]


def test_explore_holds_its_detail_back_at_info(exploration: Exploration) -> None:
    """Keep the intermediate counts out of the info stream a person watches."""
    assert [
        record.getMessage() for record in exploration.records if record.levelno >= logging.INFO
    ] == [
        "explore: kept 7 of 11 rows (42.86% VRU)",
        *(f"explore: wrote {exploration.out_dir / name}" for name in FIGURE_FILES),
    ]


def test_run_announces_the_read_and_closes_with_the_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Leave no silent gap around the stage's longest step, and report what it cost."""
    reads: list[int] = []

    def fake_load_raw() -> pd.DataFrame:
        reads.append(1)
        return _raw()

    backend = mpl.get_backend()
    monkeypatch.setattr(explore_module, "load_raw", fake_load_raw)
    monkeypatch.setattr(explore_module, "FIGURES_DIR", tmp_path)
    try:
        with caplog.at_level(logging.INFO, logger="comp309.predictor.stages.explore"):
            explore_module.run()
    finally:
        mpl.use(backend)

    assert reads == [1]
    assert caplog.messages[0] == "explore: reading the raw snapshot"
    assert re.fullmatch(
        rf"explore: 11 raw rows, 7 kept \(42\.86% VRU\), 9 files under "
        rf"{re.escape(str(tmp_path))}/ in \d+\.\ds",
        caplog.messages[-1],
    )


def test_stats_models_reject_impossible_numbers() -> None:
    """Reject counts, shares, and matrices that cannot describe the data, not render them."""
    with pytest.raises(ValidationError, match="vru_positive exceeds rows"):
        KeptStats(rows=7, vru_positive=8, vru_rate=0.5, bicycle_positive=1, bicycle_rate=0.1)
    with pytest.raises(ValidationError):
        PearsonStats(occ_hour=1.5, occ_year=0.0, latitude=0.0, longitude=0.0, fatalities=0.0)
    with pytest.raises(ValidationError, match="not symmetric"):
        CramersVStats(labels=["a", "b"], matrix=[[1.0, 0.5], [0.4, 1.0]])
    with pytest.raises(ValidationError):
        CramersVStats(labels=["a", "b"], matrix=[[1.0, 0.5]])
    with pytest.raises(ValidationError):
        RawStats.model_validate({"rows": 1, "columns": 2, "unknown": 3})


def test_field_table_md_names_every_schema_column(tmp_path: Path) -> None:
    """Name every schema column and calendar order, so the generated table stays complete."""
    path = render_field_table_md(_raw(), missingness(_raw()), tmp_path)

    text = path.read_text()
    for column in (
        "OBJECTID",
        "EVENT_UNIQUE_ID",
        "BICYCLE",
        "NEIGHBOURHOOD_158",
        "x",
    ):
        assert f"`{column}`" in text
    assert "January / February / June" in text
    assert "Monday / Friday / Sunday" in text


def test_docs_name_only_figures_the_stage_writes() -> None:
    """Done-when 3: every figure the doc names must be a file the stage emits."""
    root = Path.cwd()
    for doc in (
        root / "docs" / "data" / "exploration.md",
        root / "docs" / "report" / "section-3-data-exploration.md",
    ):
        named = set(re.findall(r"figures/[A-Za-z0-9_.]+", doc.read_text()))
        written = {f"figures/{name}" for name in FIGURE_FILES}
        assert named <= written, f"{doc.name} names unknown figures: {named - written}"


def test_numeric_corr_is_pandas_pearson_with_a_unit_diagonal() -> None:
    """The course's correlation call, over the numeric block, with the label last."""
    frame = pd.DataFrame(
        {
            "OCC_HOUR": [1, 2, 3, 4, 5],
            "OCC_YEAR": [2019, 2020, 2021, 2022, 2023],
            "LAT_WGS84": [1, 2, 3, 4, 5],
            "LONG_WGS84": [5, 4, 3, 2, 1],
            "FATALITIES": [0, 0, 1, 0, 1],
            "VRU": [0, 1, 1, 0, 1],
        },
    )

    corr = numeric_corr(frame)

    assert list(corr.index) == ["hour", "year", "latitude", "longitude", "fatalities", "VRU label"]
    assert (corr.to_numpy().diagonal() == 1.0).all()
    assert (corr.to_numpy() == corr.to_numpy().T).all()
    assert corr.loc["hour", "latitude"] == pytest.approx(1.0)
    assert corr.loc["hour", "longitude"] == pytest.approx(-1.0)
    assert corr.loc["VRU label", "VRU label"] == 1.0


def test_numeric_corr_drops_a_column_with_no_variance() -> None:
    """`corr()` answers a constant column with NaN, which no heatmap or JSON file can carry."""
    frame = pd.DataFrame(
        {
            "OCC_HOUR": [1, 2, 3, 4],
            "OCC_YEAR": [2020, 2020, 2020, 2020],
            "LAT_WGS84": [1, 2, 3, 4],
            "LONG_WGS84": [4, 3, 2, 1],
            "FATALITIES": [0, 1, 0, 1],
            "VRU": [0, 1, 1, 0],
        },
    )

    corr = numeric_corr(frame)

    assert "year" not in corr.index
    assert corr.notna().to_numpy().all()
