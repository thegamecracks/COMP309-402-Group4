"""Stage 1 — explore: descriptive statistics and figures from the raw snapshot.

Reads only ``data/raw/`` and writes only ``figures/`` (C5): every number
``docs/data/exploration.md`` cites is computed here and recorded in
``figures/exploration_stats.json``, so the doc never carries a hand-typed
figure. Location figures stay at neighbourhood level (C1), and the frame the
rates are computed on applies ADR 0001's exclusion rule read-only — writing the
cleaned file is stage 2's job, not this one.
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Annotated, Final, Self

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from comp309.predictor.artifacts import FIGURES_DIR, Artifact, Count, Rate
from comp309.predictor.data import load_raw
from comp309.predictor.figures import apply_style, save as save_figure
from comp309.predictor.label import PARTICIPANTS, SECONDARY_LABEL, kept_frame
from comp309.predictor.transformers import MONTHS, WEEKDAYS
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from pydantic import Field, model_validator
from scipy.stats import chi2_contingency

__all__ = (
    "CramersVStats",
    "ExplorationStats",
    "ExplorationTables",
    "KeptStats",
    "MeanStats",
    "MissingnessStats",
    "NeighbourhoodRecord",
    "NeighbourhoodStats",
    "NumericCorrStats",
    "PearsonStats",
    "RawStats",
    "column_missing",
    "compute_tables",
    "cramers_v",
    "explore",
    "hood_table",
    "missingness",
    "numeric_corr",
    "pearson_r",
    "rate_table",
    "render_by_year",
    "render_cramers_v",
    "render_field_table_md",
    "render_field_table_png",
    "render_missingness",
    "render_neighbourhoods",
    "render_numeric_corr",
    "render_vru_by_hour",
    "render_vru_by_month",
    "run",
    "v_matrix",
)

log = logging.getLogger(__name__)

SCHEMA: Final = (
    "OBJECTID",
    "EVENT_UNIQUE_ID",
    "OCC_DATE",
    "OCC_MONTH",
    "OCC_DOW",
    "OCC_YEAR",
    "OCC_HOUR",
    "DIVISION",
    "FATALITIES",
    "INJURY_COLLISIONS",
    "FTR_COLLISIONS",
    "PD_COLLISIONS",
    "HOOD_158",
    "NEIGHBOURHOOD_158",
    "LONG_WGS84",
    "LAT_WGS84",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN",
    "x",
    "y",
)
"""The 23 columns in dataset.md §3.1 order."""

ROLES: Final[dict[str, str]] = {
    "OBJECTID": "identifier (snapshot-local)",
    "EVENT_UNIQUE_ID": "identifier (natural key)",
    "OCC_DATE": "time",
    "OCC_MONTH": "feature (time)",
    "OCC_DOW": "feature (time)",
    "OCC_YEAR": "time (year)",
    "OCC_HOUR": "feature (time)",
    "DIVISION": "location (not a feature)",
    "FATALITIES": "outcome (A3)",
    "INJURY_COLLISIONS": "outcome (A3)",
    "FTR_COLLISIONS": "outcome (A3)",
    "PD_COLLISIONS": "outcome (A3)",
    "HOOD_158": "location (not a feature)",
    "NEIGHBOURHOOD_158": "location (exploration only)",
    "LONG_WGS84": "feature (location)",
    "LAT_WGS84": "feature (location)",
    "AUTOMOBILE": "participant flag (A3)",
    "MOTORCYCLE": "participant flag (A3)",
    "PASSENGER": "participant flag (A3)",
    "BICYCLE": "label input",
    "PEDESTRIAN": "label input",
    "x": "duplicate projection of LONG_WGS84",
    "y": "duplicate projection of LAT_WGS84",
}
"""Why each column is or is not a feature, citing A3 where it applies."""

SENTINELS: Final[dict[str, object]] = {
    "DIVISION": "NSA",
    "HOOD_158": "NSA",
    "NEIGHBOURHOOD_158": "NSA",
    "LONG_WGS84": 0.0,
    "LAT_WGS84": 0.0,
    "x": 0.0,
    "y": 0.0,
}
"""Placeholder values that are not nulls (dataset.md §3.6)."""

V_LABELS: Final = (
    ("VRU label", "VRU"),
    ("hour", "OCC_HOUR"),
    ("day of week", "OCC_DOW"),
    ("month", "OCC_MONTH"),
    ("division", "DIVISION"),
    ("neighbourhood", "NEIGHBOURHOOD_158"),
)
"""The categorical block of the Cramér's V heatmap, strongest last."""

NUMERIC_LABELS: Final = (
    ("hour", "OCC_HOUR"),
    ("year", "OCC_YEAR"),
    ("latitude", "LAT_WGS84"),
    ("longitude", "LONG_WGS84"),
    ("fatalities", "FATALITIES"),
    ("VRU label", "VRU"),
)
"""The numeric block of the `corr()` heatmap; fatalities is kept to dismiss it under A3."""

HOOD_MIN_ROWS: Final = 1000
"""Neighbourhoods below this collision count are excluded from the ranking."""

NULL_COLOR: Final = "#7f8c8d"
NR_COLOR: Final = "#e9a23b"
SENTINEL_COLOR: Final = "#c94f4f"
RATE_COLOR: Final = "#1f6f8b"
COUNT_COLOR: Final = "#c3ccd3"


type Correlation = Annotated[float, Field(ge=-1, le=1)]


class RawStats(Artifact):
    """Shape of the raw snapshot."""

    rows: Count
    columns: Count


class KeptStats(Artifact):
    """The label's balance on the modelling frame."""

    rows: Count
    vru_positive: Count
    vru_rate: Rate
    bicycle_positive: Count
    bicycle_rate: Rate

    @model_validator(mode="after")
    def _positives_fit_the_rows(self) -> Self:
        for name in ("vru_positive", "bicycle_positive"):
            if getattr(self, name) > self.rows:
                raise ValueError(f"{name} exceeds rows: {getattr(self, name)} > {self.rows}")
        return self


class MeanStats(Artifact):
    """Means of the numeric features."""

    occ_hour: float = Field(ge=0, le=23)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class PearsonStats(Artifact):
    """Pearson correlation between each numeric column and the label."""

    occ_hour: float = Field(ge=-1, le=1)
    occ_year: float = Field(ge=-1, le=1)
    latitude: float = Field(ge=-1, le=1)
    longitude: float = Field(ge=-1, le=1)
    fatalities: float = Field(ge=-1, le=1)


class NumericCorrStats(Artifact):
    """The numeric correlation matrix, as `DataFrame.corr()` returns it."""

    labels: list[str]
    matrix: list[list[Correlation]]

    @model_validator(mode="after")
    def _matrix_matches_labels(self) -> Self:
        size = len(self.labels)
        if len(self.matrix) != size or any(len(row) != size for row in self.matrix):
            raise ValueError(f"matrix must be {size}x{size} to match {size} labels")
        for i in range(size):
            if abs(self.matrix[i][i] - 1.0) > 1e-6:
                raise ValueError(f"the diagonal must be 1.0, not {self.matrix[i][i]} at ({i}, {i})")
            for j in range(i + 1, size):
                if abs(self.matrix[i][j] - self.matrix[j][i]) > 1e-9:
                    raise ValueError(f"matrix is not symmetric at ({i}, {j})")
        return self


class CramersVStats(Artifact):
    """The Cramér's V matrix and the labels for its axes."""

    labels: list[str]
    matrix: list[list[Rate]]

    @model_validator(mode="after")
    def _matrix_matches_labels(self) -> Self:
        size = len(self.labels)
        if len(self.matrix) != size or any(len(row) != size for row in self.matrix):
            raise ValueError(f"matrix must be {size}x{size} to match {size} labels")
        for i in range(size):
            for j in range(i + 1, size):
                if abs(self.matrix[i][j] - self.matrix[j][i]) > 1e-9:
                    raise ValueError(f"matrix is not symmetric at ({i}, {j})")
        return self


class NeighbourhoodRecord(Artifact):
    """One ranked neighbourhood."""

    neighbourhood: str
    collisions: Count
    vru_share: Rate


class NeighbourhoodStats(Artifact):
    """The neighbourhood ranking counts and its extremes."""

    kept_count: Count
    ranked_count: Count
    top: list[NeighbourhoodRecord]
    bottom: list[NeighbourhoodRecord]

    @model_validator(mode="after")
    def _counts_cover_the_extremes(self) -> Self:
        if self.ranked_count > self.kept_count:
            raise ValueError(
                f"ranked_count {self.ranked_count} exceeds kept_count {self.kept_count}",
            )
        for name in ("top", "bottom"):
            if len(getattr(self, name)) > self.ranked_count:
                raise ValueError(f"{name} names more neighbourhoods than ranked_count")
        return self


class MissingnessStats(Artifact):
    """Counts behind the missing-data analysis."""

    null_cells: Count
    null_rows: Count
    nr_rows: Count
    nr_injury_share: Rate
    overall_injury_share: Rate
    nsa_rows: Count
    nsa_share: Rate
    coord_zero_rows: Count
    nsa_rows_with_real_coords: Count
    nsa_rows_with_division: Count


class ExplorationStats(Artifact):
    """Every number the exploration doc cites, as written to disk."""

    raw: RawStats
    kept: KeptStats
    means: MeanStats
    numeric_corr: NumericCorrStats
    pearson_r_vs_vru: PearsonStats
    cramers_v: CramersVStats
    vru_rate_by_hour: dict[str, Rate]
    collisions_by_hour: dict[str, Count]
    vru_rate_by_month: dict[str, Rate]
    collisions_by_month: dict[str, Count]
    vru_rate_by_dow: dict[str, Rate]
    collisions_by_dow: dict[str, Count]
    vru_rate_by_year: dict[str, Rate]
    collisions_by_year: dict[str, Count]
    neighbourhoods: NeighbourhoodStats
    missingness: MissingnessStats
    figures: list[str]


@dataclass(frozen=True, eq=False)
class ExplorationTables:
    """The frames one exploration run derives, and the two it reads them from.

    This value is the stage's interface: every renderer and the stats payload take
    it and read the field they need, so a new table is a field here and one line in
    ``explore()`` rather than a parameter on every call. The frames are read-only by
    convention, not copied.
    """

    raw: pd.DataFrame
    """The snapshot as read, before ADR 0001's exclusion rule."""
    kept: pd.DataFrame
    """The modelling frame: the exclusion rule applied, with the VRU label."""
    base_rate: float
    """The kept frame's VRU share, the dashed line every rate figure draws."""
    hood_min_rows: int
    """The collision count a neighbourhood needs to enter the ranking."""
    by_hour: pd.DataFrame
    """Collision count and VRU rate per hour."""
    by_month: pd.DataFrame
    """Collision count and VRU rate per month."""
    by_dow: pd.DataFrame
    """Collision count and VRU rate per day of week."""
    by_year: pd.DataFrame
    """Collision count and VRU rate per year."""
    by_neighbourhood: pd.DataFrame
    """VRU rate per neighbourhood, restricted to ``hood_min_rows`` collisions."""
    numeric_corr: pd.DataFrame
    """Pearson correlations over the numeric columns and the label."""
    cramers_v: pd.DataFrame
    """Pairwise Cramér's V over the label, time, and location categoricals."""
    fields: pd.DataFrame
    """Per-column null, N/R, and placeholder counts, in schema order."""
    missingness: MissingnessStats
    """The counts behind the missing-data analysis."""


def run(*, figures_dir: Path = FIGURES_DIR) -> None:
    """Stage entry point: read the snapshot and write ``figures_dir``."""
    # Only the CLI forces headless; doing it at import time would override the
    # backend of anything that imports these helpers, such as a notebook.
    mpl.use("Agg")
    started = perf_counter()
    # The read is the stage's longest single step, so it announces itself before it
    # starts rather than after: a silent terminal would look like a hung one.
    log.info("explore: reading the raw snapshot")
    payload = explore(load_raw(), figures_dir)
    kept = payload.kept
    log.info(
        "explore: %s raw rows, %s kept (%.2f%% VRU), %s files under %s/ in %.1fs",
        f"{payload.raw.rows:,}",
        f"{kept.rows:,}",
        kept.vru_rate * 100,
        len(payload.figures),
        figures_dir,
        perf_counter() - started,
    )


def compute_tables(
    raw: pd.DataFrame,
    *,
    hood_min_rows: int = HOOD_MIN_ROWS,
) -> ExplorationTables:
    """Compute every exploration frame from the snapshot, writing nothing."""
    log.debug("explore: %s rows x %s columns", f"{len(raw):,}", raw.shape[1])
    kept = kept_frame(raw)
    log.info(
        "explore: kept %s of %s rows (%.2f%% VRU)",
        f"{len(kept):,}",
        f"{len(raw):,}",
        kept["VRU"].mean() * 100,
    )
    hour_t = rate_table(kept, "OCC_HOUR", order=range(24))
    month_t = rate_table(kept, "OCC_MONTH", order=MONTHS)
    dow_t = rate_table(kept, "OCC_DOW", order=WEEKDAYS)
    year_t = rate_table(kept, "OCC_YEAR")
    hood_t = hood_table(kept, hood_min_rows)
    log.debug(
        "explore: hood table keeps %s of %s neighbourhoods (%s+ collisions)",
        len(hood_t),
        kept["NEIGHBOURHOOD_158"].nunique(),
        f"{hood_min_rows:,}",
    )
    vmat = v_matrix(kept)
    log.debug("explore: strongest Cramér's V is %s", _strongest_pair(vmat))
    corr = numeric_corr(kept)
    miss = missingness(raw)
    log.debug(
        "explore: %s null cells, %s N/R rows, %s NSA rows",
        f"{miss.null_cells:,}",
        f"{miss.nr_rows:,}",
        f"{miss.nsa_rows:,}",
    )
    return ExplorationTables(
        raw=raw,
        kept=kept,
        base_rate=float(kept["VRU"].mean()),
        hood_min_rows=hood_min_rows,
        by_hour=hour_t,
        by_month=month_t,
        by_dow=dow_t,
        by_year=year_t,
        by_neighbourhood=hood_t,
        numeric_corr=corr,
        cramers_v=vmat,
        fields=column_missing(raw),
        missingness=miss,
    )


def explore(
    raw: pd.DataFrame,
    out_dir: Path,
    *,
    hood_min_rows: int = HOOD_MIN_ROWS,
) -> ExplorationStats:
    """Compute every exploration statistic and write the figures under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    tables = compute_tables(raw, hood_min_rows=hood_min_rows)

    written = [
        render_field_table_md(tables, out_dir),
        render_field_table_png(tables, out_dir),
        render_missingness(tables, out_dir),
        render_numeric_corr(tables, out_dir),
        render_cramers_v(tables, out_dir),
        render_vru_by_hour(tables, out_dir),
        render_vru_by_month(tables, out_dir),
        render_by_year(tables, out_dir),
        render_neighbourhoods(tables, out_dir),
    ]

    payload = _stats_payload(tables, figures=[str(path) for path in written])
    stats_path = out_dir / "exploration_stats.json"
    stats_path.write_text(payload.model_dump_json(indent=2) + "\n")
    log.info("explore: wrote %s", stats_path)
    return payload


def _strongest_pair(vmat: pd.DataFrame) -> str:
    """Name the two categoricals Cramér's V ties most tightly, for the log line.

    The diagonal is 1.0 by construction and says nothing, so it is masked before the
    maximum is taken.
    """
    values = vmat.to_numpy().copy()
    np.fill_diagonal(values, np.nan)
    row, column = np.unravel_index(np.nanargmax(values), values.shape)
    return f"{vmat.index[row]} x {vmat.columns[column]} at {values[row, column]:.3f}"


def rate_table(
    frame: pd.DataFrame,
    column: str,
    order: Sequence[str | int] | None = None,
) -> pd.DataFrame:
    """Collision count and VRU rate per category, in a fixed order."""
    grouped = frame.groupby(column)["VRU"]
    table = pd.DataFrame({"size": grouped.size(), "mean": grouped.mean()})
    if order is not None:
        table = table.reindex(list(order))
    table = table.dropna(subset=["mean"])
    table["size"] = table["size"].astype(int)
    return table


def hood_table(kept: pd.DataFrame, min_rows: int) -> pd.DataFrame:
    """VRU rate per neighbourhood, restricted to ``min_rows`` collisions."""
    table = kept.groupby("NEIGHBOURHOOD_158")["VRU"].agg(["size", "mean"])
    table = table[table["size"] >= min_rows]
    return table.sort_values(["mean", "size"], ascending=[False, False])


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Cramér's V between two categorical series (0 = independent, 1 = tied)."""
    observed = pd.crosstab(x, y)
    chi2 = chi2_contingency(observed, correction=False)[0]
    n = observed.to_numpy().sum()
    rows, cols = observed.shape
    return float(np.sqrt((chi2 / n) / min(rows - 1, cols - 1)))


def v_matrix(kept: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Cramér's V over the label, time, and location categoricals."""
    columns = [column for _, column in V_LABELS]
    labels = [label for label, _ in V_LABELS]
    values = np.eye(len(columns))
    for i, col_i in enumerate(columns):
        for j in range(i + 1, len(columns)):
            values[i, j] = values[j, i] = cramers_v(kept[col_i], kept[columns[j]])
    return pd.DataFrame(values, index=labels, columns=labels)


def numeric_corr(kept: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation over the numeric columns and the label, via `DataFrame.corr()`.

    A constant column has no correlation to report and `corr()` gives it `NaN`, which is not
    valid JSON and not something a heatmap can show, so such a column is dropped instead.
    Every column in the committed snapshot varies, so the published matrix keeps all six.
    """
    frame = kept.loc[:, [column for _, column in NUMERIC_LABELS]]
    named = frame.rename(columns={column: label for label, column in NUMERIC_LABELS})
    # Drop before correlating: a constant column is NaN against every other one, so removing
    # it afterwards would take the whole matrix with it.
    varying = [label for label in named.columns if named[label].max() != named[label].min()]
    return named.loc[:, varying].corr().round(6)


def pearson_r(x: pd.Series, y: pd.Series) -> float:
    """Pearson correlation between two numeric series, through pandas' own method."""
    return float(x.corr(y))


def missingness(raw: pd.DataFrame) -> MissingnessStats:
    """Count the sentinels behind the missing-data analysis, on the raw snapshot."""
    participants = raw.loc[:, list(PARTICIPANTS)]
    nr = (participants == "N/R").any(axis=1)
    nsa = raw["NEIGHBOURHOOD_158"] == "NSA"
    coord_zero = (raw["LONG_WGS84"] == 0.0) & (raw["LAT_WGS84"] == 0.0)
    injury = raw["INJURY_COLLISIONS"] == "YES"
    return MissingnessStats(
        null_cells=int(raw.isna().to_numpy().sum()),
        null_rows=int(raw.isna().any(axis=1).sum()),
        nr_rows=int(nr.sum()),
        nr_injury_share=round(float(injury[nr].mean()), 6),
        overall_injury_share=round(float(injury.mean()), 6),
        nsa_rows=int(nsa.sum()),
        nsa_share=round(float(nsa.mean()), 6),
        coord_zero_rows=int(coord_zero.sum()),
        nsa_rows_with_real_coords=int((nsa & ~coord_zero).sum()),
        nsa_rows_with_division=int((nsa & (raw["DIVISION"] != "NSA")).sum()),
    )


def column_missing(raw: pd.DataFrame) -> pd.DataFrame:
    """Per-column null, N/R, and placeholder counts, in schema order."""
    rows = []
    for column in SCHEMA:
        series = raw[column]
        rows.append(
            {
                "column": column,
                "nulls": int(series.isna().sum()),
                "not_reported": int((series == "N/R").sum()),
                "placeholder": int(_placeholder_mask(column, series).sum()),
            },
        )
    return pd.DataFrame(rows)


def _placeholder_mask(column: str, series: pd.Series) -> pd.Series:
    """Rows carrying the column's placeholder value, not a real measurement.

    ``x``/``y`` hold ~1e-9 noise instead of an exact zero on unlocated rows
    (dataset.md §3.6), so they need a tolerance rather than an equality test.
    """
    if column in ("x", "y"):
        return series.abs() < 1e-4
    sentinel = SENTINELS.get(column)
    if sentinel is None:
        return pd.Series(data=False, index=series.index)
    return series == sentinel


def _comma_axis(axis: plt.Axes) -> None:
    """Format a count axis with thousands separators."""
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def _save(fig: Figure, path: Path) -> Path:
    save_figure(fig, path)
    # Rendering is most of this stage's wall clock, so each artifact is a heartbeat.
    log.info("explore: wrote %s", path)
    return path


def _value_summary(series: pd.Series, column: str) -> str:
    """Observed values, excluding the placeholder rows the table counts separately."""
    usable = series[~_placeholder_mask(column, series)].dropna()
    if pd.api.types.is_numeric_dtype(series):
        low, high = usable.min(), usable.max()
        if float(low).is_integer() and float(high).is_integer():
            fmt = ",.0f" if max(abs(low), abs(high)) >= 10_000 else ".0f"
            return f"{low:{fmt}} to {high:{fmt}}"
        if max(abs(low), abs(high)) >= 10_000:
            return f"{low:,.0f} to {high:,.0f}"
        return f"{low:.6g} to {high:.6g}"
    distinct = usable.unique()
    if len(distinct) <= 12:
        return " / ".join(str(value) for value in _calendar_order(distinct))
    return f"{len(distinct):,} distinct"


def _calendar_order(values: Iterable[object]) -> list[str]:
    """Months and weekdays in calendar order; anything else alphabetical."""
    as_set = set(values)
    for order in (MONTHS, WEEKDAYS):
        if as_set <= set(order):
            return [value for value in order if value in as_set]
    return sorted(str(value) for value in as_set)


def render_field_table_md(tables: ExplorationTables, out_dir: Path) -> Path:
    """Render the full 23-row field table as generated markdown."""
    per_column = tables.fields
    miss = tables.missingness
    lines = [
        "# Field table (generated)",
        "",
        (
            "Produced by `uv run comp309-predictor explore`; descriptions live in "
            "`docs/data/dataset.md` §3.1, which this table must not contradict."
        ),
        "",
        "| # | Column | Role | Values / range | Nulls | Placeholder |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for offset, (_, row) in enumerate(per_column.iterrows()):
        column = row["column"]
        values = _value_summary(tables.raw[column], column)
        lines.append(
            f"| {offset + 1} | `{column}` | {ROLES[column]} | {values} "
            f"| {int(row['nulls']):,} | {int(row['placeholder']):,} |",
        )
    lines.append("")
    lines.append(
        f"True nulls: {miss.null_cells:.0f} cells in {miss.null_rows:.0f} rows; "
        f"`N/R` rows: {miss.nr_rows:,.0f}; placeholder rows: {miss.nsa_rows:,.0f}.",
    )
    lines.append("")
    path = out_dir / "field_table.md"
    path.write_text("\n".join(lines))
    log.info("explore: wrote %s", path)
    return path


def render_field_table_png(tables: ExplorationTables, out_dir: Path) -> Path:
    """Render a slide-sized excerpt: features, label inputs, one location field."""
    raw = tables.raw
    kept = tables.kept
    miss = tables.missingness
    excerpt = (
        ("OCC_HOUR", "feature", _value_summary(raw["OCC_HOUR"], "OCC_HOUR"), "complete"),
        (
            "OCC_DOW",
            "feature",
            f"{raw['OCC_DOW'].nunique()} day names",
            "complete",
        ),
        (
            "OCC_MONTH",
            "feature",
            f"{raw['OCC_MONTH'].nunique()} month names",
            "complete",
        ),
        (
            "LAT_WGS84",
            "feature",
            f"{kept['LAT_WGS84'].min():.5f} to {kept['LAT_WGS84'].max():.5f} (kept)",
            f"0.0 on {miss.coord_zero_rows:,.0f} rows",
        ),
        (
            "LONG_WGS84",
            "feature",
            f"{kept['LONG_WGS84'].min():.5f} to {kept['LONG_WGS84'].max():.5f} (kept)",
            f"0.0 on {miss.coord_zero_rows:,.0f} rows",
        ),
        (
            "BICYCLE",
            "label input",
            _value_summary(raw["BICYCLE"], "BICYCLE"),
            f"{miss.nr_rows:,.0f} N/R rows",
        ),
        (
            "PEDESTRIAN",
            "label input",
            _value_summary(raw["PEDESTRIAN"], "PEDESTRIAN"),
            f"{miss.nr_rows:,.0f} N/R rows",
        ),
        (
            "NEIGHBOURHOOD_158",
            "exploration only",
            _value_summary(raw["NEIGHBOURHOOD_158"], "NEIGHBOURHOOD_158"),
            f"NSA on {miss.nsa_rows:,.0f} rows",
        ),
    )
    header = ("Column", "Role", "Values / range", "Unusable rows")
    cells = [list(row) for row in excerpt]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        colLabels=header,
        colWidths=[0.22, 0.17, 0.32, 0.29],
        cellLoc="left",
        loc="upper center",
    )
    table.auto_set_font_size(value=False)
    table.set_fontsize(9)
    table.scale(1, 2.0)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#eef1f4")
        cell.set_text_props(weight="bold")
    ax.set_title("Field table (excerpt) — the full 23-column table is in the report", pad=18)
    return _save(fig, out_dir / "field_table.png")


def render_missingness(tables: ExplorationTables, out_dir: Path) -> Path:
    """Per-column share of null, N/R, and placeholder rows, in schema order."""
    per_column = tables.fields
    miss = tables.missingness
    rows = len(tables.raw)
    columns = per_column["column"].to_list()
    shares = {
        "true nulls": per_column["nulls"] / rows,
        "N/R (not reported)": per_column["not_reported"] / rows,
        "NSA / 0.0 placeholder": per_column["placeholder"] / rows,
    }

    fig, ax = plt.subplots(figsize=(9, 7.5))
    left = np.zeros(len(columns))
    positions = np.arange(len(columns))
    for (label, values), color in zip(
        shares.items(),
        (NULL_COLOR, NR_COLOR, SENTINEL_COLOR),
        strict=True,
    ):
        ax.barh(positions, values.to_numpy(), left=left, color=color, label=label, height=0.7)
        left += values.to_numpy()
    ax.set_yticks(positions, labels=columns, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"share of {rows:,} rows")
    ax.set_xlim(0, 0.18)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    note = (
        f"True nulls: {miss.null_cells:.0f} cells in {miss.null_rows:.0f} rows "
        "(invisible at this scale). The unusable mass is sentinels: N/R and NSA/0.0."
    )
    fig.text(0.01, 0.005, note, fontsize=9, va="bottom", color="#444444")
    ax.set_title("Missing data is placeholder-shaped, not null-shaped")
    return _save(fig, out_dir / "missingness.png")


V_COLOR_SCALE: Final = 0.15
"""Heatmap color ceiling: above the label column's strongest V (0.104), so the
saturating cells are division x neighbourhood (0.915) and nothing else."""


def render_numeric_corr(tables: ExplorationTables, out_dir: Path) -> Path:
    """Heatmap of `DataFrame.corr()`, the course's correlation call, on the numeric columns."""
    corr = tables.numeric_corr
    fig, ax = plt.subplots(figsize=(7, 5.5))
    # Symmetric bounds put vlag's midpoint at zero; seaborn's center path still calls
    # the deprecated Colormap.set_bad, so leave center unset.
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Numeric correlations: no collinearity, and a weak label signal")
    return _save(fig, out_dir / "numeric_corr.png")


def render_cramers_v(tables: ExplorationTables, out_dir: Path) -> Path:
    """Render the Cramér's V heatmap over label, time, and location categoricals."""
    vmat = tables.cramers_v
    values = vmat.to_numpy().copy()
    np.fill_diagonal(values, np.nan)
    display = pd.DataFrame(values, index=vmat.index, columns=vmat.columns)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(
        display,
        mask=display.isna(),
        annot=True,
        fmt=".3f",
        cmap="crest",
        vmin=0.0,
        vmax=V_COLOR_SCALE,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Cramér's V (color saturates above 0.15; diagonal blank)"},
        ax=ax,
    )
    ax.set_title("Cramér's V: location leads, day of week trails")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    return _save(fig, out_dir / "cramers_v.png")


def render_vru_by_hour(tables: ExplorationTables, out_dir: Path) -> Path:
    """Collisions per hour above, VRU rate per hour below, against the base rate."""
    hour_t = tables.by_hour
    base = tables.base_rate
    data = hour_t.reset_index(names="hour")
    data["rate"] = data["mean"] * 100
    fig, (ax_count, ax_rate) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        height_ratios=[1, 2],
        gridspec_kw={"hspace": 0.25},
    )
    sns.barplot(data=data, x="hour", y="size", color=COUNT_COLOR, ax=ax_count)
    ax_count.set_ylim(0, hour_t["size"].max() * 1.06)
    _comma_axis(ax_count)
    ax_count.set_ylabel("collisions")
    sns.lineplot(data=data, x="hour", y="rate", marker="o", color=RATE_COLOR, ax=ax_rate)
    ax_rate.axhline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    ax_rate.set_xlabel("hour of occurrence")
    ax_rate.set_ylabel("VRU share (%)")
    ax_rate.legend(frameon=False, loc="upper left")
    ax_count.set_title("The hour effect is U-shaped, not linear")
    return _save(fig, out_dir / "vru_by_hour.png")


def render_vru_by_month(tables: ExplorationTables, out_dir: Path) -> Path:
    """Collisions per month above, VRU rate per month below, against the base rate."""
    month_t = tables.by_month
    base = tables.base_rate
    data = month_t.reset_index(names="month")
    data["rate"] = data["mean"] * 100
    order = data["month"].to_list()
    fig, (ax_count, ax_rate) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        height_ratios=[1, 2],
        gridspec_kw={"hspace": 0.25},
    )
    sns.barplot(data=data, x="month", y="size", order=order, color=COUNT_COLOR, ax=ax_count)
    ax_count.set_ylim(0, month_t["size"].max() * 1.06)
    _comma_axis(ax_count)
    ax_count.set_ylabel("collisions")
    sns.lineplot(data=data, x="month", y="rate", marker="o", color=RATE_COLOR, ax=ax_rate)
    ax_rate.set_xticks(range(len(order)), [name[:3] for name in order])
    ax_rate.axhline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    ax_rate.set_xlabel("month of occurrence")
    ax_rate.set_ylabel("VRU share (%)")
    ax_rate.legend(frameon=False, loc="upper left")
    ax_count.set_title("VRU share follows the season: February trough, autumn peak")
    return _save(fig, out_dir / "vru_by_month.png")


def render_by_year(tables: ExplorationTables, out_dir: Path) -> Path:
    """Collisions per year above, VRU rate below; the partial final year is named in the title."""
    year_t = tables.by_year
    base = tables.base_rate
    data = year_t.reset_index(names="year")
    # Years go in as strings so both plots treat them as categories: a numeric year makes
    # barplot place bars at categorical positions while lineplot sets a numeric axis, which
    # collapses every tick label onto the left edge.
    data["year"] = data["year"].astype(str)
    data["rate"] = data["mean"] * 100
    partial = str(data["year"].max())
    fig, (ax_count, ax_rate) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        height_ratios=[1, 2],
        gridspec_kw={"hspace": 0.25},
    )
    sns.barplot(data=data, x="year", y="size", color=COUNT_COLOR, ax=ax_count)
    ax_count.patches[-1].set_facecolor(SENTINEL_COLOR)
    ax_count.set_ylim(0, year_t["size"].max() * 1.06)
    _comma_axis(ax_count)
    ax_count.set_ylabel("collisions")
    sns.lineplot(data=data, x="year", y="rate", marker="o", color=RATE_COLOR, ax=ax_rate)
    ax_rate.axhline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    ax_rate.set_xlabel("year of occurrence")
    ax_rate.set_ylabel("VRU share (%)")
    ax_rate.legend(frameon=False, loc="upper left")
    ax_count.set_title(f"Counts dip in 2020-21 while the VRU share jumps ({partial} is partial)")
    return _save(fig, out_dir / "collisions_by_year.png")


def render_neighbourhoods(tables: ExplorationTables, out_dir: Path) -> Path:
    """Top and bottom ten neighbourhoods by VRU share, at neighbourhood level (C1)."""
    hood_t = tables.by_neighbourhood
    base = tables.base_rate
    min_rows = tables.hood_min_rows
    bottom = hood_t.tail(10).sort_values("mean")
    top = hood_t.head(10).sort_values("mean")
    data = pd.concat([bottom, top]).reset_index()
    data["name"] = data["NEIGHBOURHOOD_158"].str.split(" (", n=1, regex=False).str[0]
    data["share"] = data["mean"] * 100
    data["group"] = ["bottom"] * len(bottom) + ["top"] * len(top)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.barplot(data=data, x="share", y="name", hue="group", dodge=False, ax=ax)
    ax.axvline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    ax.set_xlabel("VRU share (%)")
    ax.set_ylabel("")
    ax.legend(frameon=False, loc="lower right", title="")
    ax.set_title(f"VRU share by neighbourhood ({min_rows:,}+ collisions), bottom and top ten")
    return _save(fig, out_dir / "vru_by_neighbourhood.png")


def _rates(table: pd.DataFrame) -> dict[str, float]:
    return {str(key): round(float(value), 6) for key, value in table["mean"].items()}


def _counts(table: pd.DataFrame) -> dict[str, int]:
    return {str(key): int(value) for key, value in table["size"].items()}


def _hood_records(table: pd.DataFrame) -> list[NeighbourhoodRecord]:
    return [
        NeighbourhoodRecord(
            neighbourhood=str(name),
            collisions=int(row["size"]),
            vru_share=round(float(row["mean"]), 6),
        )
        for name, row in table.iterrows()
    ]


def _stats_payload(
    tables: ExplorationTables,
    *,
    figures: list[str],
) -> ExplorationStats:
    """Every number the exploration doc cites, validated as one stats document."""
    raw = tables.raw
    kept = tables.kept
    miss = tables.missingness
    vru = kept["VRU"]
    return ExplorationStats(
        raw=RawStats(rows=len(raw), columns=int(raw.shape[1])),
        kept=KeptStats(
            rows=len(kept),
            vru_positive=int(vru.sum()),
            vru_rate=round(float(vru.mean()), 6),
            bicycle_positive=int(kept[SECONDARY_LABEL].sum()),
            bicycle_rate=round(float(kept[SECONDARY_LABEL].mean()), 6),
        ),
        means=MeanStats(
            occ_hour=round(float(kept["OCC_HOUR"].mean()), 6),
            latitude=round(float(kept["LAT_WGS84"].mean()), 6),
            longitude=round(float(kept["LONG_WGS84"].mean()), 6),
        ),
        numeric_corr=NumericCorrStats(
            labels=list(tables.numeric_corr.columns),
            matrix=[[float(value) for value in row] for row in tables.numeric_corr.to_numpy()],
        ),
        pearson_r_vs_vru=PearsonStats(
            occ_hour=round(pearson_r(kept["OCC_HOUR"], vru), 6),
            occ_year=round(pearson_r(kept["OCC_YEAR"], vru), 6),
            latitude=round(pearson_r(kept["LAT_WGS84"], vru), 6),
            longitude=round(pearson_r(kept["LONG_WGS84"], vru), 6),
            fatalities=round(pearson_r(kept["FATALITIES"], vru), 6),
        ),
        cramers_v=CramersVStats(
            labels=list(tables.cramers_v.columns),
            matrix=[
                [round(float(value), 6) for value in row] for row in tables.cramers_v.to_numpy()
            ],
        ),
        vru_rate_by_hour=_rates(tables.by_hour),
        collisions_by_hour=_counts(tables.by_hour),
        vru_rate_by_month=_rates(tables.by_month),
        collisions_by_month=_counts(tables.by_month),
        vru_rate_by_dow=_rates(tables.by_dow),
        collisions_by_dow=_counts(tables.by_dow),
        vru_rate_by_year=_rates(tables.by_year),
        collisions_by_year=_counts(tables.by_year),
        neighbourhoods=NeighbourhoodStats(
            kept_count=int(kept["NEIGHBOURHOOD_158"].nunique()),
            ranked_count=len(tables.by_neighbourhood),
            top=_hood_records(tables.by_neighbourhood.head(10)),
            bottom=_hood_records(tables.by_neighbourhood.tail(10)),
        ),
        missingness=miss,
        figures=figures,
    )
