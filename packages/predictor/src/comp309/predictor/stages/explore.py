"""Stage 1 — explore: descriptive statistics and figures from the raw snapshot.

Reads only ``data/raw/`` and writes only ``figures/`` (C5): every number
``docs/data/exploration.md`` cites is computed here and recorded in
``figures/exploration_stats.json``, so the doc never carries a hand-typed
figure. Location figures stay at neighbourhood level (C1), and the frame the
rates are computed on applies ADR 0001's exclusion rule read-only — writing the
cleaned file is stage 2's job, not this one.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Annotated, Final, Self

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from comp309.predictor.data import load_raw
from comp309.predictor.label import PARTICIPANTS, kept_frame
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import chi2_contingency

FIGURES_DIR: Final = Path("figures")
"""Stage output, relative to the repository root (``docs/build/layout.md``)."""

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
    "OCC_YEAR": "time (split key)",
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

MONTH_ORDER: Final = (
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

DOW_ORDER: Final = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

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


type Rate = Annotated[float, Field(ge=0, le=1)]
type Correlation = Annotated[float, Field(ge=-1, le=1)]
type Count = Annotated[int, Field(ge=0)]


class _StatsModel(BaseModel):
    """A stats document: immutable, and closed to keys the schema does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class RawStats(_StatsModel):
    """Shape of the raw snapshot."""

    rows: Count
    columns: Count


class KeptStats(_StatsModel):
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


class MeanStats(_StatsModel):
    """Means of the numeric features."""

    occ_hour: float = Field(ge=0, le=23)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class PearsonStats(_StatsModel):
    """Pearson correlation between each numeric column and the label."""

    occ_hour: float = Field(ge=-1, le=1)
    occ_year: float = Field(ge=-1, le=1)
    latitude: float = Field(ge=-1, le=1)
    longitude: float = Field(ge=-1, le=1)
    fatalities: float = Field(ge=-1, le=1)


class NumericCorrStats(_StatsModel):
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


class CramersVStats(_StatsModel):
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


class NeighbourhoodRecord(_StatsModel):
    """One ranked neighbourhood."""

    neighbourhood: str
    collisions: Count
    vru_share: Rate


class NeighbourhoodStats(_StatsModel):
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


class MissingnessStats(_StatsModel):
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


class ExplorationStats(_StatsModel):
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


def run() -> None:
    """Stage entry point: read the snapshot and write ``figures/``."""
    # Only the CLI forces headless; doing it at import time would override the
    # backend of anything that imports these helpers, such as a notebook.
    mpl.use("Agg")
    payload = explore(load_raw(), FIGURES_DIR)
    kept = payload.kept
    print(
        f"explore: {payload.raw.rows:,} raw rows, "
        f"{kept.rows:,} kept ({kept.vru_rate:.2%} VRU), "
        f"{len(payload.figures)} files under {FIGURES_DIR}/",
    )


def explore(
    raw: pd.DataFrame,
    out_dir: Path,
    *,
    hood_min_rows: int = HOOD_MIN_ROWS,
) -> ExplorationStats:
    """Compute every exploration statistic and write the figures under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    kept = kept_frame(raw)
    hour_t = rate_table(kept, "OCC_HOUR", order=range(24))
    month_t = rate_table(kept, "OCC_MONTH", order=MONTH_ORDER)
    dow_t = rate_table(kept, "OCC_DOW", order=DOW_ORDER)
    year_t = rate_table(kept, "OCC_YEAR")
    hood_t = hood_table(kept, hood_min_rows)
    vmat = v_matrix(kept)
    corr = numeric_corr(kept)
    miss = missingness(raw)
    base = float(kept["VRU"].mean())

    written = [
        render_field_table_md(raw, miss, out_dir),
        render_field_table_png(raw, miss, out_dir),
        render_missingness(raw, miss, out_dir),
        render_numeric_corr(corr, out_dir),
        render_cramers_v(vmat, out_dir),
        render_vru_by_hour(hour_t, base, out_dir),
        render_vru_by_month(month_t, base, out_dir),
        render_by_year(year_t, base, out_dir),
        render_neighbourhoods(hood_t, base, out_dir, hood_min_rows),
    ]

    payload = _stats_payload(
        raw,
        kept,
        hour_t,
        month_t,
        dow_t,
        year_t,
        hood_t,
        vmat,
        corr,
        miss,
        figures=[str(path) for path in written],
    )
    (out_dir / "exploration_stats.json").write_text(payload.model_dump_json(indent=2) + "\n")
    return payload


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


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "savefig.dpi": 200,
        },
    )


def _comma_axis(axis: plt.Axes) -> None:
    """Format a count axis with thousands separators."""
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def _save(fig: Figure, path: Path) -> Path:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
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
    for order in (MONTH_ORDER, DOW_ORDER):
        if as_set <= set(order):
            return [value for value in order if value in as_set]
    return sorted(str(value) for value in as_set)


def render_field_table_md(raw: pd.DataFrame, miss: MissingnessStats, out_dir: Path) -> Path:
    """Render the full 23-row field table as generated markdown."""
    per_column = column_missing(raw)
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
        values = _value_summary(raw[column], column)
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
    return path


def render_field_table_png(raw: pd.DataFrame, miss: MissingnessStats, out_dir: Path) -> Path:
    """Render a slide-sized excerpt: features, label inputs, one location field."""
    kept = kept_frame(raw)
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


def render_missingness(raw: pd.DataFrame, miss: MissingnessStats, out_dir: Path) -> Path:
    """Per-column share of null, N/R, and placeholder rows, in schema order."""
    per_column = column_missing(raw)
    rows = len(raw)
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
    ax.set_xlabel(f"share of {len(raw):,} rows")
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


def render_numeric_corr(corr: pd.DataFrame, out_dir: Path) -> Path:
    """Heatmap of `DataFrame.corr()`, the course's correlation call, on the numeric columns."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Numeric correlations: no collinearity, and a weak label signal")
    return _save(fig, out_dir / "numeric_corr.png")


def render_cramers_v(vmat: pd.DataFrame, out_dir: Path) -> Path:
    """Render the Cramér's V heatmap over label, time, and location categoricals."""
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
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, out_dir / "cramers_v.png")


def render_vru_by_hour(hour_t: pd.DataFrame, base: float, out_dir: Path) -> Path:
    """Collisions per hour above, VRU rate per hour below, against the base rate."""
    fig, (ax_count, ax_rate) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        height_ratios=[1, 2],
    )
    hours = hour_t.index.to_numpy()
    ax_count.bar(hours, hour_t["size"], color=COUNT_COLOR)
    ax_count.set_ylim(0, hour_t["size"].max() * 1.06)
    _comma_axis(ax_count)
    ax_count.set_ylabel("collisions")
    ax_rate.plot(hours, hour_t["mean"] * 100, marker="o", color=RATE_COLOR, linewidth=2)
    ax_rate.axhline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    ax_rate.set_xlabel("hour of occurrence")
    ax_rate.set_ylabel("VRU share (%)")
    ax_rate.set_xticks(hours)
    ax_rate.legend(frameon=False, loc="upper left")
    best = hour_t["mean"].idxmax()
    worst = hour_t["mean"].idxmin()
    ax_rate.annotate(
        f"{worst:02d}:00 · {hour_t.loc[worst, 'mean']:.2%}",
        (worst, hour_t.loc[worst, "mean"] * 100),
        textcoords="offset points",
        xytext=(14, 6),
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.8},
    )
    ax_rate.annotate(
        f"{best:02d}:00 · {hour_t.loc[best, 'mean']:.2%}",
        (best, hour_t.loc[best, "mean"] * 100),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=9,
    )
    ax_count.set_title("The hour effect is U-shaped, not linear")
    return _save(fig, out_dir / "vru_by_hour.png")


def render_vru_by_month(month_t: pd.DataFrame, base: float, out_dir: Path) -> Path:
    """Collisions per month above, VRU rate per month below, against the base rate."""
    fig, (ax_count, ax_rate) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        height_ratios=[1, 2],
    )
    months = month_t.index.to_list()
    labels = [month[:3] for month in months]
    ax_count.bar(labels, month_t["size"], color=COUNT_COLOR)
    ax_count.set_ylim(0, month_t["size"].max() * 1.06)
    _comma_axis(ax_count)
    ax_count.set_ylabel("collisions")
    ax_rate.plot(labels, month_t["mean"] * 100, marker="o", color=RATE_COLOR, linewidth=2)
    ax_rate.axhline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    ax_rate.set_xlabel("month of occurrence")
    ax_rate.set_ylabel("VRU share (%)")
    ax_rate.legend(frameon=False, loc="upper left")
    ax_count.set_title("VRU share follows the season: February trough, autumn peak")
    return _save(fig, out_dir / "vru_by_month.png")


def render_by_year(year_t: pd.DataFrame, base: float, out_dir: Path) -> Path:
    """Collisions per year with the VRU-rate line, partial final year marked."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    years = year_t.index.to_numpy()
    colors = [SENTINEL_COLOR if year == years.max() else COUNT_COLOR for year in years]
    ax.bar(years, year_t["size"], color=colors, width=0.7)
    _comma_axis(ax)
    ax.set_xlabel("year of occurrence")
    ax.set_ylabel("collisions")
    partial = year_t.loc[years.max()]
    ax.annotate(
        "partial: to Sep 30",
        (years.max(), partial["size"]),
        textcoords="offset points",
        xytext=(-6, 8),
        ha="right",
        fontsize=9,
        color=SENTINEL_COLOR,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
    )
    ax_rate = ax.twinx()
    ax_rate.plot(years, year_t["mean"] * 100, marker="o", color=RATE_COLOR, linewidth=2)
    ax_rate.set_ylabel("VRU share (%)", color=RATE_COLOR)
    ax_rate.spines["right"].set_visible(True)
    ax_rate.spines["right"].set_color(RATE_COLOR)
    ax_rate.tick_params(axis="y", colors=RATE_COLOR)
    rate_low = float(year_t["mean"].min()) * 100
    rate_high = float(year_t["mean"].max()) * 100
    ax_rate.set_ylim(rate_low * 0.9, rate_high * 1.12)
    ax.set_title("Counts dip in 2020-21 while the VRU share jumps")
    return _save(fig, out_dir / "collisions_by_year.png")


def render_neighbourhoods(
    hood_t: pd.DataFrame,
    base: float,
    out_dir: Path,
    min_rows: int,
) -> Path:
    """Top and bottom ten neighbourhoods by VRU share, at neighbourhood level (C1)."""
    top = hood_t.head(10).iloc[::-1]
    bottom = hood_t.tail(10)
    combined = pd.concat([bottom, top])
    names = [name.split(" (", 1)[0] for name in combined.index]

    fig, ax = plt.subplots(figsize=(9, 7))
    positions = np.concatenate([np.arange(len(bottom)), np.arange(len(top)) + len(bottom) + 1.25])
    colors = [NULL_COLOR] * len(bottom) + [RATE_COLOR] * len(top)
    ax.barh(positions, combined["mean"] * 100, color=colors, height=0.7)
    ax.set_yticks(positions, labels=names, fontsize=9)
    ax.axvline(base * 100, linestyle="--", color="#888888", label=f"base rate {base:.2%}")
    for position, (_, row) in zip(positions, combined.iterrows(), strict=True):
        ax.text(
            row["mean"] * 100 + 0.12,
            float(position),
            f"{row['mean']:.2%} ({int(row['size']):,})",
            va="center",
            fontsize=8,
            zorder=3,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    ax.set_xlabel("VRU share (%)")
    ax.set_xlim(0, combined["mean"].max() * 100 * 1.22)
    ax.legend(frameon=False, loc="lower right")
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
    raw: pd.DataFrame,
    kept: pd.DataFrame,
    hour_t: pd.DataFrame,
    month_t: pd.DataFrame,
    dow_t: pd.DataFrame,
    year_t: pd.DataFrame,
    hood_t: pd.DataFrame,
    vmat: pd.DataFrame,
    corr: pd.DataFrame,
    miss: MissingnessStats,
    *,
    figures: list[str],
) -> ExplorationStats:
    """Every number the exploration doc cites, validated as one stats document."""
    vru = kept["VRU"]
    return ExplorationStats(
        raw=RawStats(rows=len(raw), columns=int(raw.shape[1])),
        kept=KeptStats(
            rows=len(kept),
            vru_positive=int(vru.sum()),
            vru_rate=round(float(vru.mean()), 6),
            bicycle_positive=int((kept["BICYCLE"] == "YES").sum()),
            bicycle_rate=round(float((kept["BICYCLE"] == "YES").mean()), 6),
        ),
        means=MeanStats(
            occ_hour=round(float(kept["OCC_HOUR"].mean()), 6),
            latitude=round(float(kept["LAT_WGS84"].mean()), 6),
            longitude=round(float(kept["LONG_WGS84"].mean()), 6),
        ),
        numeric_corr=NumericCorrStats(
            labels=list(corr.columns),
            matrix=[[float(value) for value in row] for row in corr.to_numpy()],
        ),
        pearson_r_vs_vru=PearsonStats(
            occ_hour=round(pearson_r(kept["OCC_HOUR"], vru), 6),
            occ_year=round(pearson_r(kept["OCC_YEAR"], vru), 6),
            latitude=round(pearson_r(kept["LAT_WGS84"], vru), 6),
            longitude=round(pearson_r(kept["LONG_WGS84"], vru), 6),
            fatalities=round(pearson_r(kept["FATALITIES"], vru), 6),
        ),
        cramers_v=CramersVStats(
            labels=list(vmat.columns),
            matrix=[[round(float(value), 6) for value in row] for row in vmat.to_numpy()],
        ),
        vru_rate_by_hour=_rates(hour_t),
        collisions_by_hour=_counts(hour_t),
        vru_rate_by_month=_rates(month_t),
        collisions_by_month=_counts(month_t),
        vru_rate_by_dow=_rates(dow_t),
        collisions_by_dow=_counts(dow_t),
        vru_rate_by_year=_rates(year_t),
        collisions_by_year=_counts(year_t),
        neighbourhoods=NeighbourhoodStats(
            kept_count=int(kept["NEIGHBOURHOOD_158"].nunique()),
            ranked_count=len(hood_t),
            top=_hood_records(hood_t.head(10)),
            bottom=_hood_records(hood_t.tail(10)),
        ),
        missingness=miss,
        figures=figures,
    )
