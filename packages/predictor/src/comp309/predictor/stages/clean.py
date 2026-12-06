"""Stage 2 — clean: the frozen modelling frame from the raw snapshot.

Reads only ``data/raw/`` and writes ``data/processed/clean.csv.gz`` plus the
counts beside it. ``data/raw/`` is never edited (`dataset.md` §1), and every
decision is recorded with the row count it changed so ``docs/data/cleaning.md``
can cite a figure instead of describing one (C5).

Row exclusion and label derivation are ADR 0001's, imported from
``comp309.predictor.label`` rather than restated, and the per-row dtypes come
from ``CollisionCleaner``, the same stateless step the fitted ``Pipeline``
carries (`docs/build/pipeline.md`).
"""

import gzip
from pathlib import Path
from typing import Annotated, Final, Self

import pandas as pd
from comp309.predictor.data import load_raw
from comp309.predictor.label import (
    LABEL,
    LOCATION_SENTINEL,
    NOT_REPORTED,
    SECONDARY_LABEL,
    exclusion_reasons,
    kept_frame,
)
from comp309.predictor.transformers import TEXT_COLUMNS, CollisionCleaner
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROCESSED_DIR: Final = Path("data", "processed")
"""Stage output, ignored by git and rebuilt by ``--all`` (`docs/build/pipeline.md`)."""

CLEAN_FILE: Final = "clean.csv.gz"
STATS_FILE: Final = "clean_stats.json"

NATURAL_KEY: Final = "EVENT_UNIQUE_ID"
"""`dataset.md` §3.3: unique per occurrence, and compared case-insensitively."""

COLUMN_ORDER: Final = (
    "EVENT_UNIQUE_ID",
    "OCC_DATE",
    "OCC_YEAR",
    "OCC_MONTH",
    "OCC_DOW",
    "OCC_HOUR",
    "DIVISION",
    "NEIGHBOURHOOD_158",
    "LAT_WGS84",
    "LONG_WGS84",
    LABEL,
    SECONDARY_LABEL,
)
"""The cleaned file's columns, in order. Stage 3 selects its five from here."""

DROPPED_COLUMNS: Final[dict[str, str]] = {
    "OBJECTID": "identifier: a portal row id, stable only for this snapshot (§3.3)",
    "FATALITIES": "A3: describes the outcome of the collision (§3.7)",
    "INJURY_COLLISIONS": "A3: describes the outcome of the collision (§3.7)",
    "FTR_COLLISIONS": "A3: describes the outcome of the collision (§3.7)",
    "PD_COLLISIONS": "A3: describes the outcome of the collision (§3.7)",
    "AUTOMOBILE": "A3: a participant flag, measured at the same moment as the label (§3.7)",
    "MOTORCYCLE": "A3: a participant flag, measured at the same moment as the label (§3.7)",
    "PASSENGER": "A3: a participant flag, measured at the same moment as the label (§3.7)",
    "BICYCLE": "A3: the label itself, replaced by the derived label (§3.7)",
    "PEDESTRIAN": "A3: the label itself, replaced by the derived label (§3.7)",
    "x": "redundant: duplicates LONG_WGS84 in EPSG:3857 (§3.6)",
    "y": "redundant: duplicates LAT_WGS84 in EPSG:3857 (§3.6)",
    "HOOD_158": "redundant: the numeric id of NEIGHBOURHOOD_158 (§3.5)",
}
"""Every column the cleaned file does not carry, with the reason it left."""

type Count = Annotated[int, Field(ge=0)]
type Rate = Annotated[float, Field(ge=0, le=1)]


class _StatsModel(BaseModel):
    """A stats document: immutable, and closed to keys the schema does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ShapeStats(_StatsModel):
    """Rows and columns at one end of the stage."""

    rows: Count
    columns: Count


class ExclusionStats(_StatsModel):
    """ADR 0001's exclusions, each reason counted alone and then together.

    The three reasons overlap, so ``overlap`` is what the individual counts share
    and ``removed`` is the union rather than the sum.
    """

    rows: Count
    blank_participant_flag: Count
    not_reported: Count
    no_location: Count
    overlap: Count
    removed: Count
    kept: Count

    @model_validator(mode="after")
    def _counts_add_up(self) -> Self:
        summed = self.blank_participant_flag + self.not_reported + self.no_location
        if summed - self.overlap != self.removed:
            raise ValueError(
                f"overlap {self.overlap} does not explain {summed} reasons against "
                f"{self.removed} removed rows",
            )
        if self.removed + self.kept != self.rows:
            raise ValueError(
                f"removed {self.removed} plus kept {self.kept} is not {self.rows} rows",
            )
        return self


class LabelStats(_StatsModel):
    """The labels' balance on the cleaned frame (`dataset.md` §3.2)."""

    vru_positive: Count
    vru_rate: Rate
    bicycle_positive: Count
    bicycle_rate: Rate

    @model_validator(mode="after")
    def _secondary_label_is_inside_the_primary_one(self) -> Self:
        if self.bicycle_positive > self.vru_positive:
            raise ValueError(
                f"bicycle positives {self.bicycle_positive} exceed VRU positives "
                f"{self.vru_positive}; a cyclist is a vulnerable road user",
            )
        return self


class ColumnDecision(_StatsModel):
    """One column that did not survive, and why."""

    column: str
    reason: str


class CleanStats(_StatsModel):
    """Every number ``docs/data/cleaning.md`` cites, as written to disk."""

    raw: ShapeStats
    cleaned: ShapeStats
    output: str
    duplicates_removed: Count
    exclusions: ExclusionStats
    labels: LabelStats
    date_mismatches: Count
    sentinel_rows_remaining: Count
    dropped_columns: list[ColumnDecision]

    @model_validator(mode="after")
    def _columns_reconcile(self) -> Self:
        expected = self.raw.columns - len(self.dropped_columns) + 2
        if self.cleaned.columns != expected:
            raise ValueError(
                f"{self.cleaned.columns} cleaned columns; "
                f"{self.raw.columns} raw minus {len(self.dropped_columns)} dropped "
                f"plus the 2 labels is {expected}",
            )
        return self

    @model_validator(mode="after")
    def _no_silent_column_loss(self) -> Self:
        if self.cleaned.rows != self.raw.rows - self.duplicates_removed - self.exclusions.removed:
            raise ValueError(
                f"{self.cleaned.rows} cleaned rows do not follow from {self.raw.rows} raw, "
                f"{self.duplicates_removed} duplicates, and {self.exclusions.removed} exclusions",
            )
        return self


def run() -> None:
    """Stage entry point: read the snapshot and write ``data/processed/``."""
    frame, stats = clean(load_raw())
    written = write(frame, stats, PROCESSED_DIR)
    paths = ", ".join(str(path) for path in written)
    print(
        f"clean: {stats.raw.rows:,} raw rows, {stats.exclusions.kept:,} kept "
        f"({stats.labels.vru_rate:.2%} VRU), {stats.cleaned.columns} columns; {paths}",
    )


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleanStats]:
    """Return the cleaned frame and the counts that produced it, without writing."""
    coerced = CollisionCleaner().transform(raw)

    duplicates = _duplicate_mask(coerced)
    deduped = coerced.loc[~duplicates]
    reasons = exclusion_reasons(deduped)
    labelled = kept_frame(deduped)

    date_mismatches = _date_mismatches(labelled)
    sentinel_rows = _sentinel_rows(labelled)
    dropped = [name for name in DROPPED_COLUMNS if name in labelled.columns]
    frame = labelled.drop(columns=dropped)

    unexpected = set(frame.columns) - set(COLUMN_ORDER)
    if unexpected:
        raise ValueError(f"cleaned frame carries unnamed columns: {sorted(unexpected)}")
    missing = set(COLUMN_ORDER) - set(frame.columns)
    if missing:
        raise ValueError(f"cleaned frame lost named columns: {sorted(missing)}")
    frame = frame.loc[:, list(COLUMN_ORDER)]

    summed = {
        name: int(reasons[name].sum())
        for name in reasons.columns
    }
    removed = int(reasons.any(axis=1).sum())
    stats = CleanStats(
        raw=ShapeStats(rows=len(raw), columns=int(raw.shape[1])),
        cleaned=ShapeStats(rows=len(frame), columns=int(frame.shape[1])),
        output=str(PROCESSED_DIR / CLEAN_FILE),
        duplicates_removed=int(duplicates.sum()),
        exclusions=ExclusionStats(
            rows=len(deduped),
            blank_participant_flag=summed["blank_participant_flag"],
            not_reported=summed["not_reported"],
            no_location=summed["no_location"],
            overlap=sum(summed.values()) - removed,
            removed=removed,
            kept=len(frame),
        ),
        labels=LabelStats(
            vru_positive=int(frame[LABEL].sum()),
            vru_rate=round(float(frame[LABEL].mean()), 6),
            bicycle_positive=int(frame[SECONDARY_LABEL].sum()),
            bicycle_rate=round(float(frame[SECONDARY_LABEL].mean()), 6),
        ),
        date_mismatches=date_mismatches,
        sentinel_rows_remaining=sentinel_rows,
        dropped_columns=[
            ColumnDecision(column=name, reason=DROPPED_COLUMNS[name]) for name in dropped
        ],
    )
    return frame, stats


def write(frame: pd.DataFrame, stats: CleanStats, out_dir: Path) -> list[Path]:
    """Write the frame and its counts under ``out_dir``, byte-identically on a rerun."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_path = out_dir / CLEAN_FILE
    _write_gzip_csv(frame, frame_path)
    stats_path = out_dir / STATS_FILE
    stats_path.write_text(stats.model_dump_json(indent=2) + "\n")
    return [frame_path, stats_path]


def _write_gzip_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write gzip with a fixed mtime and no embedded name, so reruns are identical.

    ``data/raw/`` uses ``gzip -9 -n`` for the same reason (`dataset.md` §1); an
    archive that stores the time it was written cannot be compared byte for byte.
    """
    with (
        path.open("wb") as handle,
        gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=9, mtime=0) as archive,
    ):
        frame.to_csv(archive, index=False, date_format="%Y-%m-%d", lineterminator="\n")


def _duplicate_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows repeating an offence number, compared case-insensitively (§3.3)."""
    key = frame[NATURAL_KEY].astype("string").str.upper()
    return key.duplicated(keep="first")


def _date_mismatches(frame: pd.DataFrame) -> int:
    """Rows where the parsed date disagrees with the year, month, and day columns (§3.4)."""
    dates = frame["OCC_DATE"]
    mismatched = dates.dt.year.ne(frame["OCC_YEAR"])
    mismatched |= dates.dt.month_name().ne(frame["OCC_MONTH"])
    mismatched |= dates.dt.day_name().ne(frame["OCC_DOW"])
    return int(mismatched.sum())


def _sentinel_rows(frame: pd.DataFrame) -> int:
    """Rows still carrying an ``N/R`` or ``NSA`` placeholder after the exclusions."""
    tokens = (NOT_REPORTED, LOCATION_SENTINEL)
    found = pd.Series(data=False, index=frame.index)
    for column in TEXT_COLUMNS:
        if column in frame:
            found |= frame[column].isin(tokens)
    return int(found.sum())
