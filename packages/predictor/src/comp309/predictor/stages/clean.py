"""Stage 2 — clean: the frozen modelling frame from the raw snapshot.

Reads only ``data/raw/`` and writes ``data/processed/clean.csv.gz`` plus the
counts beside it. ``data/raw/`` is never edited (`dataset.md` §1), and every
decision is recorded with the row count it changed so ``docs/data/cleaning.md``
can cite a figure instead of describing one (C5).

Row exclusion and label derivation are ADR 0001's, imported from
``comp309.predictor.label`` rather than restated, and the per-row dtypes come
from ``CollisionCleaner``, the same stateless step the fitted ``Pipeline``
carries (`docs/build/pipeline.md`).

The exclusion rule runs before the duplicate check on purpose. Deduplicating
first would keep whichever row came first, so an unusable first row would cost
us a usable second one and the frame would silently lose a labelled collision.
"""

import logging
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import Annotated, Final, Self

import pandas as pd
from comp309.predictor.artifacts import PROCESSED_DIR, write_gzip_csv
from comp309.predictor.data import load_raw
from comp309.predictor.label import (
    LABEL,
    LOCATION_SENTINEL,
    NOT_REPORTED,
    SECONDARY_LABEL,
    add_labels,
    exclusion_reasons,
)
from comp309.predictor.transformers import TEXT_COLUMNS, CollisionCleaner, canonical_values
from pydantic import BaseModel, ConfigDict, Field, model_validator

log = logging.getLogger(__name__)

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


class StepStats(_StatsModel):
    """One decision and the row count before and after it."""

    step: str
    rows_in: Count
    rows_out: Count

    @model_validator(mode="after")
    def _rows_do_not_grow(self) -> Self:
        if self.rows_out > self.rows_in:
            raise ValueError(
                f"{self.step} grew the frame: {self.rows_in} in, {self.rows_out} out",
            )
        return self


class ExclusionStats(_StatsModel):
    """ADR 0001's exclusions, each reason counted alone and then together.

    The three reasons overlap, so ``overlap`` is what the individual counts share
    and ``removed`` is the union rather than the sum. ``kept`` is what survives
    the rule, before the duplicate check runs.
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
    steps: list[StepStats]
    duplicates_removed: Count
    spellings_rewritten: Count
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
    def _rows_follow_the_steps(self) -> Self:
        if not self.steps:
            raise ValueError("steps must record at least one decision")
        if self.steps[0].rows_in != self.raw.rows:
            raise ValueError(
                f"the first step starts at {self.steps[0].rows_in} rows, not {self.raw.rows}",
            )
        for previous, current in pairwise(self.steps):
            if previous.rows_out != current.rows_in:
                raise ValueError(
                    f"{previous.step} leaves {previous.rows_out} rows, "
                    f"{current.step} starts from {current.rows_in}",
                )
        if self.steps[-1].rows_out != self.cleaned.rows:
            raise ValueError(
                f"the last step leaves {self.steps[-1].rows_out} rows, "
                f"but {self.cleaned.rows} were written",
            )
        return self


def run(*, processed_dir: Path = PROCESSED_DIR) -> None:
    """Stage entry point: read the snapshot and write ``processed_dir``."""
    started = perf_counter()
    # The read is the stage's longest single step, so it announces itself before it
    # starts rather than after: a silent terminal would look like a hung one.
    log.info("clean: reading the raw snapshot")
    frame, stats = clean(load_raw())
    written = write(frame, stats, processed_dir)
    paths = ", ".join(str(path) for path in written)
    log.info(
        "clean: %s raw rows, %s kept (%.2f%% VRU), %s columns; %s in %.1fs",
        f"{stats.raw.rows:,}",
        f"{stats.cleaned.rows:,}",
        stats.labels.vru_rate * 100,
        stats.cleaned.columns,
        paths,
        perf_counter() - started,
    )


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleanStats]:
    """Return the cleaned frame and the counts that produced it, without writing."""
    coerced = CollisionCleaner().transform(raw)
    spellings_rewritten = _rewritten_rows(raw, coerced)
    log.debug(
        "clean: coerced dtypes on %s rows, rewrote %s spellings",
        f"{len(coerced):,}",
        f"{spellings_rewritten:,}",
    )

    # The rule runs first so a duplicate can only ever cost a redundant kept row.
    reasons = exclusion_reasons(coerced)
    excluded = reasons.any(axis=1)
    survivors = coerced.loc[~excluded]
    counted = {reason: int(reasons[reason].sum()) for reason in reasons.columns}
    removed = int(excluded.sum())
    log.info(
        "clean: excluded %s of %s rows (%s; %s shared by more than one reason)",
        f"{removed:,}",
        f"{len(coerced):,}",
        ", ".join(f"{reason} {count:,}" for reason, count in counted.items()),
        f"{sum(counted.values()) - removed:,}",
    )

    duplicate_mask = _duplicate_mask(survivors)
    log.debug("clean: dropped %s duplicated offence numbers", f"{int(duplicate_mask.sum()):,}")
    labelled = add_labels(survivors.loc[~duplicate_mask])

    date_mismatches = _date_mismatches(coerced)
    sentinel_rows = _sentinel_rows(labelled)
    log.debug(
        "clean: %s date mismatches, %s rows still carrying a placeholder",
        f"{date_mismatches:,}",
        f"{sentinel_rows:,}",
    )
    dropped = [name for name in DROPPED_COLUMNS if name in labelled.columns]
    frame = labelled.drop(columns=dropped)

    unexpected = set(frame.columns) - set(COLUMN_ORDER)
    if unexpected:
        raise ValueError(f"cleaned frame carries unnamed columns: {sorted(unexpected)}")
    missing = set(COLUMN_ORDER) - set(frame.columns)
    if missing:
        raise ValueError(f"cleaned frame lost named columns: {sorted(missing)}")
    frame = frame.loc[:, list(COLUMN_ORDER)]

    labels = LabelStats(
        vru_positive=int(frame[LABEL].sum()),
        vru_rate=round(float(frame[LABEL].mean()), 6),
        bicycle_positive=int(frame[SECONDARY_LABEL].sum()),
        bicycle_rate=round(float(frame[SECONDARY_LABEL].mean()), 6),
    )
    log.debug(
        "clean: %s VRU positives (%.2f%%), %s bicycle positives (%.2f%%)",
        f"{labels.vru_positive:,}",
        labels.vru_rate * 100,
        f"{labels.bicycle_positive:,}",
        labels.bicycle_rate * 100,
    )

    stats = CleanStats(
        raw=ShapeStats(rows=len(raw), columns=int(raw.shape[1])),
        cleaned=ShapeStats(rows=len(frame), columns=int(frame.shape[1])),
        steps=[
            StepStats(step="coerce dtypes", rows_in=len(raw), rows_out=len(coerced)),
            StepStats(
                step="exclude unlabelled or unlocated rows",
                rows_in=len(coerced),
                rows_out=len(survivors),
            ),
            StepStats(
                step="drop duplicated offence numbers",
                rows_in=len(survivors),
                rows_out=len(frame),
            ),
        ],
        duplicates_removed=int(duplicate_mask.sum()),
        spellings_rewritten=spellings_rewritten,
        exclusions=ExclusionStats(
            rows=len(coerced),
            overlap=sum(counted.values()) - removed,
            removed=removed,
            kept=len(survivors),
            **counted,
        ),
        labels=labels,
        date_mismatches=date_mismatches,
        sentinel_rows_remaining=sentinel_rows,
        dropped_columns=[
            ColumnDecision(column=name, reason=DROPPED_COLUMNS[name]) for name in dropped
        ],
    )
    return frame, stats


def write(frame: pd.DataFrame, stats: CleanStats, out_dir: Path) -> list[Path]:
    """Write the frame and its counts under ``out_dir``, byte-identically on a rerun.

    The paths are derived here rather than recorded in ``stats``, so the location
    lives in one place and a caller writing elsewhere cannot contradict it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_path = out_dir / CLEAN_FILE
    write_gzip_csv(frame, frame_path)
    log.info("clean: wrote %s", frame_path)
    stats_path = out_dir / STATS_FILE
    stats_path.write_text(stats.model_dump_json(indent=2) + "\n")
    log.info("clean: wrote %s", stats_path)
    return [frame_path, stats_path]


def _duplicate_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows repeating an offence number, compared case-insensitively (§3.3)."""
    key = frame[NATURAL_KEY].astype("string").str.upper()
    return key.duplicated(keep="first")


def _rewritten_rows(before: pd.DataFrame, after: pd.DataFrame) -> int:
    """Rows whose text values the cleaner rewrote.

    `dataset.md` §3.1 records no padded or lower-case spellings, so this is
    expected to be 0. It is counted rather than assumed: a correction nobody
    counted is exactly what A4 asks not to do silently.

    Only the values :func:`canonical_values` settles can change, so the count is
    taken over those values and then confirmed against the frame the cleaner
    returned, rather than comparing every cell of both frames.
    """
    rewritten = 0
    for column in TEXT_COLUMNS:
        if column not in before:
            continue
        was, now = before[column], after[column]
        changed = [value for value, settled in canonical_values(was).items() if settled != value]
        if changed:
            rewritten += int((was.isin(changed) & was.ne(now)).sum())
    return int(rewritten)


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
