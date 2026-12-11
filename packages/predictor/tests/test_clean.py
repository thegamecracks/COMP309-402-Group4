"""Stage 2's cleaning seam, its counts, and its written artifacts."""

import gzip
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from comp309.predictor.artifacts import CLEAN_FILE, CLEAN_STATS_FILE
from comp309.predictor.columns import COLUMN_ORDER
from comp309.predictor.label import PARTICIPANTS, SECONDARY_LABEL, kept_frame
from comp309.predictor.stages import STAGES, clean as clean_module
from comp309.predictor.stages.clean import (
    DROPPED_COLUMNS,
    CleanStats,
    ExclusionStats,
    ShapeStats,
    clean,
    write,
)
from comp309.predictor.transformers import CollisionCleaner
from pydantic import ValidationError

A3_COLUMNS = tuple(name for name, reason in DROPPED_COLUMNS.items() if reason.startswith("A3"))
"""The columns the stage records as leaving under A3, derived rather than re-listed."""


def _row(**overrides: Any) -> dict[str, Any]:
    """One row that would be kept: a motor-vehicle-occupant collision in 2024."""
    row: dict[str, Any] = {
        "OBJECTID": 1,
        "EVENT_UNIQUE_ID": "GO-1",
        "OCC_DATE": "1/1/2024 5:00:00 AM",
        "OCC_MONTH": "January",
        "OCC_DOW": "Monday",
        "OCC_YEAR": 2024,
        "OCC_HOUR": 8,
        "DIVISION": "D11",
        "FATALITIES": 0,
        "INJURY_COLLISIONS": "NO",
        "FTR_COLLISIONS": "NO",
        "PD_COLLISIONS": "YES",
        "HOOD_158": "001",
        "NEIGHBOURHOOD_158": "A (1)",
        "LONG_WGS84": -79.4,
        "LAT_WGS84": 43.7,
        "AUTOMOBILE": "YES",
        "MOTORCYCLE": "NO",
        "PASSENGER": "NO",
        "BICYCLE": "NO",
        "PEDESTRIAN": "NO",
        "x": -8_838_000.0,
        "y": 5_434_000.0,
    }
    row.update(overrides)
    return row


def _raw() -> pd.DataFrame:
    """Nine rows covering every exclusion branch, one duplicate, and one overlap."""
    rows = [
        # 1. kept, positive via BICYCLE
        _row(EVENT_UNIQUE_ID="GO-1", OBJECTID=1, BICYCLE="YES"),
        # 2. kept, positive via PEDESTRIAN only
        _row(EVENT_UNIQUE_ID="GO-2", OBJECTID=2, AUTOMOBILE="NO", PEDESTRIAN="YES"),
        # 3. kept, negative: a motor-vehicle occupant
        _row(EVENT_UNIQUE_ID="GO-3", OBJECTID=3),
        # 4. blank participant flags
        _row(
            EVENT_UNIQUE_ID="GO-4",
            OBJECTID=4,
            AUTOMOBILE=None,
            MOTORCYCLE=None,
            PASSENGER=None,
            BICYCLE=None,
            PEDESTRIAN=None,
        ),
        # 5. not reported
        _row(EVENT_UNIQUE_ID="GO-5", OBJECTID=5, AUTOMOBILE="N/R"),
        # 6. unlocated and blank, so it is excluded for two reasons at once
        _row(
            EVENT_UNIQUE_ID="GO-6",
            OBJECTID=6,
            DIVISION="NSA",
            HOOD_158="NSA",
            NEIGHBOURHOOD_158="NSA",
            LONG_WGS84=0.0,
            LAT_WGS84=0.0,
            AUTOMOBILE=None,
            MOTORCYCLE=None,
            PASSENGER=None,
            BICYCLE=None,
            PEDESTRIAN=None,
        ),
        # 7. repeats row 3's offence number in lower case
        _row(EVENT_UNIQUE_ID="go-3", OBJECTID=7),
        # 8. not reported, spelled with whitespace and in lower case
        _row(EVENT_UNIQUE_ID="GO-8", OBJECTID=8, BICYCLE=" n/r "),
        # 9. an unlocated row that still carries a division and real coordinates
        _row(
            EVENT_UNIQUE_ID="GO-9",
            OBJECTID=9,
            DIVISION="D11",
            HOOD_158="NSA",
            NEIGHBOURHOOD_158="NSA",
        ),
    ]
    return pd.DataFrame(rows)


def test_rows_without_a_label_or_a_location_are_dropped() -> None:
    """ADR 0001's rule, kept here rather than only in stage 1's copy of it."""
    frame, stats = clean(_raw())

    assert frame["EVENT_UNIQUE_ID"].to_list() == ["GO-1", "GO-2", "GO-3"]
    assert stats.exclusions.kept == 4  # before the duplicate check
    assert stats.cleaned.rows == 3


def test_each_exclusion_is_counted_alone_and_together() -> None:
    """The three reasons overlap, so the union is smaller than their sum."""
    _, stats = clean(_raw())

    exclusions = stats.exclusions
    assert exclusions.rows == 9  # every row the rule saw, duplicates included
    assert exclusions.blank_participant_flag == 2  # rows 4 and 6
    assert exclusions.not_reported == 2  # rows 5 and 8
    assert exclusions.no_location == 2  # rows 6 and 9
    assert exclusions.overlap == 1  # row 6 is blank and unlocated
    assert exclusions.removed == 5
    assert exclusions.kept == 4  # rows 1, 2, 3, and 7 survive the rule
    assert stats.duplicates_removed == 1  # and row 7 is the duplicate
    assert stats.cleaned.rows == 3


def test_clean_reports_each_decision_as_it_makes_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Name every count the stage decided on, so a surprising total is traceable."""
    with caplog.at_level(logging.DEBUG, logger="comp309.predictor.stages.clean"):
        clean(_raw())

    assert caplog.messages == [
        "clean: coerced dtypes on 9 rows, rewrote 1 spellings",
        (
            "clean: excluded 5 of 9 rows (blank_participant_flag 2, not_reported 2, "
            "no_location 2; 1 shared by more than one reason)"
        ),
        "clean: dropped 1 duplicated offence numbers",
        "clean: 0 date mismatches, 0 rows still carrying a placeholder",
        "clean: 2 VRU positives (66.67%), 1 bicycle positives (33.33%)",
    ]


def test_write_reports_each_artifact(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Announce each file as it lands, since the gzip write is the stage's slow tail."""
    frame, stats = clean(_raw())
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="comp309.predictor.stages.clean"):
        written = write(frame, stats, tmp_path)

    assert caplog.messages == [f"clean: wrote {path}" for path in written]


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

    monkeypatch.setattr(clean_module, "load_raw", fake_load_raw)
    with caplog.at_level(logging.INFO, logger="comp309.predictor.stages.clean"):
        clean_module.run(processed_dir=tmp_path)

    assert reads == [1]
    assert caplog.messages[0] == "clean: reading the raw snapshot"
    assert re.fullmatch(
        rf"clean: 9 raw rows, 3 kept \(66\.67% VRU\), 12 columns; "
        rf"{re.escape(str(tmp_path / CLEAN_FILE))}, {re.escape(str(tmp_path / CLEAN_STATS_FILE))} "
        rf"in \d+\.\ds",
        caplog.messages[-1],
    )


def test_the_secondary_label_is_a_subset_of_the_primary_one() -> None:
    """A cyclist is a vulnerable road user, so BICYCLE's positives cannot exceed VRU's."""
    frame, stats = clean(_raw())

    assert frame["VRU"].to_list() == [1, 1, 0]
    assert frame["BICYCLE"].to_list() == [1, 0, 0]
    assert stats.labels.vru_positive == 2
    assert stats.labels.bicycle_positive == 1


def test_the_kept_frame_consumes_the_participant_flags() -> None:
    """ADR 0009: no frame holds a raw ``BICYCLE`` beside the derived label of that name."""
    shared = kept_frame(_raw())

    assert set(PARTICIPANTS).difference({SECONDARY_LABEL}).isdisjoint(shared.columns)
    assert set(shared[SECONDARY_LABEL].unique()) <= {0, 1}


def test_no_a3_column_survives_into_the_cleaned_frame() -> None:
    """Done-when 4: the leakage columns leave here, not at feature selection."""
    frame, _ = clean(_raw())

    # The derived cyclist label carries the raw flag's name (ADR 0009), so it is the one
    # A3 name the cleaned frame is expected to keep.
    assert set(frame.columns).isdisjoint(set(A3_COLUMNS) - {SECONDARY_LABEL})


def test_the_cleaned_frame_carries_exactly_the_documented_columns() -> None:
    """A new source column cannot pass through without someone naming it."""
    frame, stats = clean(_raw())

    assert tuple(frame.columns) == COLUMN_ORDER
    assert {decision.column for decision in stats.dropped_columns} == set(DROPPED_COLUMNS)


def test_the_cleaned_frame_agrees_with_the_rule_stage_1_uses() -> None:
    """Both stages read ADR 0001 from one module, so the labels cannot diverge."""
    frame, _ = clean(_raw())
    shared = kept_frame(_raw())

    assert frame["VRU"].to_list() == shared.loc[frame.index, "VRU"].to_list()
    assert frame["BICYCLE"].to_list() == shared.loc[frame.index, "BICYCLE"].to_list()


def test_a_duplicate_offence_number_is_removed_case_insensitively() -> None:
    """Done-when 2: the natural key from #6, compared case-insensitively (§3.3)."""
    _, stats = clean(_raw())

    assert stats.duplicates_removed == 1


def test_a_placeholder_spelling_is_canonical_before_it_is_counted() -> None:
    """` n/r ` is the same exclusion as `N/R`, not a value the model would learn."""
    _, stats = clean(_raw())

    assert stats.sentinel_rows_remaining == 0
    assert stats.exclusions.not_reported == 2


def test_the_occurrence_date_is_parsed_and_its_clock_discarded() -> None:
    """The clock is local midnight in UTC (§3.4), so only the date is kept."""
    frame, stats = clean(_raw())

    dates = frame["OCC_DATE"]
    assert pd.api.types.is_datetime64_any_dtype(dates)
    assert (dates.dt.hour == 0).all()
    assert dates.dt.date.unique().tolist() == [pd.Timestamp("2024-01-01").date()]
    assert stats.date_mismatches == 0


def test_a_date_that_disagrees_with_its_columns_is_counted() -> None:
    """§3.4 claims the columns are consistent; the stage measures it rather than assuming."""
    raw = _raw()
    raw.loc[0, "OCC_DOW"] = "Friday"

    _, stats = clean(raw)

    assert stats.date_mismatches == 1


def test_stats_reject_exclusions_whose_counts_do_not_add_up() -> None:
    """A silently wrong count is worse than a crash: it reaches the report."""
    with pytest.raises(ValidationError, match="overlap"):
        ExclusionStats(
            rows=10,
            blank_participant_flag=2,
            not_reported=2,
            no_location=2,
            overlap=0,
            removed=5,
            kept=5,
        )


def test_stats_reject_rows_that_vanish_without_a_recorded_decision() -> None:
    """Done-when 2: every dropped row belongs to a reason on the record."""
    _, stats = clean(_raw())

    with pytest.raises(ValidationError, match="the last step leaves"):
        CleanStats(
            raw=stats.raw,
            cleaned=ShapeStats(rows=99, columns=stats.cleaned.columns),
            steps=stats.steps,
            duplicates_removed=stats.duplicates_removed,
            spellings_rewritten=stats.spellings_rewritten,
            exclusions=stats.exclusions,
            labels=stats.labels,
            date_mismatches=stats.date_mismatches,
            sentinel_rows_remaining=stats.sentinel_rows_remaining,
            dropped_columns=stats.dropped_columns,
        )


def test_clean_is_registered_after_explore() -> None:
    """Stages follow the rubric order, so the chain runs them in that order."""
    names = tuple(stage.name for stage in STAGES)

    assert names[:2] == ("explore", "clean")


def test_a_rerun_writes_the_same_bytes(tmp_path: Path) -> None:
    """Done-when 3: a cleaned file that changes between runs cannot be cited."""
    frame, stats = clean(_raw())

    first = write(frame, stats, tmp_path / "first")
    second = write(frame, stats, tmp_path / "second")

    for left, right in zip(first, second, strict=True):
        assert left.name == right.name
        assert left.read_bytes() == right.read_bytes()


def test_the_written_frame_round_trips(tmp_path: Path) -> None:
    """The artifact is a gzip CSV the next stage reads, not an in-memory frame."""
    frame, stats = clean(_raw())
    write(frame, stats, tmp_path)

    with gzip.open(tmp_path / CLEAN_FILE) as handle:
        reloaded = pd.read_csv(handle)

    assert tuple(reloaded.columns) == COLUMN_ORDER
    assert len(reloaded) == len(frame)
    assert reloaded["EVENT_UNIQUE_ID"].to_list() == frame["EVENT_UNIQUE_ID"].to_list()
    assert json.loads((tmp_path / CLEAN_STATS_FILE).read_text())["cleaned"]["rows"] == len(frame)


def test_the_cleaner_fits_a_training_frame_and_transforms_a_held_out_one() -> None:
    """`docs/build/pipeline.md`: a transformer is fitted on train, then used on test."""
    cleaner = CollisionCleaner().fit(_raw().iloc[:5])
    held_out = _raw().iloc[5:]

    transformed = cleaner.transform(held_out)

    assert len(transformed) == len(held_out)
    assert pd.api.types.is_datetime64_any_dtype(transformed["OCC_DATE"])


def test_the_cleaner_is_idempotent() -> None:
    """Stage 2 cleans, then the Pipeline's first step cleans the same rows again."""
    once = CollisionCleaner().fit_transform(_raw())
    twice = CollisionCleaner().fit_transform(once)

    pd.testing.assert_frame_equal(once, twice)


def test_the_cleaned_file_is_built_from_the_committed_snapshot(
    cleaned_snapshot: tuple[pd.DataFrame, CleanStats],
) -> None:
    """The counts `docs/data/cleaning.md` cites come from the stage, not from prose."""
    _, stats = cleaned_snapshot

    assert stats.raw.rows == 841_092
    assert stats.raw.columns == 23
    assert stats.exclusions.removed == 141_271
    assert stats.exclusions.kept == 699_821
    assert stats.labels.vru_positive == 31_962
    assert stats.duplicates_removed == 0
    assert stats.sentinel_rows_remaining == 0
    assert stats.date_mismatches == 0


def _table_counts(doc: str) -> set[int]:
    """Every whole number appearing in a table cell of the doc."""
    counts: set[int] = set()
    for line in doc.splitlines():
        if not line.startswith("|"):
            continue
        for cell in line.strip("|").split("|"):
            digits = cell.strip().strip("*").replace(",", "")
            if digits.isdigit():
                counts.add(int(digits))
    return counts


def _produced_counts(stats: CleanStats) -> set[int]:
    """Every whole number the stage records."""
    return {
        stats.raw.rows,
        stats.raw.columns,
        stats.cleaned.rows,
        stats.cleaned.columns,
        stats.duplicates_removed,
        stats.spellings_rewritten,
        stats.exclusions.rows,
        stats.exclusions.blank_participant_flag,
        stats.exclusions.not_reported,
        stats.exclusions.no_location,
        stats.exclusions.overlap,
        stats.exclusions.removed,
        stats.exclusions.kept,
        stats.labels.vru_positive,
        stats.labels.bicycle_positive,
        stats.date_mismatches,
        stats.sentinel_rows_remaining,
        *(step.rows_in for step in stats.steps),
        *(step.rows_out for step in stats.steps),
    }


def test_the_cleaning_doc_cites_only_counts_the_stage_produces(
    cleaned_snapshot: tuple[pd.DataFrame, CleanStats],
) -> None:
    """The doc's tables are the record an iteration answer cites, so they must be the stage's."""
    _, stats = cleaned_snapshot
    doc = (Path.cwd() / "docs" / "data" / "cleaning.md").read_text()

    stray = _table_counts(doc) - _produced_counts(stats)
    assert not stray, f"cleaning.md states counts the stage does not produce: {sorted(stray)}"


def test_the_cleaning_doc_names_the_stage_s_steps(
    cleaned_snapshot: tuple[pd.DataFrame, CleanStats],
) -> None:
    """A decision in the doc that the stage does not take would be a claim without a step."""
    _, stats = cleaned_snapshot
    doc = (Path.cwd() / "docs" / "data" / "cleaning.md").read_text()

    for step in stats.steps:
        assert step.step in doc, f"cleaning.md does not record the step {step.step!r}"


def test_a_duplicate_cannot_cost_us_a_usable_row() -> None:
    """The rule runs before the duplicate check, so an unusable first row cannot win.

    Deduplicating first would keep row 1 and then drop it as not reported, losing the
    labelled collision row 2 carries. This is why the order in `clean` is not cosmetic.
    """
    raw = pd.DataFrame(
        [
            _row(EVENT_UNIQUE_ID="GO-9001", OBJECTID=1, AUTOMOBILE="N/R"),
            _row(EVENT_UNIQUE_ID="GO-9001", OBJECTID=2, BICYCLE="YES"),
        ],
    )

    frame, stats = clean(raw)

    assert frame["EVENT_UNIQUE_ID"].to_list() == ["GO-9001"]
    assert frame["VRU"].to_list() == [1]
    assert stats.duplicates_removed == 0
    assert stats.exclusions.not_reported == 1


def test_a_row_whose_spelling_was_rewritten_is_counted() -> None:
    """A4: a corrected value has to appear on the record, not happen quietly."""
    _, stats = clean(_raw())

    assert stats.spellings_rewritten == 1  # row 8 carries ` n/r `


def test_the_steps_chain_through_the_fixture() -> None:
    """Done-when 2: every decision has the row count before and after it."""
    _, stats = clean(_raw())

    assert [(step.rows_in, step.rows_out) for step in stats.steps] == [
        (9, 9),  # coerce dtypes
        (9, 4),  # exclude unlabelled or unlocated rows
        (4, 3),  # drop duplicated offence numbers
    ]


def test_the_dataset_doc_states_the_counts_the_stage_produces(
    cleaned_snapshot: tuple[pd.DataFrame, CleanStats],
) -> None:
    """§3.2 is the rule everyone quotes, and nothing else checks the numbers in it.

    Equality rather than containment: a count added to that section has to be one the stage
    produces, and a count the stage produces cannot quietly leave the section.
    """
    _, stats = cleaned_snapshot
    doc = (Path.cwd() / "docs" / "data" / "dataset.md").read_text()

    section = doc.split("### 3.2", 1)[1].split("### 3.3", 1)[0]
    stated = {
        int(match.replace(",", "")) for match in re.findall(r"\b\d{1,3}(?:,\d{3})+\b", section)
    }
    produced = {
        stats.exclusions.not_reported,
        stats.exclusions.no_location,
        stats.exclusions.removed,
        stats.exclusions.kept,
        stats.labels.vru_positive,
        stats.labels.bicycle_positive,
    }

    assert stated == produced, f"stated {sorted(stated)} vs produced {sorted(produced)}"
