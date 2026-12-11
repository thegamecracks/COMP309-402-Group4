# Cleaning

Status: **stage 2 implemented** — `uv run comp309-predictor clean` reads the committed snapshot
and writes `data/processed/clean.csv.gz` plus `data/processed/clean_stats.json`. This page records
what the stage decided and how many rows each decision moved, so the modelling topic an iteration
asks about cites a figure rather than a description. The schema and the label rule are
`dataset.md`'s; nothing here re-derives them.

`data/raw/` is never edited. Both artifacts are ignored by git and rebuilt from the snapshot
(`../build/pipeline.md`), and the counts below are checked against the stage in
`packages/predictor/tests/test_clean.py`.

Every analysis call here is one the course uses: `to_datetime` for the occurrence date, `astype` for
the dtypes, `duplicated` for the offence-number check, `isin` for the placeholder tokens, `drop` for
the columns, and `groupby` wherever a count is taken. Nothing statistical is bespoke; the validation
models and the gzip writer are plumbing, and the one deliberate extension in the project lives in
stage 1, where Cramér's V is labelled as such.

## The decisions, in order

Each decision is recorded with the row count before and after it, so the chain from the snapshot
to the modelling frame is read rather than inferred.

| Step                                 | Rows in | Rows out |
| ------------------------------------ | ------- | -------- |
| coerce dtypes                        | 841,092 | 841,092  |
| exclude unlabelled or unlocated rows | 841,092 | 699,821  |
| drop duplicated offence numbers      | 699,821 | 699,821  |

Coercion changes the values, not the count: the occurrence date is parsed from its string with the
format `dataset.md` §3.4 documents, the integer and coordinate columns get their dtypes, and the
placeholder spellings are settled to one form. The clock the date arrived with is discarded,
because it is local midnight rendered in UTC, always `04:00` or `05:00`.

The exclusion rule runs **before** the duplicate check on purpose. Deduplicating first would keep
whichever row arrived first, so an unusable first row would beat a usable second one and the frame
would lose a labelled collision without anything saying so.

## Row decisions

| Decision                                                 | Rows    |
| -------------------------------------------------------- | ------- |
| Rows in the snapshot                                     | 841,092 |
| Dropped: blank participant flags                         | 4       |
| Dropped: a participant flag is `N/R`                     | 6,642   |
| Dropped: neighbourhood is `NSA`, so there is no location | 136,730 |
| Dropped by more than one reason at once                  | 2,105   |
| Dropped in total                                         | 141,271 |
| **Surviving the rule**                                   | 699,821 |
| Duplicate offence numbers removed after the rule         | 0       |
| Placeholder spellings rewritten                          | 0       |
| **Written**                                              | 699,821 |

The three reasons overlap, so the drops do not add up: 143,376 rows match at least one reason and
141,271 of them are distinct. `N/R` is not missing at random (its injury rate is 5.0% against
13.7% overall), which is why it cannot be folded into the negative class. `NSA` rows are the
unlocated ones, where both coordinates are exactly `0.0`, a point the model could never
legitimately receive. Filtering on the coordinates instead of the neighbourhood would be the wrong
test, so the rule uses the neighbourhood (`dataset.md` §3.6).

No duplicate offence numbers exist in this snapshot and no spelling needed rewriting, so the last
two rows are zero. Both are still counted rather than assumed: A4 asks for a dirty value to be on
the record, not corrected quietly, and the counter is what makes a correction visible.

## Labels

| Label     | Positive | Share |
| --------- | -------- | ----- |
| `VRU`     | 31,962   | 4.57% |
| `BICYCLE` | 12,787   | 1.83% |

`VRU` is 1 when a cyclist or pedestrian was involved. `BICYCLE` is the secondary label of
`dataset.md` §3.2, modelled beside the primary one and never part of the API's contract. Every
kept row has at least one participant flag set to `YES`, so the negative class is
motor-vehicle-occupant collisions rather than collisions with nobody in them.

## Columns the cleaned file does not carry

Thirteen of the snapshot's twenty-three columns leave here, leaving ten plus the two labels.

| Column                                  | Reason                                                |
| --------------------------------------- | ----------------------------------------------------- |
| `FATALITIES`                            | A3: describes the outcome of the collision            |
| `INJURY_COLLISIONS`                     | A3: describes the outcome of the collision            |
| `FTR_COLLISIONS`                        | A3: describes the outcome of the collision            |
| `PD_COLLISIONS`                         | A3: describes the outcome of the collision            |
| `AUTOMOBILE`, `MOTORCYCLE`, `PASSENGER` | A3: participant flags, measured at the same moment    |
| `BICYCLE`, `PEDESTRIAN`                 | A3: the label itself; the derived labels replace them |
| `OBJECTID`                              | a portal row id, stable only for this snapshot        |
| `x`, `y`                                | duplicate `LONG_WGS84`/`LAT_WGS84` in EPSG:3857       |
| `HOOD_158`                              | the numeric id of `NEIGHBOURHOOD_158`                 |

`EVENT_UNIQUE_ID` stays as the row key so a figure can be traced back to a row; it is not a
feature. `OCC_DATE` stays as a parsed date, though only its date part, as above.

The five participant flags leave in the label derivation rather than after it, so no frame ever
holds a raw `BICYCLE` beside the derived label of the same name
([ADR 0009](../adr/0009-name-the-cyclist-label-bicycle.md)). The stage still records each flag as
a dropped column, and it counts them before the derivation runs.

## Checks the stage makes on itself

- **The date agrees with its columns.** The parsed date is compared against `OCC_YEAR`,
  `OCC_MONTH`, and `OCC_DOW` on every row of the snapshot: 0 disagreements, as `dataset.md` §3.4
  claims.
- **No placeholder reaches the cleaned file.** After the exclusions, 0 rows still carry `N/R` or
  `NSA`. Encoding a placeholder as its own category is right when the missing value sits on a
  feature and the label is still known, which is what issue #9 asks for. Neither placeholder
  qualifies: `N/R` sits on the participant flags the label is derived from, so those 6,642 rows
  have no label to learn from, and `NSA` is the location itself, at coordinates `0.0`. The stage
  settles the spelling so no comparison can miss it, then proves nothing survives, instead of
  inventing a label for a row whose cyclist status was never recorded.
- **No row vanishes unrecorded.** The stats document refuses to build unless the steps chain, the
  cleaned row count follows from the steps, the column count follows from the drops plus the two
  labels, the reason counts minus their overlap equal the removed rows, and a bicycle positive
  never exceeds a VRU positive.
- **The file is stable.** A rerun writes byte-identical output: gzip records a fixed mtime and no
  embedded filename, the way `data/raw/` was compressed (`dataset.md` §1).

## Reproducing it

```sh
uv run comp309-predictor clean      # one stage
uv run comp309-predictor --all      # the chain, in registry order
```

Location handling stays neighbourhood-level throughout (C1), and every figure that reaches an
iteration answer comes from a stage rather than a notebook cell (C5).
