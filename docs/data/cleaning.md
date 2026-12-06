# Cleaning

Status: **stage 2 implemented** — `uv run comp309-predictor clean` reads the committed snapshot
and writes `data/processed/clean.csv.gz` plus `data/processed/clean_stats.json`. This page records
what the stage decided and how many rows each decision moved, so the modelling topic an iteration
asks about cites a figure rather than a description. The schema and the label rule are
`dataset.md`'s; nothing here re-derives them.

`data/raw/` is never edited. Both artifacts are ignored by git and rebuilt from the snapshot
(`build/pipeline.md`), and the counts below are asserted against the stage in
`packages/predictor/tests/test_clean.py`.

## What it does

1. Coerce dtypes with `CollisionCleaner`, the same stateless step the fitted `Pipeline` carries.
2. Drop rows repeating an offence number, compared case-insensitively (`dataset.md` §3.3).
3. Apply ADR 0001's exclusion rule and derive both labels (`dataset.md` §3.2).
4. Drop the columns `A3` excludes, plus identifiers and duplicate projections.
5. Write the frame, and the counts beside it.

Steps 2 and 3 are imported from `comp309.predictor.label`, which stage 1 also reads. A second
copy of the rule in this stage would eventually disagree with the one the exploration figures were
computed on.

## Row decisions

| Decision                                                   | Rows    |
| ---------------------------------------------------------- | ------- |
| Rows in the snapshot                                       | 841,092 |
| Duplicate offence numbers removed                          | 0       |
| Dropped: blank participant flags                           | 4       |
| Dropped: a participant flag is `N/R`                       | 6,642   |
| Dropped: neighbourhood is `NSA`, so there is no location    | 136,730 |
| Dropped by more than one reason at once                    | 2,105   |
| Dropped in total                                           | 141,271 |
| **Kept**                                                   | 699,821 |

The three reasons overlap, so the drops do not add up: 143,376 rows match at least one reason and
141,271 of them are distinct. `N/R` is not missing at random (its injury rate is 5.0% against
13.7% overall), which is why it cannot be folded into the negative class. `NSA` rows are the
unlocated ones, where both coordinates are exactly `0.0` — a point the model could never
legitimately receive. Filtering on the coordinates instead of the neighbourhood would be the
wrong test, so the rule uses the neighbourhood (`dataset.md` §3.6).

## Labels

| Label                     | Positive | Share  |
| ------------------------- | -------- | ------ |
| `VRU`                     | 31,962   | 4.57%  |
| `BICYCLE_LABEL`           | 12,787   | 1.83%  |

`VRU` is 1 when a cyclist or pedestrian was involved. `BICYCLE_LABEL` is the secondary label of
`dataset.md` §3.2, modelled beside the primary one and never part of the API's contract. Every
kept row has at least one participant flag set to `YES`, so the negative class is
motor-vehicle-occupant collisions rather than collisions with nobody in them.

## Columns the cleaned file does not carry

Thirteen of the snapshot's twenty-three columns leave here, leaving ten plus the two labels.

| Column                                              | Reason                                                 |
| --------------------------------------------------- | ------------------------------------------------------ |
| `FATALITIES`                                        | A3: describes the outcome of the collision              |
| `INJURY_COLLISIONS`                                 | A3: describes the outcome of the collision              |
| `FTR_COLLISIONS`                                    | A3: describes the outcome of the collision              |
| `PD_COLLISIONS`                                     | A3: describes the outcome of the collision              |
| `AUTOMOBILE`, `MOTORCYCLE`, `PASSENGER`             | A3: participant flags, measured at the same moment      |
| `BICYCLE`, `PEDESTRIAN`                             | A3: the label itself; the derived labels replace them   |
| `OBJECTID`                                          | a portal row id, stable only for this snapshot          |
| `x`, `y`                                            | duplicate `LONG_WGS84`/`LAT_WGS84` in EPSG:3857         |
| `HOOD_158`                                          | the numeric id of `NEIGHBOURHOOD_158`                   |

`EVENT_UNIQUE_ID` stays as the row key so a figure can be traced back to a row; it is not a
feature. `OCC_DATE` stays as a parsed date, though the clock it arrived with is discarded: it is
local midnight rendered in UTC, always `04:00` or `05:00`, and `OCC_HOUR` is the only usable
source of time of day (`dataset.md` §3.4).

## Checks the stage makes on itself

- **The date agrees with its columns.** The parsed date is compared against `OCC_YEAR`,
  `OCC_MONTH`, and `OCC_DOW` on every row: 0 disagreements, as `dataset.md` §3.4 claims.
- **No placeholder reaches the cleaned file.** After the exclusions, 0 rows still carry `N/R` or
  `NSA`. Sentinel spellings are canonicalised before the rule runs, so ` n/r ` counts as `N/R`.
- **No row vanishes unrecorded.** The stats document refuses to build unless the cleaned row count
  follows from the raw count, the duplicates, and the exclusions, and unless the column count
  follows from the drops plus the two labels.
- **The file is stable.** A rerun writes byte-identical output: gzip records a fixed mtime and no
  embedded filename, the way `data/raw/` was compressed (`dataset.md` §1).

## Reproducing it

```sh
uv run comp309-predictor clean      # one stage
uv run comp309-predictor --all      # the chain, in registry order
```

Location handling stays neighbourhood-level throughout (C1), and every figure that reaches an
iteration answer comes from a stage rather than a notebook cell (C5).
