# Exploration

Status: **stage 1 output** — produced by `uv run comp309-predictor explore`, gate G2 in
`../schedule.md`. Every number below is recorded in `figures/exploration_stats.json`, which the
stage regenerates from the committed snapshot alone; a hand-typed figure here is a bug (C5). The
first pass lives in `notebooks/01_exploration.ipynb`, which ships with the archive: `figures/` is
ignored by git, so the notebook's output is what carries these figures into the submission. The
stage stays the record every number traces to, and the notebook prints the same values from the
same definitions, with a guarded cell that compares them against `figures/exploration_stats.json`.

Rates are computed on the kept frame — ADR 0001's exclusion rule applied read-only (null or `N/R`
participant flags dropped, `NSA` neighbourhoods dropped), leaving 699,821 of 841,092 rows with
31,962 VRU positives (4.57%) and 12,787 `BICYCLE` positives (1.83%). Writing the cleaned file is
stage 2's job, and it is done: `cleaning.md` records what each decision moved. The rows describe
reported occurrences only (A1).

## Tools

pandas 3.1.1 (frames and groupby), matplotlib 3.11.2 and seaborn 0.13.2 (figures), scipy's
`chi2_contingency` (Cramér's V), and pydantic (the stats document written to
`figures/exploration_stats.json`) — all declared by `comp309-predictor`
(`packages/predictor/pyproject.toml`). Python 3.14 under the uv workspace. The stage runs in
about 8 seconds and is byte-stable across reruns.

## Columns

`../data/dataset.md` §3.1 is the authoritative schema table — descriptions, dtypes, observed
ranges, null counts — re-verified by `scripts/verify_adr_0001.py`. The stage additionally writes
`figures/field_table.md` (all 23 columns with role, values, nulls, and placeholder counts) and
`figures/field_table.png` (a slide-sized excerpt: the five features, the two label inputs, and
the exploration-only neighbourhood field). Roles cite A3 where it applies: the outcome flags
(`INJURY_COLLISIONS`, `FTR_COLLISIONS`, `PD_COLLISIONS`, `FATALITIES`), the participant flags, and
the label inputs are not features.

Numeric means on the kept frame: `OCC_HOUR` 13.56, `LAT_WGS84` 43.7133, `LONG_WGS84` −79.3913.

## Missing-data analysis

True nulls are a rounding error: 32 cells in 4 rows, all nine flag columns blank together, so
those rows carry neither label nor collision type. The unusable mass is sentinels, and they are
not missing at random:

- **`N/R` participant flags** on 6,642 rows (0.79% of the file). Their injury rate is 5.04%
  against 13.67% overall, so `N/R` is not a random sample of collisions — folding it into the
  negative class would bias the label, which is why ADR 0001 drops it instead.
- **`NSA` neighbourhood** on 136,730 rows (16.26%). These are _exactly_ the coordinate-zero rows:
  not one `NSA` row carries real coordinates, and the `x`/`y` projections hold ~1e-9 noise rather
  than an exact zero on the same rows. Filtering on the neighbourhood is the correct test;
  filtering on coordinates would also work here but is the wrong habit (dataset.md §3.6).
- 18,555 `NSA` rows still carry a real division, and 118,175 rows carry `DIVISION = NSA` — a
  strict subset of the unlocated rows. Location is missing in one stroke, not field by field.

`figures/missingness.png` shows all 23 columns as stacked shares of null / `N/R` / placeholder
rows. No feature is imputed: after the exclusion rule, time and coordinates are complete
(ADR 0001, criterion 4).

## Correlation

Two methods, because the columns are two kinds of thing.

**Numeric fields, through `DataFrame.corr()`** — the course's call, Pearson by default. The heatmap
is `figures/numeric_corr.png`; these are the same numbers:

|                | hour   | year   | latitude | longitude | fatalities | VRU label |
| -------------- | ------ | ------ | -------- | --------- | ---------- | --------- |
| **hour**       | +1.000 | +0.011 | +0.036   | +0.055    | -0.003     | +0.026    |
| **year**       | +0.011 | +1.000 | -0.006   | +0.008    | -0.002     | -0.002    |
| **latitude**   | +0.036 | -0.006 | +1.000   | +0.442    | +0.000     | -0.054    |
| **longitude**  | +0.055 | +0.008 | +0.442   | +1.000    | +0.001     | -0.006    |
| **fatalities** | -0.003 | -0.002 | +0.000   | +0.001    | +1.000     | +0.082    |
| **VRU label**  | +0.026 | -0.002 | -0.054   | -0.006    | +0.082     | +1.000    |

Read down the `VRU label` column: nothing exceeds 0.083 in absolute value, so no numeric field
carries the label linearly. `FATALITIES` is the largest at +0.082 and is dismissed rather than used,
being an outcome field excluded under A3. The only sizeable cell is `latitude` against `longitude`
at +0.442, which is the shape of the city rather than redundancy between two features. This is the
evidence that the time fields need categorical treatment and the coordinates a spatial one, and it
is the input to the encoding decision in #10.

**Categorical fields, through Cramér's V.** `corr()` cannot answer this part: with 24 hour levels
and 7 day levels, every pairwise one-hot correlation is bounded far below 1, so a correlation matrix
of dummies would understate each relationship rather than measure it. Cramér's V is the categorical
counterpart, 0 for independent and 1 for tied, plain and uncorrected; with n = 699,821 every χ²
p-value is effectively zero, so magnitude is the story:

| Field               | V     |
| ------------------- | ----- |
| `NEIGHBOURHOOD_158` | 0.104 |
| `DIVISION`          | 0.080 |
| `OCC_HOUR`          | 0.048 |
| `OCC_MONTH`         | 0.037 |
| `OCC_DOW`           | 0.013 |

The full 6×6 matrix is `figures/cramers_v.png`. Two cells matter beyond the label column:

- **`DIVISION` × `NEIGHBOURHOOD_158` V = 0.915** — the two geographies are nearly the same
  variable. Division carries no location signal the coordinates do not already have, which
  supports ADR 0003 leaving it out of the feature set.
- **`OCC_HOUR` × `OCC_DOW` V = 0.076** — the hour-of-day profile differs between weekdays and
  weekends, so the two features are not redundant with each other.

Pairwise scatter plots were considered and rejected: four of the five features are categorical,
so a pairs plot renders as stripes. The V matrix carries the same associations quantitatively.

## Distributions

- **Hour — U-shaped, not linear** (`figures/vru_by_hour.png`): VRU share bottoms at 2.16% at
  04:00, peaks at 7.01% at 21:00, with a morning-commute bump of 5.71% at 06:00 against a 4.57%
  base rate. `dataset.md` §3.5's "the hour effect is not linear" is measured here; it is the
  argument for one-hot or cyclic encoding over a raw numeric hour in #10.
- **Month — seasonal** (`figures/vru_by_month.png`): 3.04% in February rising to a 5.41% peak
  in September (5.37% in October), roughly tracking the cycling and walking season.
- **Day of week — flat**: 4.17% (Sunday) to 4.91% (Wednesday). The weakest time feature; V
  confirms it at 0.013. No figure — the numbers are the whole story.
- **Year — a dip and a composition shift** (`figures/collisions_by_year.png`): counts fall from
  64,214 (2019) to 36,258 (2020) and 35,621 (2021) before recovering to 58,520 (2024); 2026 ends
  at 42,672 because the snapshot stops at 2026-09-30. The VRU share does not follow the counts:
  it declines from 5.28% (2014) to 3.51% (2019), jumps to 5.01% in both 2020 and 2021, then
  settles around 4.7%. Fewer collisions were reported in the pandemic years, and a larger share
  of them involved vulnerable road users — the file contains both regimes, and ADR 0004's
  stratified split keeps both in train and test, so the comparison is not a year effect.
- **Neighbourhood — the strongest spread** (`figures/vru_by_neighbourhood.png`): across the 156
  neighbourhoods with at least 1,000 collisions, VRU share runs from 1.75% (Banbury-Don Mills,
  11,290 collisions) to 13.18% (Palmerston-Little Italy, 2,647) — 7.5× the bottom, in the same
  city. Location figures stay at neighbourhood level (C1): no intersection-node scatter is drawn.

## Figure inventory

| File                               | Shows                                             | Used by        |
| ---------------------------------- | ------------------------------------------------- | -------------- |
| `figures/field_table.md`           | all 23 columns: role, values, nulls, placeholders | topic 3        |
| `figures/field_table.png`          | field-table excerpt: features, label inputs       | topic 3        |
| `figures/missingness.png`          | null / N/R / placeholder share per column         | topic 3        |
| `figures/numeric_corr.png`         | `corr()` heatmap of the numeric fields and label  | topic 3        |
| `figures/cramers_v.png`            | 6×6 Cramér's V heatmap                            | topics 3 and 4 |
| `figures/vru_by_hour.png`          | counts and VRU rate per hour                      | topic 3        |
| `figures/vru_by_month.png`         | counts and VRU rate per month                     | topic 3        |
| `figures/collisions_by_year.png`   | counts per year with VRU-rate line                | topic 3        |
| `figures/vru_by_neighbourhood.png` | bottom and top ten neighbourhoods by VRU share    | topic 3        |
| `figures/exploration_stats.json`   | every number above, machine-readable              | C5 guard       |

The topic numbers are the six in `../brief/assignment.md`. Re-running the stage regenerates
every file byte-identically from `data/raw/`.
