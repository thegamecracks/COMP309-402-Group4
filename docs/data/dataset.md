# Dataset

Status: **selected** — Traffic Collisions (ASR-T-TBL-001), label "vulnerable road user", accepted
2026-11-25 in `../adr/0001-dataset-selection.md`. Sections 1 and 2 hold for any TPS open dataset;
section 3 is this dataset's record.

## 1. Acquisition

Downloadable files live on the TPS Open Data site, <https://data.tps.ca/pages/open-data>, not on
the crime dashboards. The dashboards at <https://www.tps.ca/data-maps/data-analytics/> — including
per-offence pages such as `/auto-theft/` — only visualize the data and serve no CSV; treat them as
the way to browse a candidate, never as the source of a file.

Only `www.tps.ca` sits behind Cloudflare, so automated fetching there fails; the Open Data site
answers plain HTTP requests, so a download may be scripted. Either way, a group member commits the
result:

1. Find the dataset on <https://data.tps.ca/pages/open-data>. Each crime dashboard has a
   counterpart dataset page there (Auto Theft, Bicycle Thefts, Break and Enter, and so on).
2. Use the dataset page's **Download** option and take the CSV, plus the file the page links as
   **Download Documentation** — that file is the authoritative source for column descriptions.
3. Commit both to `data/raw/`, alongside a `data/raw/SOURCE.md` recording the dataset name,
   dataset page URL, download date, and the licence or attribution TPS asks for (the Open
   Government Licence – Ontario).
4. Never edit a file in `data/raw/`; cleaning writes to `data/processed/`.

The committed snapshot is deliberate: it makes the pipeline reproducible on every machine and
keeps the demo working from the committed snapshot. Our snapshot stores the CSV gzipped (`gzip -9 -n`, byte-identical
content) because the plain file exceeds GitHub's 100 MiB limit; the hash of both forms and the
reasoning are in `data/raw/SOURCE.md`. Loaders glob `*.csv*`, so the compression is invisible to
them.

## 2. Caveats that apply to every TPS occurrence dataset

- **Location is offset** to the nearest road-intersection node to protect privacy. Treat
  coordinates as neighbourhood-level; C1 in `../brief/scope.md` governs what may be claimed.
- **The data is preliminary and unverified** — supplied by reporting parties, not confirmed by
  investigation (A4).
- **No personal information** is released under MFIPPA, and we introduce none (C2).
- Records describe _reported_ occurrences only (A1).

## 3. Traffic Collisions (ASR-T-TBL-001)

Files: `data/raw/Traffic_Collisions_Open_Data_8128730402587031536.csv.gz` (841,092 rows × 23
columns) and `data/raw/PSDP_Open_Data_Documentation_2026-11-10.pdf` (pp. 17–19). Column
descriptions below are the PDF's, quoted or paraphrased; observed values are measured by
`scripts/verify_adr_0001.py`.

### 3.1 Schema

`dtype` is what pandas 3 reads without hints. "Nulls" counts empty cells; a sentinel value such as
`N/R` is not a null and is called out separately.

| #   | Column              | dtype   | Observed values / range                                   | Nulls | Description and notes                                                                                                                                                                                                                                                                                             |
| --- | ------------------- | ------- | --------------------------------------------------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | `OBJECTID`          | int64   | 1–841,092, unique                                         | 0     | Portal row identifier, not in the PDF's field list. Stable only for this snapshot.                                                                                                                                                                                                                                |
| 2   | `EVENT_UNIQUE_ID`   | str     | 841,092 distinct; `GO-` + digits, 2 rows lower-case `go-` | 0     | PDF: "Offence Number". Natural key. Compare case-insensitively; the 2 lower-case rows are 2019 and 2025 offences.                                                                                                                                                                                                 |
| 3   | `OCC_DATE`          | str     | 2014-01-01 – 2026-09-30                                   | 0     | PDF: "Date Collision Occurred (time is displayed in UTC format when downloaded as a CSV)". The time component is always `04:00:00` under daylight time and `05:00:00` otherwise — local midnight rendered in UTC, not a real time of day. Date part agrees with `OCC_YEAR`/`OCC_MONTH`/`OCC_DOW` on 100% of rows. |
| 4   | `OCC_MONTH`         | str     | 12 English month names                                    | 0     | Month of occurrence. No padding or whitespace.                                                                                                                                                                                                                                                                    |
| 5   | `OCC_DOW`           | str     | 7 English day names                                       | 0     | Day of week of occurrence.                                                                                                                                                                                                                                                                                        |
| 6   | `OCC_YEAR`          | int64   | 2014–2026                                                 | 0     | 2026 is partial (ends 2026-09-30).                                                                                                                                                                                                                                                                                |
| 7   | `OCC_HOUR`          | int64   | 0–23                                                      | 0     | Hour of occurrence, local time. The only usable source of time of day.                                                                                                                                                                                                                                            |
| 8   | `DIVISION`          | str     | `D11`…`D55`, `NSA`                                        | 0     | Police division of occurrence. 16 real divisions; `NSA` on 118,175 rows (a subset of the unlocated rows below).                                                                                                                                                                                                   |
| 9   | `FATALITIES`        | int64   | 0–4                                                       | 0     | PDF: "Number of Person's Killed associated with the Collision". Non-zero on 695 rows (0.08%).                                                                                                                                                                                                                     |
| 10  | `INJURY_COLLISIONS` | str     | `YES`, `NO`                                               | 4     | PDF: "Indicates whether a Collision had an associated Injury". 13.7% `YES`.                                                                                                                                                                                                                                       |
| 11  | `FTR_COLLISIONS`    | str     | `YES`, `NO`                                               | 4     | PDF: "…associated to Fail to Remain". 17.4% `YES`.                                                                                                                                                                                                                                                                |
| 12  | `PD_COLLISIONS`     | str     | `YES`, `NO`                                               | 4     | PDF: "…associated to Property Damage". 70.9% `YES`.                                                                                                                                                                                                                                                               |
| 13  | `HOOD_158`          | str     | `001`–`158` zero-padded, `NSA`                            | 0     | PDF: "Identifier of Neighbourhood". 159 values: 158 hoods + `NSA`.                                                                                                                                                                                                                                                |
| 14  | `NEIGHBOURHOOD_158` | str     | `Name (code)`, `NSA`                                      | 0     | PDF: "Name of Neighbourhood where Collision Occurred". 159 values, one per `HOOD_158`.                                                                                                                                                                                                                            |
| 15  | `LONG_WGS84`        | float64 | −79.6392 – 0.0                                            | 0     | PDF: "Longitude Coordinate (Offset to nearest intersection)". Exactly `0.0` on the 136,730 unlocated rows.                                                                                                                                                                                                        |
| 16  | `LAT_WGS84`         | float64 | 0.0 – 43.8532                                             | 0     | PDF: same offset caveat. Exactly `0.0` on the same rows.                                                                                                                                                                                                                                                          |
| 17  | `AUTOMOBILE`        | str     | `YES`, `NO`, `N/R`                                        | 4     | PDF: "…involved a person in an automobile". `N/R` = not reported.                                                                                                                                                                                                                                                 |
| 18  | `MOTORCYCLE`        | str     | `YES`, `NO`, `N/R`                                        | 4     | PDF: "…involved a person in a motorcycle".                                                                                                                                                                                                                                                                        |
| 19  | `PASSENGER`         | str     | `YES`, `NO`, `N/R`                                        | 4     | PDF: "…involved a passenger in a motor vehicle".                                                                                                                                                                                                                                                                  |
| 20  | `BICYCLE`           | str     | `YES`, `NO`, `N/R`                                        | 4     | PDF: "…involved a cyclist". Label input. 13,658 `YES`.                                                                                                                                                                                                                                                            |
| 21  | `PEDESTRIAN`        | str     | `YES`, `NO`, `N/R`                                        | 4     | PDF: "…involved a pedestrian". Label input. 20,931 `YES`.                                                                                                                                                                                                                                                         |
| 22  | `x`                 | float64 | −8,865,400 – 0.0                                          | 0     | Web Mercator easting (EPSG:3857), same location as `LONG_WGS84` at finer precision. `0` on the unlocated rows. Not a feature.                                                                                                                                                                                     |
| 23  | `y`                 | float64 | 0.0 – 5,442,747                                           | 0     | Web Mercator northing, pairs with `x`. `0` on the unlocated rows. Not a feature.                                                                                                                                                                                                                                  |

The four nulls in rows 10–12 and 17–21 are the same four rows: every one of those columns is
blank together, so those rows carry neither a label nor a collision type.

### 3.2 Label — vulnerable road user

The rule, exactly as accepted in ADR 0001:

1. Drop rows where any of `AUTOMOBILE`, `MOTORCYCLE`, `PASSENGER`, `BICYCLE`, `PEDESTRIAN` is null
   (4 rows) or `N/R` (6,642 rows). `N/R` is not missing at random — its injury rate is 5.0%
   against 13.7% overall — so it cannot be folded into the negative class.
2. Drop rows whose neighbourhood is `NSA` (136,730 rows, 16.3%): no location, with both
   coordinates exactly `0.0` — a point the model could never legitimately receive.
3. The exclusions overlap; 141,271 rows drop in total, leaving **699,821**.

On the kept rows, positive means `BICYCLE = 'YES'` **or** `PEDESTRIAN = 'YES'`; negative means
both are `'NO'`. There is no third value left after step 1.

- **VRU:** 31,962 positive / 699,821 = **4.57%**.
- **Secondary label `BICYCLE` alone:** 12,787 / 699,821 = **1.83%**. Modelled alongside VRU, not
  part of the API's primary contract.
- Every kept row has at least one participant `YES` (zero all-`NO` rows in the file), so the
  negative class is motor-vehicle-occupant collisions, not "collisions with nobody in them".
- Both classes are populated in every year 2014–2026; no year is single-class.

Imbalance handling is G2's decision (`../build/modeling.md`); the label rule itself is fixed here.
Stage 2 applies the rule and writes the cleaned frame; `cleaning.md` records what each decision
moved.

### 3.3 Identifiers and duplicates

`OBJECTID` is unique across 841,092 rows. `EVENT_UNIQUE_ID` is also unique. No row is a duplicate
of another on the 22 columns other than `OBJECTID`, so there is no natural-key collision to
resolve. `OBJECTID` is snapshot-local and must not travel into features or outputs.

### 3.4 Date fields

- One occurrence date only: `OCC_DATE`, 2014-01-01 to 2026-09-30. There is no report date in this
  file, so "report lag" cannot be derived and no post-occurrence date can leak in.
- **dtype trap:** `OCC_DATE` arrives as a string in `M/D/YYYY h:mm:ss AM/PM` order. Parsing needs
  an explicit format (`%m/%d/%Y %I:%M:%S %p`); a bare `pd.to_datetime` on a mixed-format column
  will guess.
- **Timezone trap:** the PDF says CSV times are UTC, and they are: the clock component is always
  local midnight expressed as UTC (`04:00` under daylight time, `05:00` otherwise). Reading the
  hour off `OCC_DATE` therefore returns 4 or 5 for every row. Time of day comes from `OCC_HOUR`.
- `OCC_YEAR`, `OCC_MONTH`, `OCC_DOW` and `OCC_HOUR` are complete and mutually consistent with
  `OCC_DATE`'s calendar date, so features are taken from them rather than re-derived from the
  string.

### 3.5 Categorical buckets

| Column              | Cardinality | Unknown bucket       | Action                                                             |
| ------------------- | ----------- | -------------------- | ------------------------------------------------------------------ |
| `OCC_MONTH`         | 12          | none                 | one-hot (or ordinal), complete                                     |
| `OCC_DOW`           | 7           | none                 | one-hot, complete                                                  |
| `OCC_HOUR`          | 24          | none                 | treat as categorical; the effect is not linear                     |
| `DIVISION`          | 17          | `NSA` (118,175 rows) | unused feature; `NSA` rows already dropped by the location rule    |
| `HOOD_158`          | 159         | `NSA` (136,730 rows) | numeric id, unused as a feature                                    |
| `NEIGHBOURHOOD_158` | 159         | `NSA` (136,730 rows) | unused as a model feature; the model takes the coordinates in §3.6 |

The encodings in the Action column are `ColumnTransformer` steps inside the model's `Pipeline`
(`../build/pipeline.md`); this table records the choice, not where it runs.

After cleaning there are 158 neighbourhoods, 156 of them with ≥1,000 collisions. They are used for
exploration, the descriptive figures, and the ablation baseline — not as model inputs — so the API
enumerates none of them (ADR 0003).

### 3.6 Numeric outliers

- `FATALITIES` is 0 on 99.92% of rows and 4 at most; the non-zero values are genuine and far too
  rare to be a label (695 rows, 0.08%). No cost or damage-value field exists, so no currency
  outlier problem.
- Coordinates are exactly `0.0` on unlocated rows — a sentinel, not a location off the coast of
  Ghana. Filtering on `NEIGHBOURHOOD_158 = 'NSA'` removes them; filtering on coordinates would be
  the wrong test.
- `x`/`y` duplicate `LONG_WGS84`/`LAT_WGS84` in a different projection. Keeping both invites
  double-counting, so the model takes `LAT_WGS84` and `LONG_WGS84` and drops `x`/`y`.
- **The coordinates are the location feature** (ADR 0003). After cleaning they span 43.58649 to
  43.85316 north and −79.63925 to −79.12204 east, in 18,632 distinct pairs — the offset
  road-intersection nodes, which is finer than a neighbourhood and is what a client can supply by
  clicking a map. A pair can straddle two neighbourhoods, so the coordinates are not a hood
  lookup in disguise. `../adr/0003-coordinate-features.md` records the measurement and the
  interpolation caveat that comes with them.

### 3.7 Leakage candidates

These are recorded only after the collision is known and are excluded from the feature set under
A3:

- `INJURY_COLLISIONS`, `FTR_COLLISIONS`, `PD_COLLISIONS`, `FATALITIES` — outcomes of the same
  event. They were the label candidates ADR 0001 rejected.
- `BICYCLE`, `PEDESTRIAN` — the label itself.
- `AUTOMOBILE`, `MOTORCYCLE`, `PASSENGER` — participant flags, measured at the same moment as the
  label; `PASSENGER = 'YES'` alone nearly determines a negative.

The feature set is `OCC_HOUR`, `OCC_DOW`, `OCC_MONTH`, `LAT_WGS84`, `LONG_WGS84` and nothing else.
All five are known before a collision and all five can be supplied by a client, so A3 holds
without an exclusion list at prediction time.

### 3.8 Split

Stratified, not temporal: `StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)`
holds out 10% of the cleaned rows and keeps the VRU share in both partitions. The split is fixed
here and locked when stage 4 writes `train.*` and `test.*` (`../build/pipeline.md`); stage 4's
`split_stats.json` carries the exact counts rather than this page. It happens before any learned
transform: the Pipeline's encoder, scaler, and any resampler are fitted on the training partition
only. [ADR 0004](../adr/0004-stratified-split-and-model-matrix.md) records why the temporal
holdout was dropped.
