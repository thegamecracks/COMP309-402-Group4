# Data exploration and findings

Status: **superseded 2026-12-06** — the course update dropped the written report, so nothing here is
graded or submitted (`../brief/assignment.md`). Kept as source material for topic 3, which an
iteration still probes: the field descriptions, the correlations, and the findings below answer it
without being recited from memory. Every number regenerates from `uv run comp309-predictor explore`
into `figures/exploration_stats.json` (C5), the tokens (A1, A3, A4, C1, C5) are defined in
`../brief/scope.md`, and the bracketed slots still name the file to insert if the prose is ever
assembled.

## 3.1 Source and tools

The dataset is the Toronto Police Service Traffic Collisions occurrence file (ASR-T-TBL-001),
downloaded from the TPS Open Data portal on 2026-11-25 and committed to the repository as a
gzip-compressed snapshot. It holds 841,092 rows and 23 columns, one row per reported collision,
with occurrence dates from 2014-01-01 to 2026-09-30. The final year is partial: the file ends on
September 30. TPS publishes the data under the Open Government Licence for Ontario and marks it
preliminary and unverified (A4). Each row is a reported occurrence, so unreported collisions are
absent from the file (A1).

The label follows from two participant flags: a collision is positive when BICYCLE or PEDESTRIAN
is YES, meaning it involved a cyclist or pedestrian, and negative when both are NO.

We explored the snapshot with Python 3.14, using pandas 3.1.1 for the data frames and
aggregations, matplotlib 3.11.2 and seaborn 0.13.2 for the figures, and scipy's chi-square
contingency test for the association measures. The whole exploration runs as the first stage of
our pipeline, `uv run comp309-predictor explore`, which regenerates every figure and statistic in
this section from the committed snapshot in about eight seconds (C5). Rates below are computed on
the modelling frame of 699,821 rows described in 3.3, because those are the rows the model will
see.

## 3.2 Fields: types, ranges and values

**[Table 1 here: `figures/field_table.md`, the full 23-column table; the excerpt image
`figures/field_table.png` is the slide version]**

Two columns identify rows: OBJECTID, unique across the file, and EVENT_UNIQUE_ID, TPS's offence
number, also unique. Neither enters the model.

Four columns carry the time of occurrence. OCC_YEAR spans 2014 to 2026, OCC_HOUR runs 0 to 23,
and OCC_MONTH and OCC_DOW hold the twelve English month names and seven day names with no
padding or spelling variants. OCC_DATE arrives as a string whose clock component is local
midnight stored as UTC, so we read time parts from the year, month, day and hour columns, which
are complete and mutually consistent, rather than parsing the date string. The parsing rule
itself is part of stage 2 (`clean`), recorded in `../data/cleaning.md`.

Location appears in three forms. DIVISION holds 17 values, 16 real divisions plus NSA. HOOD_158
and NEIGHBOURHOOD_158 hold 159 values, 158 neighbourhoods plus NSA. On rows with a location,
LAT_WGS84 spans 43.58649 to 43.85316 and LONG_WGS84 spans −79.63925 to −79.12204; TPS offsets
both to the nearest road intersection, so they describe an intersection area, never an address
(C1). The x and y columns repeat the same positions in a Web Mercator projection at finer
precision and are dropped to avoid counting the same location twice.

The remaining nine columns describe the collision itself. FATALITIES runs 0 to 4 and is nonzero
on 695 rows (0.08%). Three flags record the collision type (injury, fail to remain, property
damage) and five record who was involved (automobile, motorcycle, passenger, bicycle,
pedestrian), each YES, NO or N/R. All nine are recorded about the collision after it happened,
so none can be a feature under A3, where features must exist before the event being predicted.
The bicycle and pedestrian flags instead define the label.

Five columns therefore become the feature set: OCC_HOUR, OCC_DOW, OCC_MONTH, LAT_WGS84 and
LONG_WGS84. On the modelling frame their means are 13.56 for the hour, 43.7133 for latitude and
−79.3913 for longitude. Of the 699,821 kept collisions, 4.57% involved a vulnerable road user and
1.83% a cyclist; 13.7% involved an injury. Both label classes appear in every year of the file,
so the target is imbalanced but far from constant.

## 3.3 Missing data

Blank cells are rare: 32 in the whole file, all in the same four rows, where every flag column is
empty at once, so those rows carry neither label nor collision type.

The missing data that matters hides in placeholder values.

**[Figure 1 here: `figures/missingness.png`]**

N/R, "not reported", appears on 6,642 rows, 0.79% of the file. The missingness is informative:
N/R rows have an injury rate of 5.04% against 13.67% overall, so they differ from the rest of the
data, and labelling them negative would bias the target. NSA, "not specified area", appears on
136,730 rows, 16.26%. These are exactly the rows where both coordinates are 0.0, so the location
is missing in one stroke: 18,555 of them still carry a police division, but not one carries a
real coordinate pair. DIVISION itself is NSA on 118,175 rows, a subset of the same group.

We therefore exclude three groups before modelling: the 4 blank-flag rows, the 6,642 N/R rows,
and the 136,730 NSA rows. The groups overlap and total 141,271 rows, leaving 699,821. After the
exclusion every feature column is complete, so no feature is imputed anywhere in the pipeline.
Section 5 records the same decisions as cleaning rules with their row counts.

## 3.4 Correlation

Pearson correlation between the label and the numeric features is close to zero: +0.03 for
OCC_HOUR, −0.05 for LAT_WGS84, −0.01 for LONG_WGS84. FATALITIES correlates at +0.08, but it is an
outcome field and excluded under A3, so we record the number and do not use it. The near-zero
values mean there is no straight-line relationship to exploit. The hour effect, for instance, is
U-shaped, and a linear term would average away a curve that bottoms at 2.16% at 04:00 and peaks
at 7.01% at 21:00. This is the evidence behind treating hour, month and day of week as categories
in section 4.

For the categorical fields we use Cramér's V, which measures association between two categoricals
and runs from 0, independent, to 1, tied. Against the label:

| Field             | V     |
| ----------------- | ----- |
| NEIGHBOURHOOD_158 | 0.104 |
| DIVISION          | 0.080 |
| OCC_HOUR          | 0.048 |
| OCC_MONTH         | 0.037 |
| OCC_DOW           | 0.013 |

**[Figure 2 here: `figures/cramers_v.png`]**

With 699,821 rows every chi-square test returns a p-value close to zero, so we report the effect
sizes and read the magnitudes, not the significance. Location associates most strongly with the
label and day of week most weakly. Two other cells in Figure 2 are worth reading. Division and
neighbourhood associate at V = 0.915, so they are nearly the same variable and the division
carries no location information the coordinates lack. Hour and day of week associate at 0.076, so
weekday and weekend collision profiles differ by time of day, and the two features are not
redundant with each other.

All the associations are modest. Even the strongest field shifts the label only slightly, which
is consistent with the model scores in section 6: time and location change the odds that a
collision involves a vulnerable road user without determining them.

## 3.5 Findings

**[Figure 3 here: `figures/vru_by_hour.png`]**

The hour of day shows the clearest time pattern. The share of collisions involving a vulnerable
road user bottoms at 2.16% at 04:00, peaks at 7.01% at 21:00, and rises to 5.71% at 06:00 against
a base rate of 4.57%. Collisions in the small hours are almost entirely motor-vehicle-only, the
evening peak catches people out walking and cycling, and the 06:00 bump matches the morning
commute on foot and by bike.

By month the share runs from 3.04% in February to 5.41% in September and 5.37% in October,
tracking the season in which people walk and cycle in Toronto.

Day of week is nearly flat, 4.17% on Sundays against 4.91% on Wednesdays, the weakest of the
three time features.

**[Figure 4 here: `figures/collisions_by_year.png`]**

By year, counts fall from 64,214 in 2019 to 36,258 in 2020 and 35,621 in 2021 before recovering
to 58,520 in 2024, while the VRU share moves the other way: 3.51% in 2019, 5.01% in both 2020 and
2021, then around 4.7% since. During the pandemic years fewer collisions were reported and a
larger share of them involved vulnerable road users. Our split draws on every year, so both
regimes appear in train and test.

**[Figure 5 here: `figures/vru_by_neighbourhood.png`]**

Across the 156 neighbourhoods with at least 1,000 collisions, the share ranges from 1.75% in
Banbury-Don Mills (11,290 collisions) to 13.18% in Palmerston-Little Italy (2,647), a 7.5-fold
spread within one city. Dense, mixed-use central neighbourhoods sit at the top of the range and
car-oriented suburban ones at the bottom.

## 3.6 How to read these rates

The file counts collisions, not trips. No denominator says how many people cycled or walked in a
given neighbourhood or hour, so a high share means the collisions that occur there
disproportionately involve vulnerable road users, most plausibly because more people are walking
and cycling there. It cannot support a claim that a person is more likely to be hit in that place
(C1). Every rate in this section, and every claim the model makes later, describes the
composition of reported collisions (A1), and the report keeps to that wording throughout.
