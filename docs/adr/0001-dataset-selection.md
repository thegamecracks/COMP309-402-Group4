# Dataset selection

**Status: accepted 2026-11-25.** Accepted by the group on 2026-11-25; the label rule is written
into `../data/dataset.md` §3, and every figure below is re-derived from the committed snapshot by
`../../scripts/verify_adr_0001.py` rather than typed by hand. **Superseded in part by
[ADR 0003](0003-coordinate-features.md)** (2026-11-26): its feature set replaces `NEIGHBOURHOOD_158`
with the offset coordinates, so its model and ablation figures describe a feature set that no
longer ships. **Superseded in part by [ADR 0004](0004-stratified-split-and-model-matrix.md)**
(2026-12-09): its stratified split replaces the temporal holdout below, so the evaluation figures
are the evidence this decision was accepted on rather than the current protocol. The dataset, the
label rule, and the exclusions below still stand and are still verified. Revised against the two
downloaded files; the first draft settled criteria 1–4 from the Open Data pages rather than from
data, and two of its claims did not survive contact with the files.

The assignment's PDF names bicycle thefts, while the professor allows any dataset from the Crime
Reporting Dashboards on <https://www.tps.ca/data-maps/data-analytics/>. Those dashboards are
visualization only and carry no CSV; the files behind them are published on the TPS Open Data
site, <https://data.tps.ca/pages/open-data>. We take the professor's latitude but keep the
deliverable shape the PDF implies: a categorical label that a police analyst and a member of the
public can each act on. We choose **Traffic Collisions**, and predict whether a collision involved
a **vulnerable road user**.

## Decision

- **Dataset.** Traffic Collisions (ASR-T-TBL-001), Open Data page
  <https://data.tps.ca/datasets/bc4c72a793014a55a674984ef175a6f3/about>, snapshot
  `data/raw/Traffic_Collisions_Open_Data_8128730402587031536.csv.gz` — 841,092 rows × 23 columns,
  occurrence dates 2014-01-01 to 2026-09-30, no duplicate rows. The TPS metadata file and
  `SOURCE.md` sit beside it; see `../data/dataset.md` §1.
- **Label — vulnerable road user (VRU).** A collision is positive when `BICYCLE = 'YES'` or
  `PEDESTRIAN = 'YES'`. This is one binary class, so it fits the response envelope in
  `../build/api.md` without change.
- **Secondary label — `BICYCLE` alone** (`BICYCLE = 'YES'`), kept because it is the strongest
  signal in the file. Modelled and reported alongside VRU; not the API's primary contract.
- **Features.** Occurrence time (`OCC_HOUR`, `OCC_DOW`, `OCC_MONTH`) and neighbourhood
  (`NEIGHBOURHOOD_158`). Nothing else. Both families are known before the collision and both are
  supplyable by a client, so A3 holds without an exclusion list.
- **Exclusions.** Drop rows that cannot carry the label or the location:
  - the 4 rows with null participant flags;
  - the 6,642 rows with any participant flag `N/R` (unknown, and not missing at random — they
    show a 5.0% injury rate against 13.7% overall, so folding them into the negative class would
    bias the label);
  - the 136,730 rows whose neighbourhood is `NSA` (16.3%), since the location feature would
    otherwise carry a bucket the API can never receive.

  141,271 rows drop in total, leaving **699,821**, of which 31,962 are VRU-positive (4.57%) and
  12,787 are `BICYCLE`-positive (1.83%).
- **Evaluation (superseded by ADR 0004).** Temporal split, not random: train on 2014–2024
  (600,350 rows), test on 2025–2026 (99,471). Random CV would score the model on years it had
  already seen and flatters the result. ADR 0004 replaces this with a stratified split over every
  year; the figures below remain the evidence this decision was accepted on.

## Criteria

Revised against measurement. Criteria 1, 2, 4, 5 and 6 are settled by the numbers below;
criterion 3 is deliberately traded away and the trade is recorded here.

1. **A real categorical label.** VRU is 4.57% positive over 699,821 rows — imbalanced, but far
   from the near-constant case A2 disqualifies. Both classes are populated in every year of the
   file.
2. **Enough rows.** 699,821 rows survive cleaning, 99,471 of them held out by the temporal split
   (superseded by ADR 0004).
3. **Feature variety — traded away.** The original wording asked for features beyond date and
   location "so feature selection has something to select". Restricting to time and neighbourhood
   is what removes the circularity that killed the first draft (see Consequences), and it leaves
   nothing to _select_. The graded feature-selection section is satisfied by **combination
   ablation** instead — fitting hour-only, month-only, neighbourhood-only, and their unions, and
   reporting each result. For `BICYCLE` that ablation is the interesting result: hour alone gives
   AUC 0.538, month 0.665, neighbourhood 0.716, month + neighbourhood 0.778. This is a deliberate
   deviation from the obvious path, not an oversight.
4. **Manageable missingness.** The label is fully populated after the `N/R` drop and needs no
   imputation. Location is complete after the `NSA` drop. No feature is imputed, so nothing in the
   feature set is fabricated.
5. **Defensible in Q&A.** "Collisions here at this hour are disproportionately likely to involve a
   cyclist or a pedestrian" is a claim the data supports and a person can act on. See the exposure
   caveat under Consequences for the claim it does _not_ support.
6. **Both audiences.** Police: the bicycle share of collisions ranges from 9.37%
   (Palmerston-Little Italy) to 0.24% (Parkwoods-O'Connor Hills) across the 156 neighbourhoods
   with ≥1,000 collisions, and pedestrian collisions run 14.7 per 1,000 at 04:00 against 45.6 at
   21:00 — both directly targetable. Public: the same two fields tell someone when and where to
   ride or walk with more care.

## Considered options

Measured on the downloaded files, not on the Open Data pages' prose. All model figures are logistic
regression on time + neighbourhood, temporal holdout (the protocol at the time; ADR 0004 later
replaced the split).

| Candidate                                                             | Evidence                                                                                                                          | Verdict                                                                                                                                   |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **Traffic Collisions — VRU**                                          | 699,821 rows; 4.57% positive; AUC 0.652, top decile 11.5% (2.44× base rate)                                                       | **chosen**                                                                                                                                |
| Traffic Collisions — `BICYCLE`                                        | 1.83% positive; AUC 0.780, top decile 8.30% (3.89×), bottom decile 0.12%                                                          | strongest signal; secondary label                                                                                                         |
| Traffic Collisions — `INJURY_COLLISIONS`                              | 13.7% positive but AUC 0.553                                                                                                      | rejected: barely beats the base rate                                                                                                      |
| Traffic Collisions — `FTR_COLLISIONS`                                 | 17.4% positive, AUC 0.549                                                                                                         | rejected: same                                                                                                                            |
| Traffic Collisions — `PD_COLLISIONS`                                  | 70.9% positive, AUC 0.542                                                                                                         | rejected: near-constant and uninformative                                                                                                 |
| Traffic Collisions — `FATALITIES > 0`                                 | 695 rows (0.08%)                                                                                                                  | rejected: disqualified by A2                                                                                                              |
| **Auto Theft**                                                        | 82,746 rows, 74,604 distinct; `OFFENCE`, `UCR_CODE`, `UCR_EXT`, `CSI_CATEGORY` all single-valued; no recovery or clearance column | **rejected: no label exists**                                                                                                             |
| Bicycle Thefts                                                        | not downloaded                                                                                                                    | still the fallback if Traffic Collisions is rejected at the meeting                                                                       |
| Break & Enter, Robbery, Theft Over, Theft From Motor Vehicle, Assault | not downloaded                                                                                                                    | the Auto Theft result suggests the Open Data offence files are occurrence-only; each needs its label checked before it can be shortlisted |
| Shootings, Homicide, Fatal Collisions                                 | small row counts                                                                                                                  | unchanged: strains an honest split                                                                                                        |
| Hate Crimes, Community Safety Indicators                              | small sensitive population; aggregate rather than occurrence-level                                                                | unchanged: breaks criteria 1 and 3                                                                                                        |

The Auto Theft rejection falsifies a claim the first draft made: that Open Data offence datasets
carry "recovery or clearance style outcomes". Auto Theft has 31 columns and none of them is an
outcome. Whether that generalizes to the other offence files is unchecked.

## Consequences

- **The circularity is gone.** In the first draft, participant flags were candidate _features_ for
  an injury label, which is close to asking the model to read the answer off the question: a
  collision with a pedestrian involved is an injury collision 79.9% of the time, against a 13.7%
  base rate (bicycle: 74.3%). Making participation the label and time+location the features
  removes that entirely.
- **We model composition, not risk per trip.** There is no exposure denominator in this file — no
  cyclist counts, no pedestrian volumes, no vehicle-kilometres. Palmerston-Little Italy's 9.37%
  bicycle share reflects that more people cycle there, so more cyclist collisions land in the mix;
  it is not evidence that cycling is more dangerous per trip there. Every output, comment, and
  demo answer must say "collisions in this place at this hour disproportionately involve cyclists",
  never "you are more likely to be hit". This is also why the scope's aggregate-only framing (C1) is the
  right one.
- **Logistic regression wins on the main label**, so the two-algorithm comparison ends with LR
  recommended: `BICYCLE` AUC 0.780 against 0.665 for a depth-10 tree, and VRU 0.652 against 0.578.
  One-hot LR captures the season × neighbourhood structure that a depth-limited tree flattens. The
  trees are still trained and compared, per the assignment.
- **The label does not depend on ambiguous column names.** VRU reads `BICYCLE` and `PEDESTRIAN`,
  which are self-describing. The `FTR_COLLISIONS` and `PD_COLLISIONS` interpretations we rejected
  were guesses made without the metadata file. The file has since landed
  (`data/raw/PSDP_Open_Data_Documentation_2026-11-10.pdf`, pp. 17–19) and confirms both
  interpretations, so the choice now rests on measurement rather than on a gap.
- **`HOOD_158` is the only neighbourhood coding here**, so the 2018 boundary revision (which
  disagrees with `HOOD_140` on 20.2% of Auto Theft's rows) is not a choice we have to make.
- Accepting this ADR fixes the dataset for the rest of the week (C3 leaves no room to restart), so
  it must name the label rule exactly as written above. The submission filename in
  `../brief/assignment.md` no longer assumes bicycle thefts: #24 settled it as arbitrary.
