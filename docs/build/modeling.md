# Modeling

Status: **protocol fixed 2026-12-10**, with the served threshold revised the same day by
[ADR 0010](../adr/0010-tune-the-served-threshold.md) —
[ADR 0004](../adr/0004-stratified-split-and-model-matrix.md)
fixes the stratified split and [ADR 0008](../adr/0008-balance-tiers-instead-of-a-weights-axis.md)
the candidate matrix. Stage 6 writes the measured comparison to `models/comparison.md`; this page
records the protocol and reads what that table measured.

The target is vulnerable road user (VRU) involvement in a reported collision. On rows kept by
[cleaning](../data/cleaning.md), a collision is positive when `BICYCLE` or `PEDESTRIAN` is `YES`.
The [dataset documentation](../data/dataset.md#32-label--vulnerable-road-user) defines the
primary label and the secondary `BICYCLE`
([ADR 0009](../adr/0009-name-the-cyclist-label-bicycle.md)), and
[ADR 0003](../adr/0003-coordinate-features.md)
fixes the five input fields. The matrix is fitted for both labels, and every candidate is served;
none of them is the default ([ADR 0007](../adr/0007-serve-every-candidate.md)).
Coordinates refer to the offset road-intersection nodes described by C1 in the
[project scope](../brief/scope.md).

## Feature encoding and scaling

Use this preprocessing for the baseline comparison. Fit the encoder and any scaler on the
training partition and store them in the fitted pipeline.

| Input        | Encoding                                                              | Logistic regression scaling                                | Decision tree scaling |
| ------------ | --------------------------------------------------------------------- | ---------------------------------------------------------- | --------------------- |
| `OCC_HOUR`   | One-hot encode the local hour as a category.                          | None                                                       | None                  |
| `OCC_DOW`    | One-hot encode the weekday name.                                      | None                                                       | None                  |
| `OCC_MONTH`  | One-hot encode the month name.                                        | None                                                       | None                  |
| `LAT_WGS84`  | Pass the numeric latitude through without spatial feature expansion.  | Standardize with the training mean and standard deviation. | None                  |
| `LONG_WGS84` | Pass the numeric longitude through without spatial feature expansion. | Standardize with the training mean and standard deviation. | None                  |

One-hot encoding lets each hour, weekday, and month have its own effect. A cyclic alternative
encodes each of the three as a sine and cosine pair, keeping the hours on either side of midnight
adjacent and the year-end months adjacent. ADR 0008 uses the cyclic encoding for every tier,
because the samplers require it — ADASYN is numeric-only — and one encoding across the axis keeps a
tier difference from also being an encoding difference. The encoding comparison is then one pair:
the `none` tier's logistic regression on VRU, fitted twice with the same regularization, split, and
numeric preprocessing, once one-hot and once cyclic. The API accepts coordinates in their original
units and uses the raw training bounds stored in the bundle.

The table's preprocessing is the `encode` step of the single `Pipeline` ([pipeline.md](pipeline.md)):
a `ColumnTransformer` of one-hot categoricals and scaled numerics. The `clean` step carries the
per-row dtype and sentinel work the API repeats, `balance` carries the sampler, and the estimator
is `model`. Those four names are what `metrics.json` and an iteration answer cite.

## Excluded fields

Under A3 in the [project scope](../brief/scope.md#assumptions), a feature must be available when
the client requests a prediction. [Cleaning](../data/cleaning.md#columns-the-cleaned-file-does-not-carry)
owns the columns it drops and why. The fields below survive cleaning but are still not model
inputs, and the labels are training targets rather than features.

| Field               | Reason for exclusion                                                                                                                         |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `EVENT_UNIQUE_ID`   | TPS occurrence identifier retained as the row key for traceability. There is no occurrence ID when the client requests a prediction (A3).    |
| `OCC_DATE`          | Retained for date validation. `OCC_MONTH` and `OCC_DOW` already supply the selected calendar inputs, and `OCC_HOUR` supplies the local hour. |
| `OCC_YEAR`          | Retained for year-level exploration. The model uses recurring time inputs so it can score dates in any year.                                 |
| `DIVISION`          | Police division is a coarser location description. ADR 0003 uses the offset coordinates as the location inputs.                              |
| `NEIGHBOURHOOD_158` | Used for exploration. ADR 0003 selects offset coordinates for the model and map client.                                                      |
| `VRU`, `BICYCLE`    | Derived training labels for VRU and cyclist involvement. Both depend on post-collision participant flags (A3).                               |

## Class imbalance and the candidate matrix

The positive rate is 4.57% for VRU and 1.83% for `BICYCLE` (`cleaning.md`). The matrix follows
ADR 0008: a balance **tier** per candidate, `{SMOTE, ADASYN, weighted, none} × {logistic
regression, decision tree} × {VRU, BICYCLE}`, sixteen candidates, plus the one-hot half of the
encoding ablation for seventeen bundles. A tier is how the candidate handles the imbalance: `smote`
and `adasyn` resample, `weighted` sets `class_weight="balanced"` on the estimator without
resampling, and `none` does neither and is the baseline the other three are read against. The
`none` tier is a fitted model rather than a `DummyClassifier`, so it is the reference the
resampling gain, the weighting gain, and the encoding ablation are measured against. Weights are
never paired with a sampler: a sampler that balances the classes exactly makes the weights a no-op,
so the combination is a duplicate rather than an interaction (`ADR 0008`).

Each candidate is one `Pipeline` with `clean`, `encode`, `balance`, and `model` steps. `balance` is
`SMOTE`, `ADASYN`, or `passthrough`; the sampler fits on the training rows of each fit, including
every CV fold, and travels in the pickle. Synthetic samples never contribute to the node counts or
coordinate bounds stored in the bundle, and they never enter `test.*`. Every tier uses the cyclic
time encoding, so both samplers see a numeric matrix and a tier difference is never also an
encoding difference.

`RandomizedSearchCV` with three stratified folds tunes the estimator on `train.*`, with the same
grid and the same iteration count for every tier. Average precision selects the parameters, and
`class_weight` is fixed by the tier rather than searched. Stage 5 records
the mean validation scores, fitted estimator parameters, the searched space and its iteration
count, the library versions, seed, and the worker and thread counts it ran under in
`models/metrics.json`, a document with a schema rather than a loose dictionary, so a missing or
misspelled field fails the stage that wrote it rather than the stage that reads it. Stage 6 uses
the locked `test.*` for final scoring.

Two properties of this matrix need care when reading `metrics.json`. First, the precision,
recall, and F1 it records are measured at the reference 0.5 threshold, while the cutoff each
candidate serves at is selected separately from out-of-fold predictions (ADR 0010, and
§Served decision threshold below). The unweighted candidates score zero at the reference
threshold while their average precision sits in the same range as the rest, so the zero is a
threshold effect rather than evidence that a candidate carries no signal; the report shows both
operating points. Second, the four tiers per cell make each label and algorithm a four-way
comparison, and the paired bootstrap intervals are unadjusted for multiplicity. The primary comparison is `weighted` versus `smote` per
label — resampling against reweighting, the question the tier axis exists to answer — and the rest
are read as descriptive. Stage 6 still flags any pair whose predictions are bit-identical or whose
difference interval contains zero, because a tier can turn out to be a no-op on the fitted rows and
that pair is not an independent result.

## Evaluation protocol

Score every candidate on the same locked `test.*` at the observed class balance. Report
positive-class precision, recall, and F1 from the confusion matrices at each candidate's served
cutoff, with the 0.5 measurement beside it as the reference, plus average precision and ROC AUC;
stage 6 writes the figures, `models/comparison.md`, `models/evaluation.json`, and
`models/manifest.json`. Average precision arrives with a paired
bootstrap interval, so two candidates whose intervals overlap are reported as indistinguishable
rather than ranked. The encoding ablation (one-hot versus cyclic on the `none` tier) is reported
beside the matrix, so the feature-selection evidence is a measured table rather than a claim. It is
one pair rather than one per cell, because the samplers require the cyclic encoding and the
question is asked once.

Stage 6 names a recommendation per label from that table rather than copying a winner to a
pickle. Average precision is comparable only within a label, because the two labels have different
positive rates, so the recommendation is per label and never a single winner across both.

## Served decision threshold

A probability becomes a decision at a cutoff, and that cutoff is a fitted statistic rather than a
constant (ADR 0010). Stage 5 selects one per candidate on out-of-fold predictions from `train.*`:
the pipeline is refitted on the search's own folds, every training row is scored by a fold that did
not fit on it, and the cutoff that maximizes F1 there is the one the candidate serves at. A tie
breaks toward the lower cutoff, and the value is recorded unrounded in `metrics.json` beside the
folds it was selected on. No `test.*` row informs it, and stage 6 never selects a cutoff — it only
measures the one it was handed.

The refit selected cutoffs from **0.038 to 0.808**. The spread is the finding: the unweighted
candidates sit far below 0.5 because their probabilities are left at the base rate, and the trees
sit well above it because their leaves are already concentrated. One constant cannot be right for
both, which is what the reference column measured. At their own cutoffs the five candidates that
scored zero at 0.5 serve between 5% and 25% of the test rows, and every candidate's F1 improves on
its 0.5 value.

The objective is F1 because the brief prices nothing: a missed vulnerable road user and a false
alarm have no stated costs (A6), so a symmetric objective is the only defensible one. The report
also states what a stricter policy would cost, as recall at precision floors of two and four times
each label's positive rate, so a reader who would price a miss differently can see the trade before
reopening the objective.

## Reading the comparison

`models/comparison.md` carries the numbers; this section records what they mean, because the
result is not the one a reader expects from a matrix this size.

**The ranking is weak, and that is a finding rather than a defect.** Average precision sits only a
little above each label's positive rate, and the vulnerable-road-user ranking is close to chance
while the cyclist ranking separates better. The five inputs never observe who was in the collision:
the label is a property of the participants, and the hour, weekday, month, and intersection are
only proxies for where and when those participants were likely to be present. Coordinates carry
most of what signal there is, which is why the trees lean on them and why the cyclist label — more
spatially concentrated than pedestrians — scores better. A later iteration that wants a stronger
model needs an input that observes the collision itself, and A3 rules those out because they do not
exist at prediction time.

**Resampling did not beat weighting, and the tier axis is what shows it.** The highest
vulnerable-road-user average precision is the weighted decision tree, and the weighted tree is
inside the leading group on the cyclist label too. The same is true for logistic regression, where
weighting and SMOTE land within a thousandth of each other. Resampling changes the operating point
rather than the ranking: SMOTE and ADASYN move mass into the positive class, so their served
cutoffs land near 0.55 while the unweighted logistic baseline's lands at 0.055, and both flag
about a quarter of the test rows at a comparable F1. The two questions now have different answers:
the weighted tree leads the vulnerable-road-user ranking, and the unweighted tree — which served
nothing at all at 0.5 — leads the served F1 on both labels at its own cutoff. A reader who read
only the reference column would have concluded the unweighted tree carried no signal, when the
zero was a property of the constant rather than of the model.

**Weighting is the cheap tier, not the strong one.** It reweights the same fit instead of
synthesising rows, so it costs a fraction of the sampler's runtime and never puts a synthetic row in
the training set. That it matches resampling here is the finding: on these five inputs, with a
positive rate this low, the extra rows do not add information the reweighting does not already
supply.

**The tuning held up.** Each candidate's test score is close to the cross-validated score it was
selected on, so the search did not buy its ranking by overfitting `train.*`. The intervals are what
the ranking has to be read against: the leading candidates for each label are separated from each
other by less than the width of their own intervals, so "best" means "first of a group the test set
cannot order". The tiers made that group bigger rather than the ranking sharper, and the report says
so rather than presenting the order as decisive.

**Feature importance answers the review question, with a caveat.** No input is irrelevant in every
model, but the weekday share is small in every tree and in the resampled logistic models, and the
hour share is small in the cyclist trees, so a later iteration could drop one and measure the loss.
The shares are comparable within an encoding and not across one, because one-hot spends many columns
where the cyclic encoding spends two; the report says so where the table appears.

## Feature importance

Stage 6 reads the tree's `feature_importances_` and the linear model's coefficients from the
fitted bundles. The review checks whether any of the five inputs is irrelevant and records the
result in `models/comparison.md`; a feature that carries no signal is a candidate for removal in a
later iteration, not a reason to re-run the locked test set.

## Map snap threshold

Use N training collisions per node. Group stage 4's `train.*` by the exact
`(LAT_WGS84, LONG_WGS84)` pair and keep pairs whose counts are at least N. Include these pairs in
the model bundle for [`GET /api/nodes`](api.md#endpoints). The frontend snaps a pin to the nearest
returned node using geographic distance.

The measurement uses every row in stage 4's `train.*`
([`dataset.md` §3.8](../data/dataset.md#38-split)). Each distinct training intersection represents
one potential click and has equal weight. For each candidate N, measure the great-circle distance
from every intersection to its nearest eligible node. An intersection that remains eligible moves
zero metres. This measures displacement at historical intersections and leaves `test.*` untouched
for final model evaluation.

Choose the largest N whose 95th-percentile movement stays within the 95th-percentile spacing between
a training node and its nearest distinct neighbour in the full training network. The script prints
that spacing, so the reference is measured rather than typed.

Use **N = 3** for the ADR 0004 split. Across 629,838 training collisions, the 95th-percentile
spacing between nearest distinct nodes is **168.6 m**. The threshold retains 14,641 nodes with
95th-percentile movement of 139.1 m. At N = 4, movement exceeds the spacing reference.

| N   | Eligible nodes | 95th-percentile movement (m) |
| --- | -------------- | ---------------------------- |
| 1   | 18,435         | 0.0                          |
| 2   | 16,461         | 95.1                         |
| 3   | 14,641         | 139.1                        |
| 4   | 13,034         | 188.3                        |

After stage 4 writes the split, run `uv run python scripts/measure_snap_threshold.py` to
reproduce the table. The [script](../../scripts/measure_snap_threshold.py) reads `train.*`.
