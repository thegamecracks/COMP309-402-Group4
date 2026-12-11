# Modeling

Status: **protocol fixed 2026-12-09** — [ADR 0004](../adr/0004-stratified-split-and-model-matrix.md)
fixes the stratified split and the candidate matrix. Stage 6 writes the measured comparison to
`models/comparison.md`; this page records the protocol and reads what that table measured.

The target is vulnerable road user (VRU) involvement in a reported collision. On rows kept by
[cleaning](../data/cleaning.md), a collision is positive when `BICYCLE` or `PEDESTRIAN` is `YES`.
The [dataset documentation](../data/dataset.md#32-label--vulnerable-road-user) defines the
primary label and the secondary `BICYCLE_LABEL`, and [ADR 0003](../adr/0003-coordinate-features.md)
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
adjacent and the year-end months adjacent. ADR 0004 uses the cyclic encoding for the SMOTE and
ADASYN candidates, because ADASYN is numeric-only. The encoding comparison uses two unweighted
logistic regressions on VRU without resampling, with the same fixed regularization, split, and
numeric preprocessing. One uses one-hot encoding and the other uses cyclic encoding. The API
accepts coordinates in their original units and uses the raw training bounds stored in the bundle.

The table's preprocessing is the `encode` step of the single `Pipeline` ([pipeline.md](pipeline.md)):
a `ColumnTransformer` of one-hot categoricals and scaled numerics. The `clean` step carries the
per-row dtype and sentinel work the API repeats, `balance` carries the sampler, and the estimator
is `model`. Those four names are what `metrics.json` and an iteration answer cite.

## Excluded fields

Under A3 in the [project scope](../brief/scope.md#assumptions), a feature must be available when
the client requests a prediction. [Cleaning](../data/cleaning.md#columns-the-cleaned-file-does-not-carry)
owns the columns it drops and why. The fields below survive cleaning but are still not model
inputs, and the labels are training targets rather than features.

| Field                  | Reason for exclusion                                                                                                                         |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `EVENT_UNIQUE_ID`      | TPS occurrence identifier retained as the row key for traceability. There is no occurrence ID when the client requests a prediction (A3).    |
| `OCC_DATE`             | Retained for date validation. `OCC_MONTH` and `OCC_DOW` already supply the selected calendar inputs, and `OCC_HOUR` supplies the local hour. |
| `OCC_YEAR`             | Retained for year-level exploration. The model uses recurring time inputs so it can score dates in any year.                                 |
| `DIVISION`             | Police division is a coarser location description. ADR 0003 uses the offset coordinates as the location inputs.                              |
| `NEIGHBOURHOOD_158`    | Used for exploration. ADR 0003 selects offset coordinates for the model and map client.                                                      |
| `VRU`, `BICYCLE_LABEL` | Derived training labels for VRU and cyclist involvement. Both depend on post-collision participant flags (A3).                               |

## Class imbalance and the candidate matrix

The positive rate is 4.57% for VRU and 1.83% for `BICYCLE_LABEL` (`cleaning.md`). The matrix
follows ADR 0004: eight candidates per label, `{SMOTE, ADASYN} × {logistic regression, decision
tree} × {class_weight=None, "balanced"}`, fitted for both labels. A no-resampling, unweighted
control is fitted and served beside the matrix (ADR 0007). The control is a fitted model rather
than a `DummyClassifier` baseline: it is the reference the resampling gain and the
one-hot-versus-cyclic encoding ablation are read against.

Each candidate is one `Pipeline` with `clean`, `encode`, `balance`, and `model` steps. `balance` is
`SMOTE`, `ADASYN`, or `passthrough`; the sampler fits on the training rows of each fit, including
every CV fold, and travels in the pickle. Synthetic samples never contribute to the node counts or
coordinate bounds stored in the bundle, and they never enter `test.*`. The resampled candidates use
the cyclic time encoding, so both samplers see a numeric matrix.

`RandomizedSearchCV` with three stratified folds tunes the estimator on `train.*`. Average
precision selects the parameters, and `class_weight` stays fixed per candidate. Stage 5 records
the mean validation scores, fitted estimator parameters, the searched space and its iteration
count, the library versions, seed, and the worker and thread counts it ran under in
`models/metrics.json`, a document with a schema rather than a loose dictionary, so a missing or
misspelled field fails the stage that wrote it rather than the stage that reads it. Stage 6 uses
the locked `test.*` for final scoring.

Two properties of this matrix need care when reading `metrics.json`. Resampling can make
`class_weight` redundant: SMOTE balances the classes exactly, so `class_weight="balanced"` computes
unit weights and the pair fits the same function — its test predictions are bit-identical. ADASYN
rounds its per-point sample counts, so it overshoots the majority class by a few rows and leaves a
small reweighting: the pair's scores agree to the reported precision while its predictions do not.
Stage 6 flags both tiers in `comparison.md` instead of reporting either as an independent result.
Also, stage 5's precision, recall, and F1 use the default 0.5 probability threshold. Both controls
score zero there, yet their average precision is in the same range as the served candidates, so the
zero is a threshold effect, not evidence that the control carries no signal.

## Evaluation protocol

Score every candidate on the same locked `test.*` at the observed class balance. Report
positive-class precision, recall, and F1 from the confusion matrices at the 0.5 threshold the API
serves, plus average precision and ROC AUC; stage 6 writes the figures, `models/comparison.md`,
`models/evaluation.json`, and `models/manifest.json`. Average precision arrives with a paired
bootstrap interval, so two candidates whose intervals overlap are reported as indistinguishable
rather than ranked. The encoding ablation (one-hot versus cyclic on the control) is reported beside
the matrix, so the feature-selection evidence is a measured table rather than a claim.

Stage 6 names a recommendation per label from that table rather than copying a winner to a
pickle. Average precision is comparable only within a label, because the two labels have different
positive rates, so the recommendation is per label and never a single winner across both.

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

**Resampling bought no measurable ranking gain.** The one-hot encoding control outscores every
resampled logistic candidate on the locked test set, and the degenerate pairs section shows why the
balanced and unweighted variants of a resampled candidate are the same result twice. What SMOTE and
ADASYN change is the operating point: they move mass into the positive class, so a resampled
candidate clears the served threshold far more often than the control does. That is a recall gain at
a precision cost, not a better ranking, and the report shows both so the trade is visible.

**The tuning held up.** Each candidate's test score is close to the cross-validated score it was
selected on, so the search did not buy its ranking by overfitting `train.*`. The intervals are what
the ranking has to be read against: the leading candidates for each label are separated from each
other by less than the width of their own intervals, so "best" means "first of a group the test set
cannot order".

**Feature importance answers the review question, with a caveat.** No input is irrelevant in every
model, but the weekday share is small in both tree models and the month share is small in the
vulnerable-road-user trees, so a later iteration could drop each and measure the loss. The shares are comparable within an encoding and not across one,
because one-hot spends many columns where the cyclic encoding spends two; the report says so where
the table appears.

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
