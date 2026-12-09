# Stratified split and the model matrix

**Status: accepted 2026-12-09. Supersedes ADR 0001's evaluation split and ADR 0003's
temporal-holdout basis. Their dataset, label, exclusions, and coordinate decision stand.**

ADR 0001 chose a temporal holdout (train 2014–2024, test 2025–2026) so the model would not be
scored on years it had already seen. The professor and the course's Titanic example call for
`StratifiedShuffleSplit` instead, and issue #32 asks for a matrix of balancing techniques,
algorithms, and class weights. A temporal holdout also puts the pandemic years (2020–2021)
entirely on one side of the split, so a score difference can be a year effect rather than a
modelling one. We replace it with one stratified 90/10 split over every year, shared by every
candidate, and fit the matrix against it.

## Decision

- **Split.** `StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)`, stratified on
  the label. Stage 4 writes `data/processed/train.*` and `test.*` once; every candidate reads the
  same files. `test.*` is untouched until stage 6.
- **Candidates.** Eight per label: `{SMOTE, ADASYN} × {logistic regression, decision tree} ×
  {class_weight=None, "balanced"}`, for both `VRU` and `BICYCLE_LABEL`. Sixteen bundles in total.
  A no-resampling, unweighted control is evaluated and reported, but not served.
- **Sampling inside the pipeline.** Each candidate is an `imblearn.pipeline.Pipeline` with steps
  `clean`, `encode`, `balance`, `model`; `balance` is `SMOTE`, `ADASYN`, or `passthrough`. The
  sampler fits on the training rows of each fit, including every CV fold, and travels in the
  pickle. It never sees `test.*`.
- **Categorical time under resampling.** ADASYN is numeric-only, so every resampled candidate
  encodes the hour, weekday, and month cyclically (sine/cosine) and resamples the full numeric
  matrix. The control keeps the one-hot encoding, and the one-hot-versus-cyclic ablation is
  measured on the control, so the matrix does not confound the encoding with the sampler.
- **Tuning.** `RandomizedSearchCV` over the pipeline with `StratifiedKFold` on `train.*`; the
  search space holds the estimator's other hyperparameters, while `class_weight` stays fixed per
  candidate. The test set is not a tuning input.
- **Evaluation.** Every candidate is scored on the same `test.*` at the observed class balance.
  `models/comparison.md` reports positive-class precision, recall, F1, average precision, ROC AUC,
  and confusion matrices; stage 6 writes the figures and copies the winner to `models/best.pkl`.
- **Serving.** The API loads every bundle plus a manifest and can return one candidate's decision
  or all candidates' decisions for the same row.

## Considered options

- **Temporal holdout (ADR 0001).** Rejected: the course recommends a stratified split, and the
  2020–2021 pandemic years make a year-based test measure a regime change as much as the model.
- **Resample before splitting.** Rejected: the test rows become synthetic or 50/50, so the scores
  describe a distribution the service never sees, and SMOTE and ADASYN would be scored on
  different test sets.
- **Class weight only, no resampling.** Kept as the control and as a tuning value; issue #32 asks
  for SMOTE and ADASYN beside it.
- **Undersampling.** Out of scope: it discards most of the majority class, and the course material
  covers SMOTE and oversampling.

## Consequences

- **A5 narrows.** A stratified split tests interpolation among observed years and intersections,
  not future years. No output claims the model forecasts a future year.
- **The old ADR figures stay historical.** `verify_adr_0001.py` and `verify_adr_0003.py` keep
  reproducing the temporal-holdout numbers those decisions were accepted on. The current
  comparison is `models/comparison.md`.
- **N is re-derived.** The snap threshold in `modeling.md` must be measured on the new `train.*`;
  the old N=3 table described the temporal partition.
- **`models/` grows.** Sixteen bundles compete with `data/raw/` for the archive's 100 MB cap
  (`../submission.md`); `best.pkl` plus the manifest is the minimum that must ship, and
  `uv run comp309-predictor --all` rebuilds the rest.
