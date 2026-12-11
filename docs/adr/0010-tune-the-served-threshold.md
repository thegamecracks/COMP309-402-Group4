# Tune the served decision threshold per candidate

**Status: accepted 2026-12-10. Supersedes `modeling.md`'s evaluation-protocol clause that fixes
the served threshold at 0.5, and `api.md`'s sentence that names 0.5 as the decision rule. ADR
0004's split and evaluation basis, ADR 0007's serve-every-candidate decision, and ADR 0008's tier
matrix stand.**

The service turned a probability into a decision with a constant: `DECISION_THRESHOLD = 0.5`. That
is scikit-learn's default rather than a choice about this problem, and the matrix measures what it
costs. At 0.5, five of the seventeen candidates call no row positive on the locked test set, so their
precision, recall, and F1 are all zero while their average precision sits at the top of its label
group: `bicycle-decision_tree-none-cyclic` has the best BICYCLE ranking in the matrix (0.0602) and
serves nothing. The zeros are a threshold effect, not a scoring defect — the report already says
so — but the API was serving them. A tier that resamples inflates the positive class by
construction, so its probabilities are not on the same scale as an unweighted fit's either; one
constant cannot be the operating point for both.

`modeling.md` separates two questions and only answered one of them. Average precision and ROC AUC
rank candidates and do not depend on a threshold. Precision, recall, and the decision a client sees
do. The second question now gets its own measured answer, chosen on training data and published
with the model.

## Decision

- **One threshold per candidate.** Not one per label and not one global. The tiers' probability
  scales differ by construction — a sampler moves mass into the positive class, `weighted`
  reweights the loss, `none` is left at the base rate — so a shared constant compares uncalibrated
  numbers. A per-label cutoff also cannot rescue the `none` tier, which is the case that motivated
  this record.
- **The objective is F1.** No cost matrix for a missed vulnerable road user exists in the brief, so
  a symmetric objective is the only one that can be defended without inventing a price (A6). F1 is
  also the score `modeling.md` already reports, so the tuned and reference columns are the same
  quantity.
- **Selection reads `train.*` only.** Each candidate's cutoff is chosen from out-of-fold
  probabilities: `cross_val_predict` on the selected parameters, with the search's own
  `StratifiedKFold`, so no test row ever informs a served decision. Selecting on `test.*` would
  convert the locked partition into a tuning set and make the reported precision and recall
  optimistic by construction.
- **Stage 5 owns the measurement; stage 6 publishes it.** A cutoff is a fitted statistic, and
  stage 6's contract is to score pickled bundles rather than refit them. Stage 5 records
  `threshold`, `threshold_objective`, and `threshold_folds` per candidate in `metrics.json`; stage
  6 copies the cutoff into `evaluation.json` and `manifest.json` and measures the tuned operating
  point on the locked rows.
- **The bundle is unchanged.** The threshold is a candidate's measurement, not a property of the
  training matrix, and the registry requires every bundle to agree on the matrix it was fitted on.
  It travels with `cv_scores` in `metrics.json` instead of in the pickle.
- **The scan is exact.** Every distinct out-of-fold probability is a candidate cutoff, which matches
  the API's `probability >= threshold` rule; the maximum F1 wins and a tie breaks toward the lower
  cutoff, so the choice is deterministic and reproducible from the seed.
- **Both operating points are reported.** The 0.5 columns stay as the reference measurement and the
  tuned columns sit beside them, because the difference between the two is the finding. The
  per-candidate confusion figure is drawn at the served cutoff, since the figure is evidence for
  what the API does.
- **No rate cap.** A cutoff is reported with the share of rows it flags rather than constrained to
  look reasonable. A cap would be a policy nobody has the data to price, and a silent fallback to
  0.5 would make the served decision differ from the measured one without saying so.
- **The wire carries the cutoff.** `GET /api/models` reports each candidate's threshold and
  `POST /api/decisions` echoes the one it applied, so a response explains itself without a second
  lookup.

## Considered options

- **Select on the test set.** The most flattering numbers, and the fastest to implement, since
  stage 6 already has the probabilities. Dropped: it breaks the one rule `pipeline.md` states
  twice, and the reported precision and recall would be a maximum over cutoffs rather than a
  measurement.
- **One threshold per label.** Keeps "compare all" a shared operating point. Dropped because it
  cannot fix the `none` tier, and because a single cutoff across a resampled and an unweighted
  candidate compares two different probability scales.
- **Recalibrate instead (Platt or isotonic).** Recalibration changes the probabilities rather than
  the cut, and a calibrated probability is a nicer artifact. Rejected for this iteration: it adds a
  second fitted model per candidate, and the graded question — which row is called positive — is
  answered by the cutoff. The two compose, so a later iteration can add calibration under this
  decision rather than instead of it.
- **Put the cutoff in the `ModelBundle`.** Serving would then need no manifest. Dropped: it is
  per-candidate while the bundle is the shared matrix descriptor, so the registry's
  one-matrix check would have to special-case it, and it re-pickles seventeen files for a value
  that is not a property of the fit.
- **Replace the 0.5 columns.** A smaller table and no ambiguity about which number is real.
  Dropped: the zero-recall rows are the evidence that motivates this record, and deleting them
  deletes the before-picture the iteration answer is asked for.
- **Cap the flagged share.** Would keep the demo's output looking plausible. Dropped: it is a
  policy choice with no cost data behind it, and it would hide the operating point the objective
  actually selected.
- **A fixed 0.01 grid.** Prints nicer. Dropped: it can miss the optimum by up to half a step for no
  benefit, since the cutoff is stored unrounded anyway.

## Consequences

- **Stage 5 pays for three more fits per candidate.** The pass reuses the search's fold split and
  the pipeline's `Memory` cache, so a fold's encoder and sampler fits are not repeated; the
  estimators are. The stage records the run's total as it already does.
- **`models/metrics.json` gains three fields**, and the schema refuses a document whose threshold
  fold count disagrees with the validation fold count, so a cutoff cannot be reported for a
  different split than the scores beside it.
- **The comparison table grows.** `Threshold`, the tuned precision/recall/F1, the tuned confusion
  counts, the flagged share, and a precision-floor table join the reference columns; the report's
  prose names both operating points instead of one.
- **The wire change is additive.** `threshold` joins `GET /api/models` and `POST /api/decisions`,
  so a client that ignores it keeps working, and the generated client picks it up from the OpenAPI
  document.
- **`DECISION_THRESHOLD` survives with a smaller job.** It is the reference threshold the baseline
  columns are measured at; it is no longer "the threshold the API serves", and its docstring says
  so.
- **The `none` tier's zero recall becomes an explained finding.** `modeling.md` reads the tuned
  column to say what the tier does at its own operating point, which is the answer the threshold
  effect was pointing at.
- **A6 joins `scope.md`.** F1 is chosen because no cost matrix exists; a later iteration that
  prices a miss reopens the objective, not the protocol.
