# Balance tiers instead of a weights axis

**Status: accepted 2026-12-10. Supersedes ADR 0004's candidate bullet, its "categorical time under
resampling" bullet, and ADR 0007's paragraph that made "the two encoding controls" a served pair.
ADR 0004's split, its tuning basis, its evaluation protocol, and ADR 0007's serve-every-candidate
decision stand.**

ADR 0004's matrix crossed `{SMOTE, ADASYN}` with `{class_weight=None, "balanced"}`. Every weighted
cell was also resampled, and a sampler that balances the classes exactly leaves
`class_weight="balanced"` computing unit weights, so the pair fits the same function: stage 6
measured four bit-identical prediction vectors, and the four ADASYN pairs differ in predictions
without differing measurably. The matrix therefore has no weighting-only cell. It can show that
weighting is a no-op beside a sampler; it cannot compare weighting against resampling, which is the
question a class-imbalance section is asked. The duplication was the symptom, and the missing cell
is the defect.

## Decision

- **Tiers.** The balance axis is `{smote, adasyn, weighted, none}`, crossed with
  `{logistic regression, decision tree}` and both labels: sixteen candidates. `none` is the
  no-resampling, unweighted baseline; `weighted` sets `class_weight="balanced"` on the estimator
  and passes the sampler through.
- **No weights beside a sampler.** A resampled candidate has `class_weight=None`, enforced as a
  schema invariant in `metrics.py` rather than by omission from the candidate tuple, so a later
  edit fails at the seam instead of silently restoring a duplicate.
- **One encoding across the axis.** All four tiers encode the hour, weekday, and month cyclically.
  The samplers require it — ADASYN is numeric-only — and giving every tier the same encoding keeps
  `weighted` versus `smote` a comparison of balancing alone. The one-hot-versus-cyclic ablation
  becomes one pair, `vru-logistic_regression-none-onehot` against `…-none-cyclic`, for seventeen
  bundles.
- **Symmetric tuning.** Every tier searches the same space with the same iteration count. ADR 0004
  let non-resampled candidates draw a single point, which for the tree is one arbitrary draw from
  six, so a tier difference would otherwise be partly a tuning-budget difference.
- **The wire names the tier.** `tier` replaces `balance` in the manifest; `class_weight` and
  `control` leave the wire, because both are functions of `tier`. The encoding-ablation pair is
  derived from `encoding` — the one-hot bundle is the only one — and its figure becomes
  `roc-encoding-ablation.png`.
- **Completeness belongs to the tuple.** That the sixteen cells appear exactly once is checked by a
  fit-free test over `CANDIDATES`, not by the `Metrics` schema: `metrics.json` describes a run, and
  a run may legitimately be a subset, which is what the reproducibility fixture fits.
- **The redundancy is recorded as algebra, not as a table.** SMOTE balances the classes exactly, so
  `class_weight="balanced"` is a no-op beside it; ADASYN's residual difference is its per-point
  rounding. Neither needs four bundles to demonstrate.

## Considered options

- **Keep ADR 0004's eight per label.** The matrix already ran and `comparison.md` reports it.
  Dropped because four of the sixteen cells are the same function twice and none of them weights
  without resampling, so the report cannot answer the question it poses.
- **Keep weighted-and-resampled as an interaction term.** An interaction is worth a cell when both
  factors can act. SMOTE's is provably a no-op and ADASYN's is a rounding artifact, so the cell
  measures the sampler's arithmetic rather than a modelling choice.
- **One-hot for `none` and `weighted`, cyclic for the samplers.** What ADR 0004 implies by default.
  Dropped: it makes the new headline comparison differ in encoding as well as balancing, which is
  the confound 0004 avoided only because it had a single tier.
- **A one-hot ablation on every `none` cell.** Four extra bundles for an encoding question one pair
  already answers, and the ablation's own interval is what decides it.
- **Enforce the sixteen cells in `Metrics`.** Rejected: a subset run would fail its own schema, and
  the reproducibility test fits a subset by design.

## Consequences

- **`models/` shrinks by one bundle.** Seventeen rather than eighteen, and the four bit-identical
  pickles go. Size was never the constraint (`models/` is 44 MB beside `data/raw/`'s 40 MB against
  the archive's 100 MB cap); the four duplicate rows in `comparison.md` were.
- **The degenerate-pairs section loses its subject.** Only pairs that turn out to be a no-op on the
  fitted rows remain, and the SMOTE finding moves into this record as a proof rather than a
  measurement. Nothing downstream cites the superseded scores, unlike ADR 0001's temporal-holdout
  numbers, so no script reproduces them.
- **Four-way comparisons per label and algorithm.** The paired bootstrap intervals are unadjusted
  for multiplicity, so `modeling.md` names `weighted` versus `smote` per label as the primary
  comparison and leaves the rest descriptive.
- **The wire breaks a second time.** `balance` → `tier`, `class_weight` and `control` removed.
  `api.md`, the response models, and the generated client move in the same commit as the schema.
- **Stage 5's slow fixture changes shape.** Symmetric iteration counts raise the fit count, so the
  reproducibility test patches `CANDIDATES` to one candidate per tier and algorithm, which still
  covers `_fit` and the steps it builds.
