# Fitted artifacts are not byte-stable

**Status: accepted 2026-12-10. Narrows the byte-identical guarantee stated by `artifacts.py` to
the stages that write data; ADR 0004's split and matrix stand.**

Stage 5 fits 150 models and took fourteen minutes on one thread, which made iterating on the
candidate matrix cost a full run every time, so the eighteen candidates now fit on one process per
core. Parallel workers read a thread limit from their environment, and their linear algebra reduces
floating-point sums in a different order, so the fitted bundles and the scores in
`models/metrics.json` no longer reproduce byte for byte across machines or thread counts. We accept
that for the fitted artifacts and keep the guarantee for the data artifacts, because the
alternative is a training stage too slow to iterate on.

## Vocabulary

Three words were used interchangeably for "a rerun gives the same thing". They are now distinct,
and the docs use them this way:

- **byte-identical** — a rerun writes the same bytes. Stages 1–4 hold this for `clean.*`,
  `features.*`, `train.*`, `test.*`, `split_stats.json`, `clean_stats.json`, and the figures.
- **deterministic** — a rerun on the same machine at the same worker and thread count produces the
  same scores. Stage 5's `models/*.pkl` and `models/metrics.json` hold this.
- **reproducible** — a committed script produces the same procedure and the same conclusion on any
  machine. Every number cited at an iteration holds this, through C5.

## Considered options

- **Serial at two BLAS threads.** What stage 5 did until this record. Byte-identical reruns, and
  fourteen minutes per matrix, so changing one candidate cost as much as changing all of them.
  Rejected for that reason alone.
- **Threads in one process.** Rejected on a mechanism, not a preference: `threadpool_limits` is
  process-global, so concurrent fits share one two-thread BLAS pool, and the logistic candidates
  lose the speedup while the trees — whose splitter releases the GIL — starve them.
- **Parallel cross-validation folds inside each search.** Balanced and simple, but three-way at
  most, and it nests badly with the outer loop: eight searches times three folds oversubscribes a
  sixteen-thread host and leaves each worker's BLAS pool unconstrained.
- **A `--candidate` selector that merges one record into `metrics.json`.** Would make a single
  candidate fast, which is what iteration actually needs, at the cost of partial-run bookkeeping in
  a published artifact. Deferred as scope, not rejected on merit.

## Consequences

- **`models/` churns.** Eighteen pickles and `metrics.json` are committed, so a rerun now shows a
  diff. The diff is expected: those bundles were fitted by different thread pools, not by different
  models, and the candidate ranking is unchanged.
- **The execution is recorded.** `metrics.json` carries `execution.n_jobs` and
  `execution.blas_threads` beside `random_state`, so a score shift can be attributed to the machine
  rather than to the data.
- **The count is derived, not fixed.** Workers are `min(8, CPUs this process may use)`, so a small
  machine degrades instead of thrashing. Two teammates comparing scores may legitimately disagree
  in the last digits, and `models/` is not a good diff to review for numerical drift.
- **The byte-identical test still holds.** `test_train.py` compares two runs of the same process
  configuration, which determinism covers.
- **`splitter="random"` is the next lever, not this one.** If the slowest candidate still sets the
  wall clock, making the trees cheaper is a separate decision, because it changes results.
- **Stage 6 is not implemented.** No `models/comparison.md`, `manifest.json`, or `best.pkl` exists
  to regenerate, so this change touches no artifact that stage 6 reads.
