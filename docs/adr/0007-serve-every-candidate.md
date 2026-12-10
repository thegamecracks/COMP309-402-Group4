# Serve every candidate instead of a default

**Status: accepted 2026-12-10. Supersedes ADR 0004's copy of the winner to `models/best.pkl`, its
report-only status for the two controls, and the manifest `default` those implied. Its split,
candidate matrix, tuning, and serve-every-candidate decisions stand.**

ADR 0004 had stage 6 copy a winner to `models/best.pkl` and list a `default` in the manifest, which
`POST /api/decisions` used when the caller omitted a model. The client already serves the whole
matrix and lets a caller pick, so the copy and the default are a second statement of a measurement
`models/comparison.md` already makes. Worse, "the winner" has to be chosen across two labels whose
average precisions are not comparable: a vulnerable-road-user positive is 4.57% of test rows and a
cyclist positive is 1.83%, so the higher of the two numbers is not the better model. Stage 6 now
publishes the comparison and nothing else — no `best.pkl`, no `default`, and `model` is required.
The recommendation the graded item asks for is generated from the measured table, where it names
the best candidate per label and the candidates its interval overlaps.

The two encoding controls become served candidates rather than report-only rows. They are the
one-hot-versus-cyclic ablation, and a frontend that can select them shows the comparison the
ablation exists to support. Their ids already name them, and the manifest marks them `control`.

## Considered options

- **Keep `best.pkl` and the manifest `default`.** What ADR 0004 decided. Dropped because it
  duplicates the comparison in a second artifact that can drift from it, and because a single
  default has to rank two labels against each other.
- **Pin the default to a literal candidate id.** Stable across reruns, but it is no longer a
  measurement: a refit that promotes a different candidate would leave the pinned id served as
  "the" model. Rejected.
- **Choose the winner on cross-validation and skip the test set.** Would have kept the default
  meaningful, but the test set is the reported result and `comparison.md` reports both, so the
  choice would have cited a number the report shows only as a column.
- **Keep the controls report-only.** What ADR 0004 decided, on the grounds that they are not part
  of the matrix. Dropped: they are the evidence for the encoding decision, and hiding them behind
  a document leaves the client unable to show it.

## Consequences

- **The wire contract breaks.** `POST /api/decisions` requires `model`, and `GET /api/models` and
  `GET /api/health` no longer carry `default`. `api.md`, the response models, and the generated
  client all move together.
- **The manifest carries an interval.** Each candidate's average precision arrives with a
  bootstrap interval, so a client that sorts by it can say when two candidates are
  indistinguishable instead of presenting a ranking the test set cannot support.
- **Stage 6 writes two files.** `models/evaluation.json` is its source of truth for every
  candidate, including the controls, the confusion counts, the intervals, the degenerate pairs,
  and the feature importances; `models/manifest.json` is the wire contract derived from it. The
  split keeps a stage rerunnable without republishing a served artifact, and keeps the artifact
  the API reads small.
- **`models/` shrinks by one file.** `best.pkl` never existed, so nothing is deleted; the archive
  budget in `../submission.md` loses the copy it had reserved.
