# Schedule: three iterations to 2026-12-10

Gates and their exit criteria only. Task ownership, status, and discussion live in GitHub
issues; this file never lists who is doing what. Each gate is met when its criteria are
observable in the repo, not when they are reported as done.

Some gates create a document that does not exist yet: a path inside a gate's criteria names that
gate's output, not something to go and read today.

Today is 2026-12-09. Grading is by iterations on measured progress: 2026-12-03 (completed),
2026-12-08, and 2026-12-10. An iteration asks what the work is and why, so the docs have to answer
for it, not merely exist.

| Iteration              | Gates whose output it looks at |
| ---------------------- | ------------------------------ |
| 2026-12-03 (completed) | G0, G1                         |
| 2026-12-08             | G2, G3                         |
| 2026-12-10             | G4                             |

## G0: repo ready

- Docs in place; issues created and labelled.
- `fastapi` and `matplotlib` declared by the package that uses each; `.python-version` and
  `requires-python` reconciled at 3.14.
- Candidate datasets reviewed against ADR 0001's criteria before the group meeting.

## G1: dataset locked

- `docs/adr/0001-dataset-selection.md` accepted, naming the dataset and its label definition.
- Raw CSV plus TPS metadata file committed to `data/raw/`, with source URL and retrieval date.
- `docs/data/dataset.md` carries the schema table and the target derivation.
- Class balance known, and it is not a near-constant.

## G2: exploration done

- Column descriptions, ranges, missingness, correlations, and the figure inventory recorded in
  `docs/data/exploration.md`.
- The cleaning decisions recorded with the row count each one moved, in `docs/data/cleaning.md`,
  which stage 2 writes.
- Feature set and encoding decided and written to `docs/build/modeling.md`, with the balancing
  matrix and the `Pipeline` steps that implement them (ADR 0004).
- `docs/data/exploration.md`, `docs/data/cleaning.md`, and `docs/build/modeling.md` answer the
  exploration, cleaning, and feature-selection parts of the topics at iteration 2.

## G3: model chosen

- The candidate matrix (SMOTE/ADASYN/weighted/none × logistic regression/decision tree)
  trained as single `Pipeline`s that share the cleaning and encoding steps, tuned on `train.*`,
  and scored on one stratified `test.*`; confusion matrices and ROC curves saved as files, not
  screenshots.
- Every candidate pickled to `models/` with a manifest; every one of them served, with the
  recommendation and the rejected alternatives in `docs/build/modeling.md`, `models/comparison.md`,
  and ADR 0007.
- `docs/build/modeling.md` and `models/comparison.md` answer the modelling and model-building
  topics at iteration 2.

## G4: deployment working

- API scores held-out test rows through `POST /api/decisions` and `/api/decisions/all`; the client in
  `packages/frontend/` predicts for any picked row as its inputs change and shows every candidate's
  verdict side by side, and builds from a clean checkout.
- `docs/build/api.md` matches what the app actually does.

## G5: rehearsal

- Dry run from a clean checkout, timed, with dependencies installed ahead of time.
- Archive assembled from `main` with `git archive`, named per `brief/assignment.md`.

## G6: demo and submission

- Live demo executed for the class. It is ungraded and needs no slides; the assumptions,
  constraints, technologies, and the candidate matrix are explained as part of it.
- Archive uploaded to Luminate, named per `brief/assignment.md`.

## If a gate slips

Cut in this order: extra encodings and feature-importance depth → the second balancing technique
(keep one) → Power BI visuals → front-end polish beyond the model selector. Deployment (25%) and
the required two algorithms (15%) are never the things that slip.
