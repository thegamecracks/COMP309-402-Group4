# Schedule: one week to 2026-12-03

Gates and their exit criteria only. Task ownership, status, and discussion live in GitHub
issues; this file never lists who is doing what. Each gate is met when its criteria are
observable in the repo, not when they are reported as done.

Some gates create a document that does not exist yet: a path inside a gate's criteria names that
gate's output, not something to go and read today.

Today is 2026-11-24. Presentation is Thursday 2026-12-03.

## G0: repo ready

- Docs in place; issues created and labelled.
- `flask` and `matplotlib` declared by the package that uses each; `.python-version` and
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
- Feature set decided and written to `docs/build/modeling.md`, including the encoding and
  imbalance strategy, and the `Pipeline` steps that implement them.
- Report sections 3 and 4 drafted, and the deck slides summarizing them.

## G3: model chosen

- Logistic regression and decision tree each trained as a single `sklearn` `Pipeline` that shares
  the cleaning and encoding steps, scored, and compared; confusion matrices and ROC curves saved
  as files, not screenshots.
- Best model pickled to `models/`; choice and rejected alternatives in `docs/build/modeling.md`
  plus an ADR.
- Report sections 5 and 6 drafted, and the deck slides summarizing them.

## G4: deployment working

- API scores held-out test rows through `POST /predict`; the client in `packages/frontend/` is
  committed and builds from a clean checkout.
- `docs/build/api.md` matches what the app actually does.

## G5: rehearsal

- Word report complete: all six sections, the first two written last.
- Deck complete: a summary of every report section, including executive summary and solution
  overview.
- Dry run from a clean checkout, timed, with dependencies installed ahead of time.
- Zip assembled, containing the repo, the report, and the deck, and named per
  `brief/assignment.md`.

## G6: present and submit

- Live demo executed; assumptions, constraints, and technologies stated on the slides.
- Zip uploaded to the Week 14 folder.

## If a gate slips

Cut in this order: extra models beyond the two required → Power BI visuals → front-end polish
beyond the shipped client. Deployment (25%) and the required two algorithms (15%) are never the
things that slip.
