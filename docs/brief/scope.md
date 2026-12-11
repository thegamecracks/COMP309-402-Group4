# Scope and framing

Our decisions, as distinct from the course's demands (`assignment.md`). Assumptions (A#) and
constraints (C#) are numbered so any doc or iteration answer can cite them as bare tokens: "per
A3", "see C1".

## The service

A prediction service over one Toronto Police Service open dataset. A client posts values for
features a user can actually supply; the service returns the dataset's categorical outcome
plus a probability. Delivered as a FastAPI service with a client that exercises it.

The categorical outcome — the **label** — is fixed by `../adr/0001-dataset-selection.md`: a
collision is positive when it involved a vulnerable road user (`BICYCLE` or `PEDESTRIAN`). Its
derivation, exclusions, and balance are recorded in `../data/dataset.md` §3, and the feature set
is time (`OCC_HOUR`, `OCC_DOW`, `OCC_MONTH`) plus the collision's offset coordinates
(`LAT_WGS84`, `LONG_WGS84`).

## Audiences

- **Police analyst** — where and when the outcome concentrates, to direct measures.
- **Member of the public** — which circumstances raise or lower the odds, to decide on precautions.

Both audiences get aggregate, probabilistic advice. Neither gets a statement about a specific
person or address (C1).

## In scope

- Exploration, cleaning, feature selection, training, scoring, and model selection.
- Two algorithms minimum (logistic regression, decision tree), compared on held-out data across
  the balancing matrix (ADR 0004).
- A pickled model behind a FastAPI app, plus a client that posts real feature values. The brief
  names Flask; the framework change is deliberate and recorded in `../adr/0005-fastapi-instead-of-flask.md`,
  with what it does and does not cost the graded deployment item.
- The exploration, modelling, and comparison docs the iterations are answered from, plus a demo
  script (`../submission.md`).

## Out of scope

- Live TPS feeds, scraping, or any live data source during the demo.
- Authentication, accounts, or storing what a user submits.
- Persistence beyond flat files: no database, no warehouse.
- Geographic precision finer than C1 permits.

## Assumptions

- **A1** Each row is one reported occurrence. Unreported collisions are absent, so the data
  describes reported collisions, not all collisions.
- **A2** The label reflects something a user can act on, and its classes are learnable rather
  than noise or a near-constant.
- **A3** Features available at prediction time are the same ones available at training time.
  Post-occurrence fields (injury, fatalities, fail to remain, property damage) are excluded from
  the feature set.
- **A4** Field values are accurate enough for aggregate advice. TPS labels the data preliminary
  and unverified.
- **A5** The data is historical, so advice describes patterns in observed years. A stratified
  split tests interpolation among those years, not a forecast; no output claims a future year.
- **A6** The brief prices nothing: a missed vulnerable road user and a false alarm have no stated
  costs, so the served decision threshold maximizes F1 rather than a cost-weighted score
  (`../adr/0010-tune-the-served-threshold.md`). An iteration that prices a miss changes the
  objective, not the protocol.

## Constraints

- **C1** TPS offsets every location to the nearest road-intersection node. No output, comment,
  or iteration answer claims address-level or individual-level detail.
- **C2** The data carries no personal information under MFIPPA, and we add none: user inputs are
  scored and discarded.
- **C3** Three iterations to 2026-12-10, five students working part-time, then the demo and the
  archive. Logistic regression and decision trees are the floor; the balancing matrix compares
  them (ADR 0004) and extra algorithms happen only if the training gate in `../schedule.md` is
  met. No report or deck is produced, so the evidence lives in the docs and the artifacts an
  iteration is answered from rather than in a separate write-up.
- **C4** The model loads from a `pickle` file inside FastAPI with no external service and no live
  data feed, so the demo runs offline from a checkout, with `models/` either committed or rebuilt
  by `uv run comp309-predictor --all`.
- **C5** Every number shown at an iteration is reproducible by a committed script.

## Definition of done

- The API returns a decision and probability for every row of the held-out test set for every
  served candidate, and the numbers shown at an iteration match a fresh run of the scripts.
- The six topics in `assignment.md` are answerable from `../data/exploration.md`,
  `../build/modeling.md`, and `../../models/comparison.md`.
- The demo runs from a clean checkout.
