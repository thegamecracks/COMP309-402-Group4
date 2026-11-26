# Scope and framing

Our decisions, as distinct from the course's demands (`assignment.md`). Assumptions (A#) and
constraints (C#) are numbered so the deck can cite them as bare tokens: "per A3", "see C1".

## The service

A prediction service over one Toronto Police Service open dataset. A client posts values for
features a user can actually supply; the service returns the dataset's categorical outcome
plus a probability. Delivered as a Flask API with a client that exercises it.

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
- Two algorithms minimum (logistic regression, decision tree), compared on held-out data.
- A pickled model behind a Flask API, plus a client that posts real feature values.
- A Word report carrying the six required report sections, and a summarizing deck with a live
  demo script (`../presentation.md`).

## Out of scope

- Live TPS feeds, scraping, or any live data source during the demo.
- Authentication, accounts, or storing what a user submits.
- Persistence beyond flat files: no database, no warehouse.
- Geographic precision finer than C1 permits.

## Assumptions

- **A1** Each row is one reported occurrence. Unreported crime is absent, so the data describes
  reported theft, not theft.
- **A2** The label reflects something a user can act on, and its classes are learnable rather
  than noise or a near-constant.
- **A3** Features available at prediction time are the same ones available at training time.
  Post-occurrence fields (recovery status, closure outcome, report date after the fact) are
  excluded from the feature set.
- **A4** Field values are accurate enough for aggregate advice. TPS labels the data preliminary
  and unverified.
- **A5** If a historical slice is used, its patterns still hold for advice given today.

## Constraints

- **C1** TPS offsets every location to the nearest road-intersection node. No output, comment,
  or slide claims address-level or individual-level detail.
- **C2** The data carries no personal information under MFIPPA, and we add none: user inputs are
  scored and discarded.
- **C3** One week, five students working part-time. Logistic regression and decision trees are
  the floor; extra models happen only if the training gate in `../schedule.md` is met. The week
  carries two submission documents (detailed Word report, summarized deck) over one set of
  numbers, so the report is written from the evidence the deck needs rather than as a separate
  analysis pass.
- **C4** The model loads from a `pickle` file inside Flask with no external service and no live
  data feed, so the demo runs from the committed checkout.
- **C5** Every number in the deck is reproducible by a committed script.

## Definition of done

- The API returns a prediction and probability for every row of the held-out test set, and the
  scores on the slides match a fresh run of the scripts.
- All six report sections are present in the Word report under their required headings, and the
  deck summarizes each.
- The demo runs from a clean checkout.
