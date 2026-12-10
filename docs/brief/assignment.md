# Course requirements — COMP309 Group Project #2

Source: `group_project.pdf` (COMP309-402 course shell), read 2026-11-24. This file records
what the course demands; our own decisions live in `scope.md`.

## Update 2026-12-06 — grading by iterations

The professor has replaced the written deliverables. What now holds:

- **No report and no PowerPoint deck**, for grading or for submission.
- **Grading is by iterations on measured progress**, at 2026-12-03 (completed), 2026-12-08, and
  2026-12-10. An iteration also probes the group's grasp of the underlying data analytics — the
  analysis of the dataset and the thinking that turned it into a prediction API — so the evidence
  has to be explainable, not only committed.
- The 20% the rubric gave Report and Presentation is the professor's discretion over the iteration
  performance; no weights have been published for the iterations.
- **The final submission is the source code and notebooks**, uploaded to the school's Luminate
  platform by 2026-12-17 (see "Submission mechanics").
- **A class demo on 2026-12-17** is expected, but it is ungraded and for the other students'
  benefit (see "Class demo").

The rest of this file keeps the PDF as read on 2026-11-24, with the sections this overturns marked
superseded rather than deleted.

## Shape of the deliverable

Groups of 5, graded by iterations on measured progress. Build a **classifier** over a Toronto
Police Service dataset, deploy it as a **Flask API**, and test it with a client against data the
model never saw. The assignment names two audiences: the police (target anti-theft measures by
neighbourhood) and the public (decide on locks and other precautions).

## Graded components

| Component                    | Weight  | What earns it                                                                                                                                                             |
| ---------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data exploration             | 10%     | Column descriptions, types, ranges and values; means, averages, correlations; missing-data analysis; graphs and visualizations                                            |
| Data modelling               | 15%     | Missing-data handling, categorical management, normalization and standardization, feature selection, train/test split, class-imbalance handling                           |
| Predictive model building    | 15%     | Logistic regression **and** decision trees at minimum, in scikit-learn                                                                                                    |
| Model scoring and evaluation | 10%     | Scores, confusion matrices, ROC; select and recommend the best model                                                                                                      |
| Model deployment             | 25%     | Flask API; `pickle` serialization and deserialization; client tested on held-out data (Postman is the bare minimum client; Jinja, JS, or React are acceptable and richer) |
| Report                       | ~~10%~~ | **Superseded 2026-12-06** — no report is written; the six topics below are what an iteration asks the group to explain                                                    |
| Presentation                 | ~~10%~~ | **Superseded 2026-12-06** — no deck is made; the 2026-12-17 demo is ungraded                                                                                              |
| Innovation and creativity    | 5%      | Open-ended                                                                                                                                                                |

The weights are the PDF's; the two superseded rows are no longer part of the total, and the
professor has not published weights for the iterations.

**Our deviation (2026-12-09):** the deployment row names Flask and we ship FastAPI. The row is
earned by a pickled model served over HTTP and exercised from a client on held-out rows, which the
framework does not change; `../adr/0005-fastapi-instead-of-flask.md` records the trade-off, and
`scope.md` states the choice so an iteration can be answered from it rather than surprised by it.

Deployment is the single heaviest item. Nothing in the assignment relates to data
warehousing or ETL despite the course title.

The professor has strongly recommended building the cleaning, transformation, and modelling as one
`sklearn.pipeline.Pipeline` rather than as separate scripts. `../build/pipeline.md` makes that the
stage contract: the rubric's data-modelling and model-building items are evidenced by the
pipeline's steps and by the artifacts in `models/`.

## Evidence the iterations probe

No written artifact carries these headings now. The six topics are still what an iteration can ask
the group to explain, so they stay as a checklist; the first two are explained last, once the
numbers exist.

1. **Executive summary** — problem, solution, key findings.
2. **Overview of the solution.**
3. **Data exploration and findings** — field descriptions, graphs, visualizations, tools and libraries used.
4. **Feature selection** — tools and techniques, results of different combinations.
5. **Data modelling** — cleaning strategy and its results, wrangling techniques, assumptions and constraints.
6. **Model building** — train/test data, sampling, algorithms tested, confusion matrices.

## Dataset mandate

The PDF names one dataset: TPS bicycle theft occurrences, 2014–2018, classification target
"is the bike likely to be returned or not", downloaded through the Open Data download tab as
a spreadsheet/CSV together with the metadata file.

The professor has since instructed the class to pick any dataset from the Crime Reporting
Dashboards on <https://www.tps.ca/data-maps/data-analytics/>. Those dashboards are visualization
only; the downloadable CSV and metadata for every candidate live on the TPS Open Data site,
<https://data.tps.ca/pages/open-data>. ADR 0001 reconciles the two:
the dataset is open, the deliverable shape (classifier + API) is not. Whatever is chosen must
still support a categorical label, which is what the "returned or not" example was for.

## Submission mechanics

- One archive of `main`, produced with `git archive`, carrying the source code and the notebooks.
  No report and no deck.
- Filename: `Traffic_Collisions_Group4_Section402_COMP309Project.zip`. The pattern as written in
  the PDF — `Bicycle_theft_Group_Group#_section_section#COMP309Project` — does not apply; names
  are arbitrary (answer 1 below).
- Uploaded to the school's Luminate platform by 2026-12-17. The peer review tied to the submission
  is due the same day, so 12-17 is the deadline for the archive too.
- Luminate caps uploads at 100 MB. `data/raw/` stays in the archive while the result fits, and
  `models/` is committed only while it fits too; `../submission.md` has the pre-flight check.

## Class demo (2026-12-17)

The professor expects the project demonstrated to the class on 2026-12-17. It is not graded and
needs no slides; its purpose is to show the other students how the project works. The demo runs
the pipeline and the API live, and explains the assumptions, constraints, and technologies that
shaped them, because that is what the iterations probe.

## Answers from the professor (2026-11-26)

Asked in issue #24. These replace the three open questions this file used to carry. Answer 2 was
withdrawn on 2026-12-06 by the update above.

1. **Filename** — arbitrary, no `Bicycle_theft_` prefix required. We submit
   `Traffic_Collisions_Group4_Section402_COMP309Project.zip`.
2. **Submission artifact** — ~~both~~. **Superseded 2026-12-06:** no report and no deck; the
   submission is the source code and notebooks.
3. **Identity** — Group 4, Section 402, confirmed.

Consequences: the six topics above are answered from the docs and the artifacts an iteration runs,
not written up as two documents — the budget change C3 in `scope.md` records it. Issue #27 has the
exact filename.

## Reference links

The PDF points at scikit-learn, pandas, numpy, Flask, Postman automated testing, and three
tutorials (DataCamp "machine learning models as API", AnalyticsVidhya "ML models as APIs using
Flask", EliteDataScience "imbalanced classes"). Use them for technique, and cite anything we
adopt in the docs.

Postman is a suggested testing tool, not a mandated client. The professor has not required any
particular client, so the graded "client tested on held-out data" item is satisfied by whatever
client we ship — the Jinja form served from Flask at minimum, a React front-end if we build one.
Postman stays useful as the quickest way to replay raw requests, and no more than that.
