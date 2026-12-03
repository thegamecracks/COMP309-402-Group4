# Course requirements — COMP309 Group Project #2

Source: `group_project.pdf` (COMP309-402 course shell), read 2026-11-24. This file records
what the course demands; our own decisions live in `scope.md`.

## Shape of the deliverable

15% of the final grade, groups of 5, presented in Week 14. Build a **classifier** over a
Toronto Police Service dataset, deploy it as a **Flask API**, and test it with a client
against data the model never saw. The assignment names two audiences: the police (target
anti-theft measures by neighbourhood) and the public (decide on locks and other precautions).

## Graded components

| Component | Weight | What earns it |
| --- | --- | --- |
| Data exploration | 10% | Column descriptions, types, ranges and values; means, averages, correlations; missing-data analysis; graphs and visualizations |
| Data modelling | 15% | Missing-data handling, categorical management, normalization and standardization, feature selection, train/test split, class-imbalance handling |
| Predictive model building | 15% | Logistic regression **and** decision trees at minimum, in scikit-learn |
| Model scoring and evaluation | 10% | Scores, confusion matrices, ROC; select and recommend the best model |
| Model deployment | 25% | Flask API; `pickle` serialization and deserialization; client tested on held-out data (Postman is the bare minimum client; Jinja, JS, or React are acceptable and richer) |
| Report | 10% | The six sections below, in the Word report |
| Presentation | 10% | The summarized deck: live code execution, assumptions and constraints, technologies used |
| Innovation and creativity | 5% | Open-ended |

Deployment is the single heaviest item. Nothing in the assignment relates to data
warehousing or ETL despite the course title.

The professor has strongly recommended building the cleaning, transformation, and modelling as one
`sklearn.pipeline.Pipeline` rather than as separate scripts. `../build/pipeline.md` makes that the
stage contract: the rubric's data-modelling and model-building items are evidenced by the
pipeline's steps and by the artifacts in `models/`.

## The six report sections

The written artifact must carry these headings, with the first two written last:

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

- One zip containing the source repo, the Word report, and the PowerPoint deck, uploaded to the
  Week 14 Group Project #2 folder.
- Filename: `Traffic_Collisions_Group4_Section402_COMP309Project.zip`. The pattern as written in
  the PDF — `Bicycle_theft_Group_Group#_section_section#COMP309Project` — does not apply; names
  are arbitrary (answer 1 below).
- Two artifacts, both inside the zip: a **detailed Word report** and a **summarized PowerPoint
  deck**. One deck alone does not cover both the Report and the Presentation rubric items
  (answer 2 below). `../presentation.md` plans both.

## Presentation requirements

Live code execution during the demo, code excerpts where useful, and an explicit statement
of every assumption, constraint, and technology used.

## Answers from the professor (2026-11-26)

Asked in issue #24. These replace the three open questions this file used to carry.

1. **Filename** — arbitrary, no `Bicycle_theft_` prefix required. We submit
   `Traffic_Collisions_Group4_Section402_COMP309Project.zip`.
2. **Submission artifact** — both. The report is a detailed Word document; the presentation is a
   summarized PowerPoint deck. Both go in the zip. The deck is not the report.
3. **Identity** — Group 4, Section 402, confirmed.

Consequences: the six sections below are argued at length in the Word report and summarized in
`../presentation.md`'s deck, so the week now carries two documents over one set of numbers — the
budget change C3 in `scope.md` records. Issue #27 has the exact filename.

## Reference links

The PDF points at scikit-learn, pandas, numpy, Flask, Postman automated testing, and three
tutorials (DataCamp "machine learning models as API", AnalyticsVidhya "ML models as APIs using
Flask", EliteDataScience "imbalanced classes"). Use them for technique, and cite anything we
adopt in the deck.

Postman is a suggested testing tool, not a mandated client. The professor has not required any
particular client, so the graded "client tested on held-out data" item is satisfied by whatever
client we ship — the Jinja form served from Flask at minimum, a React front-end if we build one.
Postman stays useful as the quickest way to replay raw requests, and no more than that.
